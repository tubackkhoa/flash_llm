// Dora's web chat as one native program: HTTP server, tokenizer and engine, no Python. It serves the same
// page (scripts/dora_web.html) and the same requests as scripts/dora_web.py.
//
//   engine/dora_web_native out/dora_edge                      # http://localhost:7860
//   engine/dora_web_native out/dora_edge --weights out/flash_dora_voice2.pth --threads 4 --port 7860
//   engine/dora_web_native out/dora_edge --hot 10             # cores stay awake 10 s after a message: replies after
//                                                             # a pause are ~1.5x faster, at 4 busy cores meanwhile
//   engine/dora_web_native out/dora_edge --bench              # speed of chat replies, no server
//
// FOLDER holds tokenizer.json and config.json; the weights are the training checkpoint itself (default: the
// file named by "source" in config.json, looked up in FOLDER and next to it).
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <chrono>
#include <fstream>
#include <functional>
#include <iostream>
#include <list>
#include <mutex>
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif
#include <random>
#include <thread>
#include "dora.h"
#include "tokenizer.h"
#if defined(__APPLE__)
#include <mach/mach.h>
#endif

#if defined(__APPLE__)
__asm__(".section __TEXT,__const\n.globl _page_start\n.globl _page_end\n_page_start:\n.incbin \"../scripts/dora_web.html\"\n_page_end:\n.text\n");
#else
__asm__(".section .rodata\n.globl page_start\n.globl page_end\npage_start:\n.incbin \"../scripts/dora_web.html\"\npage_end:\n.text\n");
#endif
extern "C" const char page_start[], page_end[];

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

struct Model {
    Engine* engine;
    Tokenizer tok;
    int im_start, im_end, max_ctx, max_new, top_k;
    float temperature, top_p, rep;
    std::vector<int> ban, newline;
    std::random_device rd;
    uint64_t seed() { std::lock_guard<std::mutex> g(rd_mu); return (uint64_t)rd() << 32 | rd(); }
    std::mutex rd_mu;

    Model(const std::string& folder, std::string weights, int threads, int ctx, int bits) : tok(folder + "/tokenizer.json") {
        const Json c = Json::parse(read_file(folder + "/config.json"));
        if (weights.empty()) {
            const std::string src = c.text("source");
            for (const std::string& p : {folder + "/" + src, folder + "/../" + src}) if (weights.empty() && !access(p.c_str(), R_OK)) weights = p;
            if (weights.empty()) throw std::runtime_error("cannot find the checkpoint " + src + " in or next to " + folder + ": use --weights");
        }
        im_start = tok.id("<|im_start|>"); im_end = (int)c["eos_token_id"].num;
        for (auto& b : c["ban_tokens"].arr) ban.push_back((int)b.num);
        const Json& g = c["generation"];
        temperature = g.number("temperature", 0.7); top_p = g.number("top_p", 0.9); top_k = g.number("top_k", 50);
        rep = g.number("repetition_penalty", 1.1); max_new = g.number("max_new_tokens", 160);
        max_ctx = std::max(max_new + 64, std::min(ctx, (int)c.number("max_ctx", 4096)));
        tok.encode("\n", newline);
        engine = dora_load(weights.c_str(), threads, bits);
        if (!engine) throw std::runtime_error("cannot load " + weights);
    }
    std::vector<int> turn(const char* role, const std::string& text) const {  // <|im_start|>role\ntext<|im_end|>\n
        std::vector<int> o{im_start};
        tok.encode(std::string(role) + "\n" + text, o);
        o.push_back(im_end);
        o.insert(o.end(), newline.begin(), newline.end());
        return o;
    }
};

// The engine for one user at a time, optionally kept busy with throw-away work for a while after each use:
// an idle core drops its clock, and a reply is over before the clock is back up.
class Turn {
public:
    const bool parallel;  // batch mode: the engine sorts out who runs
    Turn(Model& m, double hot_s, bool parallel) : parallel(parallel), hot_ms(1000 * hot_s) {
        if (hot_s > 0) std::thread([this, &m] {
            Session *blank = dora_new(m.engine, 256, 1), *s = dora_new(m.engine, 256, 1);
            const int t = m.newline[0];
            for (std::unique_lock<std::mutex> lk(mu);;) {
                cv.wait(lk, [&] { return !waiting && used && ms_since(last) < hot_ms; });
                if (dora_pos(s) > 200) dora_copy(m.engine, s, blank);
                int o[1];
                dora_generate(m.engine, s, &t, 1, 0, o, -1, nullptr, 0, 0, 1, 1, 1, 0, nullptr, nullptr);
            }
        }).detach();
    }
    template <class F> void use(F f) {
        if (parallel) return f();
        waiting++;
        { std::lock_guard<std::mutex> g(mu); waiting--; f(); last = Clock::now(); used = true; }
        cv.notify_one();
    }
private:
    double hot_ms;
    std::mutex mu; std::condition_variable cv;
    std::atomic<int> waiting{0};
    Clock::time_point last; bool used = false;
};

struct Reply { int tokens = 0, prompt = 0; double first_ms = 0, ms = 0, decode_ms = 0; };

class Chat {  // one conversation
public:
    explicit Chat(Model& m) : m(m), s(dora_new(m.engine, m.max_ctx, m.seed())) {}
    ~Chat() { dora_free(s); }
    Chat(const Chat&) = delete;
    int pos() const { return dora_pos(s); }
    size_t turns() const { return history.size(); }
    size_t bytes() const { return dora_session_bytes(m.engine, s); }
    void stats(long o[3]) const { dora_stats(s, o); }

    // say(piece) returns false to stop the reply (the listener left)
    Reply reply(const std::string& user, const std::function<bool(const std::string&)>& say) {
        Reply r;
        const auto t0 = Clock::now();
        const std::vector<int> u = m.turn("user", user);
        if (pos() + (int)(pending.size() + u.size()) + 8 + m.max_new > m.max_ctx) refit(u.size() + 8 + m.max_new);
        std::vector<int> prompt = pending;
        prompt.insert(prompt.end(), u.begin(), u.end());
        prompt.push_back(m.im_start);
        m.tok.encode("assistant\n", prompt);
        r.prompt = (int)prompt.size();
        generate(prompt, 0, nullptr);
        const auto t1 = Clock::now();
        std::string text, unsent;
        bool end = false, on = true;
        while (!end && on && r.tokens < m.max_new) {
            int out[CHUNK];
            const int n = generate({}, std::min(r.tokens ? CHUNK : 1, m.max_new - r.tokens), out, &end);
            if (!n) break;
            for (int i = 0; i < n; i++) unsent += m.tok.text(out[i]);
            if (!r.tokens) r.first_ms = ms_since(t0);
            r.tokens += n;
            const size_t whole = complete(unsent);
            if (whole) { on = say(unsent.substr(0, whole)); text += unsent.substr(0, whole); unsent.erase(0, whole); }
        }
        r.decode_ms = ms_since(t1);
        r.ms = ms_since(t0);
        pending = {m.im_end};
        pending.insert(pending.end(), m.newline.begin(), m.newline.end());
        const size_t a = text.find_first_not_of(" \n\t"), b = text.find_last_not_of(" \n\t");
        history.push_back({u, m.turn("assistant", a == std::string::npos ? "" : text.substr(a, b - a + 1))});
        return r;
    }

private:
    static constexpr int CHUNK = 16;  // tokens per call: about 3 ms, so the page still shows text as it comes
    Model& m;
    Session* s;
    std::vector<int> pending;  // closes the last reply
    std::vector<std::pair<std::vector<int>, std::vector<int>>> history;

    int generate(const std::vector<int>& ids, int n, int* out, bool* end = nullptr) {
        int e = 0;
        const int k = dora_generate(m.engine, s, ids.data(), (int)ids.size(), n, out, m.im_end, m.ban.data(), (int)m.ban.size(),
                                    m.temperature, m.top_p, m.top_k, m.rep, 1, &e, nullptr);
        if (end) *end = e;
        return k;
    }
    void refit(size_t needed) {  // forget the oldest turns until the rest fits, feed it again once
        size_t n = needed, from = history.size();
        while (from > 1) {  // the oldest turn always goes
            const size_t k = history[from - 1].first.size() + history[from - 1].second.size();
            if (n + k > (size_t)m.max_ctx) break;
            n += k; from--;
        }
        history.erase(history.begin(), history.begin() + from);
        dora_free(s);
        s = dora_new(m.engine, m.max_ctx, m.seed());
        pending.clear();
        std::vector<int> ids;
        for (auto& h : history) { ids.insert(ids.end(), h.first.begin(), h.first.end()); ids.insert(ids.end(), h.second.begin(), h.second.end()); }
        if (!ids.empty()) generate(ids, 0, nullptr);
    }
    static size_t complete(const std::string& s) {  // length without a cut UTF-8 character at the end
        size_t i = s.size(), back = 0;
        while (i > 0 && back < 3 && ((unsigned char)s[i - 1] & 0xC0) == 0x80) { i--; back++; }
        if (!i) return s.size();
        const unsigned char b = s[i - 1];
        const size_t need = b >= 0xF0 ? 3 : b >= 0xE0 ? 2 : b >= 0xC0 ? 1 : 0;
        return back < need ? i - 1 : s.size();
    }
};

static double rss_mb() {
#if defined(__APPLE__)
    mach_task_basic_info info; mach_msg_type_number_t n = MACH_TASK_BASIC_INFO_COUNT;
    return task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&info, &n) ? 0 : info.resident_size / 1e6;
#else
    std::ifstream f("/proc/self/statm");
    long pages = 0, resident = 0;
    if (!(f >> pages >> resident)) return 0;
    return resident * (double)sysconf(_SC_PAGESIZE) / 1e6;
#endif
}
static std::string fmt(const char* f, double v) { char b[64]; snprintf(b, sizeof b, f, v); return b; }

struct Server {
    Model& m;
    std::string name, detail, key;
    size_t max_sessions;
    Turn& turn;  // one reply at a time: the engine uses all its threads for it
    double rss_start = 0;
    struct Entry { std::mutex mu; Chat chat; explicit Entry(Model& m) : chat(m) {} };  // mu: one message at a time
    std::mutex chats_mu;
    std::list<std::pair<std::string, std::shared_ptr<Entry>>> chats;  // most recently used first

    std::shared_ptr<Entry> chat(const std::string& sid) {
        std::lock_guard<std::mutex> g(chats_mu);
        for (auto i = chats.begin(); i != chats.end(); ++i) if (i->first == sid) { chats.splice(chats.begin(), chats, i); return chats.front().second; }
        while (chats.size() >= max_sessions) chats.pop_back();
        chats.emplace_front(sid, std::make_shared<Entry>(m));
        return chats.front().second;
    }
    static bool send_all(int fd, const char* p, size_t n) {
        while (n) { ssize_t k = send(fd, p, n, 0); if (k <= 0) return false; p += k; n -= k; }
        return true;
    }
    static bool send_all(int fd, const std::string& s) { return send_all(fd, s.data(), s.size()); }
    static void respond(int fd, const char* status, const char* type, const std::string& body) {
        send_all(fd, std::string("HTTP/1.0 ") + status + "\r\nContent-Type: " + type + "\r\nContent-Length: " + std::to_string(body.size()) +
                         "\r\nConnection: close\r\n\r\n" + body);
    }
    std::string info() {
        size_t n = 0;
        { std::lock_guard<std::mutex> g(chats_mu); n = chats.size(); }
        return "{\"models\": [{\"name\": " + Json::quote(name) + ", \"detail\": " + Json::quote(detail) + ", \"max_ctx\": " + std::to_string(m.max_ctx) +
               "}], \"default\": " + Json::quote(name) + ", \"rss_mb\": " + fmt("%.1f", rss_mb()) + ", \"rss_start_mb\": " + fmt("%.1f", rss_start) +
               ", \"sessions\": " + std::to_string(n) + "}";
    }
    void talk(int fd, const Json& req) {
        // like dora_web.py: single spaces, at most 500 characters
        std::string text; int count = 0; bool gap = false;
        for (unsigned char c : req.text("text")) {
            if (isspace(c) && c < 128) { gap = !text.empty(); continue; }
            if ((c & 0xC0) != 0x80 && (count += 1 + gap) > 500) break;
            if (gap) text += ' ';
            gap = false; text += (char)c;
        }
        if (text.empty()) return respond(fd, "400 Bad Request", "text/plain", "empty message");
        send_all(fd, "HTTP/1.0 200 OK\r\nContent-Type: text/plain; charset=utf-8\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\nConnection: close\r\n\r\n");
        turn.use([&] {
        const double before = rss_mb();
        const auto entry = chat(req.text("sid").substr(0, 64));
        std::lock_guard<std::mutex> g(entry->mu);
        Chat& c = entry->chat;
        const Reply r = c.reply(text, [&](const std::string& piece) { return send_all(fd, piece); });
        const double rss = rss_mb();
        size_t n_chats; { std::lock_guard<std::mutex> g2(chats_mu); n_chats = chats.size(); }
        send_all(fd, "\x1e{\"tokens\": " + std::to_string(r.tokens) + ", \"ms\": " + fmt("%.1f", r.ms) + ", \"first_ms\": " + fmt("%.1f", r.first_ms) +
                         ", \"tok_s\": " + fmt("%.0f", r.tokens / std::max(r.decode_ms / 1000, 1e-6)) + ", \"rss_mb\": " + fmt("%.1f", rss) +
                         ", \"rss_delta_kb\": " + fmt("%.0f", 1000 * (rss - before)) + ", \"rss_start_mb\": " + fmt("%.1f", rss_start) +
                         ", \"session_kb\": " + fmt("%.0f", c.bytes() / 1e3) + ", \"sessions\": " + std::to_string(n_chats) + ", \"ctx\": " +
                         std::to_string(c.pos()) + ", \"max_ctx\": " + std::to_string(m.max_ctx) + ", \"turns\": " + std::to_string(c.turns()) + "}");
        });
    }
    void handle(int fd) {
        std::string in; char buf[4096]; size_t head;
        while ((head = in.find("\r\n\r\n")) == std::string::npos) {
            ssize_t n = recv(fd, buf, sizeof buf, 0);
            if (n <= 0 || in.size() > 32768) return;
            in.append(buf, n);
        }
        std::istringstream lines(in.substr(0, head));
        std::string method, target, line; size_t len = 0;
        lines >> method >> target; std::getline(lines, line);
        while (std::getline(lines, line)) if (!strncasecmp(line.c_str(), "content-length:", 15)) len = strtoul(line.c_str() + 15, nullptr, 10);
        if (len > 20000) return respond(fd, "413 Payload Too Large", "text/plain", "too long");
        std::string body = in.substr(head + 4);
        while (body.size() < len) { ssize_t n = recv(fd, buf, sizeof buf, 0); if (n <= 0) return; body.append(buf, n); }
        body.resize(len);
        const size_t q = target.find('?');
        const std::string route = target.substr(0, q), query = q == std::string::npos ? "" : "&" + target.substr(q + 1) + "&";
        if (!key.empty() && route != "/info" && query.find("&key=" + key + "&") == std::string::npos)
            return respond(fd, "403 Forbidden", "text/plain", "wrong or missing ?key=");
        if (method == "GET" && (route == "/" || route == "/index.html"))
            return respond(fd, "200 OK", "text/html; charset=utf-8", std::string(page_start, page_end));
        if (method == "GET" && route == "/info") return respond(fd, "200 OK", "application/json", info());
        if (method != "POST" || (route != "/chat" && route != "/reset")) return respond(fd, "404 Not Found", "text/plain", "not found");
        Json req;
        try { req = Json::parse(body.empty() ? "{}" : body); } catch (const std::exception&) { return respond(fd, "400 Bad Request", "text/plain", "invalid JSON"); }
        if (route == "/chat") return talk(fd, req);
        const std::string sid = req.text("sid").substr(0, 64);
        turn.use([&] { std::lock_guard<std::mutex> g(chats_mu); chats.remove_if([&](auto& c) { return c.first == sid; }); });
        send_all(fd, "HTTP/1.0 204 No Content\r\nConnection: close\r\n\r\n");
    }
    int run(const std::string& host, int port) {
        int ls = socket(AF_INET, SOCK_STREAM, 0), one = 1;
        setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
        sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons(port);
        if (inet_pton(AF_INET, host == "localhost" ? "127.0.0.1" : host.c_str(), &a.sin_addr) != 1) throw std::runtime_error("bad --host " + host);
        if (bind(ls, (sockaddr*)&a, sizeof a) || listen(ls, 256)) throw std::runtime_error("cannot listen on port " + std::to_string(port) + ": " + strerror(errno));
        printf("Dora web, native (%s) -> http://%s:%d/%s\n", detail.c_str(), host == "0.0.0.0" || host == "127.0.0.1" ? "localhost" : host.c_str(), port,
               key.empty() ? "" : ("?key=" + key).c_str());
        fflush(stdout);
        for (;;) {
            int fd = accept(ls, nullptr, nullptr);
            if (fd < 0) { if (errno == EMFILE) usleep(10000); continue; }
            timeval tv{10, 0};  // a stalled client must not hold the engine
            setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv); setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
            setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
            std::thread([this, fd] { try { handle(fd); } catch (const std::exception& e) { fprintf(stderr, "request: %s\n", e.what()); } close(fd); }).detach();
        }
    }
};

static void bench(Model& m, Turn& turn, int pause_ms) {
    const char* say[] = {"chào dora", "hôm nay mình hơi mệt vì công việc nhiều quá", "kể cho mình nghe chuyện gì vui đi",
                         "mình hay bị mất ngủ nữa bạn ạ", "bạn có lời khuyên nào không", "chắc tối nay mình nghỉ ngơi sớm thôi"};
    std::vector<double> v, w, f;
    for (int i = 0; i < (pause_ms ? 5 : 30); i++) {
        Chat c(m);
        double tok = 0, dec = 0, all = 0;
        for (auto* u : say) { usleep(1000 * pause_ms); Reply r; turn.use([&] { r = c.reply(u, [](const std::string&) { return true; }); }); tok += r.tokens; dec += r.decode_ms; all += r.ms; f.push_back(r.first_ms); }
        v.push_back(1000 * tok / dec); w.push_back(1000 * tok / all);
    }
    for (auto* x : {&v, &w, &f}) std::sort(x->begin(), x->end());
    printf("%zu chats of 6 turns, %d ms between turns: decode median %.0f, best %.0f tok/s | with prompt reading median %.0f tok/s | first token median %.1f ms\n",
           v.size(), pause_ms, v[v.size() / 2], v.back(), w[w.size() / 2], f[f.size() / 2]);
}

int main(int argc, char** argv) try {
    std::string folder, weights, host = "127.0.0.1", key, name = "flash-20m";
    const int hw_threads = (int)std::thread::hardware_concurrency();
    int port = 7860, threads = hw_threads > 0 ? std::min(hw_threads, 4) : 1;
    int ctx = 1024, sessions = 64, bits = 4, batch = 0; bool cores = false; double hot = 0; bool do_bench = false, ids = false;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto val = [&]() -> std::string { if (i + 1 >= argc) throw std::runtime_error(a + " needs a value"); return argv[++i]; };
        if (a == "--weights") weights = val(); else if (a == "--host") host = val(); else if (a == "--key") key = val();
        else if (a == "--port") port = std::stoi(val()); else if (a == "--threads") { threads = std::stoi(val()); cores = true; }
        else if (a == "--max_ctx") ctx = std::stoi(val()); else if (a == "--max_sessions") sessions = std::max(1, std::stoi(val()));
        else if (a == "--hot") hot = std::stod(val()); else if (a == "--name") name = val(); else if (a == "--bench") do_bench = true;
        else if (a == "--bits") { bits = std::stoi(val()); if (bits != 4 && bits != 8) throw std::runtime_error("--bits is 4 or 8"); }
        else if (a == "--batch") batch = std::stoi(val());
        else if (a == "--ids") ids = true;  // tests: token ids of each line of stdin
        else if (a[0] != '-' && folder.empty()) folder = a;
        else throw std::runtime_error("unknown argument " + a);
    }
    if (folder.empty()) {
        fprintf(stderr, "usage: dora_web_native FOLDER [--weights FILE.pth] [--threads 4] [--host 127.0.0.1] [--port 7860] [--key KEY]\n"
                        "                       [--max_ctx 1024] [--max_sessions 64] [--name flash-20m] [--hot 0] [--bits 4] [--bench]\n"
                        "  --batch 4: many users at once: each of --threads cores (default: all fast ones) serves up to 4 replies side by side\n"
                        "  --bits 8: every matrix in int8; 4 (default): some of them in 4 bits, faster\n");
        return 2;
    }
    if (ids) {
        Tokenizer tok(folder + "/tokenizer.json");
        for (std::string l; std::getline(std::cin, l);) { std::vector<int> o; tok.encode(l, o); for (int t : o) printf("%d ", t); printf("\n"); }
        return 0;
    }
    signal(SIGPIPE, SIG_IGN);
    const auto t = Clock::now();
    if (batch > 0 && !cores) {
        threads = std::max(1, hw_threads);
#ifdef __APPLE__
        int p = 0; size_t len = sizeof p;
        if (!sysctlbyname("hw.perflevel0.logicalcpu", &p, &len, nullptr, 0) && p > 0) threads = p;
#endif
    }
    Model m(folder, weights, batch > 0 ? 1 : threads, ctx, bits);
    if (batch > 0) dora_batch(m.engine, threads, batch);
    printf("loaded in %.0f ms\n", ms_since(t));
    { Chat c(m); c.reply("chào bạn", [](const std::string&) { return true; }); }  // warm-up
    static Turn turn(m, batch > 0 ? 0 : hot, batch > 0);
    if (do_bench) { bench(m, turn, 0); bench(m, turn, 300); fflush(stdout); _exit(0); }
    Server s{m, name,
             std::string("Flash 20,6M (Mamba-3 + MLA), ") + (bits == 4 ? "int8/int4" : "int8") +
#if defined(__AVX2__)
                 ", C++ AVX2"
#else
                 ", C++ NEON"
#endif
                 + ", " + std::to_string(threads) + " luồng + MTP" + (batch > 0 ? ", ghép " + std::to_string(batch) + " hội thoại mỗi luồng" : ""),
             key, (size_t)sessions, turn};
    s.rss_start = rss_mb();
    return s.run(host, port);
} catch (const std::exception& e) {
    fprintf(stderr, "dora_web_native: %s\n", e.what());
    return 1;
}
