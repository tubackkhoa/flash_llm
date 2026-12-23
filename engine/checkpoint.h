// Reads a PyTorch checkpoint {'config': {...}, 'model': state_dict} (trainer/train_flash*.py) without
// PyTorch: an uncompressed zip whose data.pkl lists the tensors; only the pickle opcodes such files use.
#pragma once
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "half_convert.h"

struct Checkpoint {
    struct Obj;
    using P = std::shared_ptr<Obj>;
    struct Obj {
        enum Kind { NONE, NUM, STR, TUPLE, DICT, GLOBAL, STORAGE, TENSOR, MARK } kind = NONE;
        double num = 0;
        std::string str;                      // STR, GLOBAL; STORAGE: file name, with `half`
        std::vector<P> items;                 // TUPLE
        std::vector<std::pair<P, P>> kv;      // DICT
        bool half = false;
        size_t offset = 0;                    // TENSOR (storage in items[0])
        std::vector<int> shape;
    };
    std::map<std::string, P> config, tensors;

    explicit Checkpoint(const std::string& path) {
        int fd = open(path.c_str(), O_RDONLY);
        struct stat st;
        if (fd < 0 || fstat(fd, &st)) { if (fd >= 0) close(fd); throw std::runtime_error("cannot open " + path); }
        size = st.st_size;
        base = (const uint8_t*)mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (base == MAP_FAILED) throw std::runtime_error("cannot map " + path);
        zip();
        const std::pair<size_t, size_t>* pkl = nullptr;
        for (auto& f : files) if (f.first.size() > 8 && f.first.compare(f.first.size() - 8, 8, "data.pkl") == 0) {
            pkl = &f.second; root = f.first.substr(0, f.first.size() - 8);
        }
        if (!pkl) throw std::runtime_error("no data.pkl: not a PyTorch checkpoint");
        P top = unpickle(base + pkl->first, pkl->second);
        for (auto& e : top->kv) {
            auto& dst = e.first->str == "config" ? config : tensors;
            if (e.first->str == "config" || e.first->str == "model") for (auto& x : e.second->kv) dst[x.first->str] = x.second;
        }
        if (config.empty() || tensors.empty()) throw std::runtime_error("checkpoint without 'config' and 'model'");
    }
    ~Checkpoint() { munmap((void*)base, size); }
    Checkpoint(const Checkpoint&) = delete;

    double num(const std::string& k) const { return at(config, k)->num; }
    const std::string& str(const std::string& k) const { return at(config, k)->str; }
    // the tensor as float32, checked against the expected number of values
    std::vector<float> get(const std::string& name, size_t expect) const {
        const P& t = at(tensors, name);
        size_t n = 1;
        for (int d : t->shape) n *= d;
        if (t->kind != Obj::TENSOR || n != expect) throw std::runtime_error("unexpected shape of " + name);
        const P& s = t->items[0];
        auto f = files.find(root + "data/" + s->str);
        const size_t w = s->half ? 2 : 4;
        if (f == files.end() || (t->offset + n) * w > f->second.second) throw std::runtime_error("missing data of " + name);
        const uint8_t* p = base + f->second.first + t->offset * w;
        std::vector<float> o(n);
        if (s->half) for (size_t i = 0; i < n; i++) { uint16_t h; memcpy(&h, p + 2 * i, 2); o[i] = half_to_f32(h); }
        else memcpy(o.data(), p, n * 4);
        return o;
    }

private:
    const uint8_t* base; size_t size;
    std::map<std::string, std::pair<size_t, size_t>> files;  // name -> offset, size
    std::string root;

    static const P& at(const std::map<std::string, P>& m, const std::string& k) {
        auto i = m.find(k);
        if (i == m.end()) throw std::runtime_error("checkpoint has no " + k);
        return i->second;
    }
    template <class T> T rd(size_t o) const {
        if (o + sizeof(T) > size) throw std::runtime_error("damaged checkpoint");
        T v; memcpy(&v, base + o, sizeof v); return v;
    }
    void zip() {
        size_t e = size < 22 ? 0 : size - 22;
        while (e > 0 && rd<uint32_t>(e) != 0x06054b50) e--;
        if (size < 22 || rd<uint32_t>(e) != 0x06054b50) throw std::runtime_error("not a zip checkpoint");
        size_t n = rd<uint16_t>(e + 10), o = rd<uint32_t>(e + 16);
        for (size_t i = 0; i < n; i++) {
            if (rd<uint32_t>(o) != 0x02014b50) throw std::runtime_error("damaged zip directory");
            size_t len = rd<uint32_t>(o + 24), nl = rd<uint16_t>(o + 28), xl = rd<uint16_t>(o + 30), cl = rd<uint16_t>(o + 32), lo = rd<uint32_t>(o + 42);
            if (rd<uint16_t>(o + 10) != 0) throw std::runtime_error("compressed checkpoint");
            if (o + 46 + nl > size) throw std::runtime_error("damaged zip directory");
            std::string name((const char*)base + o + 46, nl);
            size_t data = lo + 30 + rd<uint16_t>(lo + 26) + rd<uint16_t>(lo + 28);
            if (data + len > size) throw std::runtime_error("truncated checkpoint");
            files[name] = {data, len};
            o += 46 + nl + xl + cl;
        }
    }
    static P make(Obj::Kind k, double v = 0) { P p = std::make_shared<Obj>(); p->kind = k; p->num = v; return p; }
    static P reduce(const P& f, const P& a) {
        if (f->str == "collections OrderedDict") return make(Obj::DICT);
        if (f->str == "torch._utils _rebuild_tensor_v2") {
            P t = make(Obj::TENSOR);
            t->items = {a->items.at(0)};
            t->offset = (size_t)a->items.at(1)->num;
            for (auto& d : a->items.at(2)->items) t->shape.push_back((int)d->num);
            long s = 1;
            for (int i = (int)t->shape.size() - 1; i >= 0; i--) {
                if (t->shape[i] > 1 && (long)a->items.at(3)->items.at(i)->num != s) throw std::runtime_error("transposed tensor in checkpoint");
                s *= t->shape[i];
            }
            return t;
        }
        throw std::runtime_error("unsupported object in checkpoint: " + f->str);
    }
    static P unpickle(const uint8_t* p, size_t n) {
        const uint8_t* end = p + n;
        std::vector<P> st; std::map<uint32_t, P> memo;
        auto need = [&](size_t k) { if ((size_t)(end - p) < k) throw std::runtime_error("damaged pickle"); };
        auto u = [&](int k) { need(k); uint32_t v = 0; for (int i = 0; i < k; i++) v |= (uint32_t)p[i] << (8 * i); p += k; return v; };
        auto pop = [&] { if (st.empty()) throw std::runtime_error("damaged pickle"); P x = st.back(); st.pop_back(); return x; };
        auto line = [&] { std::string s; for (;;) { need(1); char c = *p++; if (c == '\n') return s; s += c; } };
        auto to_mark = [&] { std::vector<P> v; for (;;) { P x = pop(); if (x->kind == Obj::MARK) break; v.insert(v.begin(), x); } return v; };
        auto tuple = [&](std::vector<P> v) { P t = make(Obj::TUPLE); t->items = std::move(v); st.push_back(t); };
        for (;;) {
            const uint32_t op = u(1);
            switch (op) {
                case 0x80: u(1); break;                                  // PROTO
                case '.': return pop();                                  // STOP
                case '(': st.push_back(make(Obj::MARK)); break;
                case '}': st.push_back(make(Obj::DICT)); break;
                case ')': tuple({}); break;
                case 't': tuple(to_mark()); break;
                case 0x85: { P a = pop(); tuple({a}); break; }
                case 0x86: { P b = pop(), a = pop(); tuple({a, b}); break; }
                case 0x87: { P c = pop(), b = pop(), a = pop(); tuple({a, b, c}); break; }
                case 'N': st.push_back(make(Obj::NONE)); break;
                case 0x88: st.push_back(make(Obj::NUM, 1)); break;       // True
                case 0x89: st.push_back(make(Obj::NUM, 0)); break;       // False
                case 'J': st.push_back(make(Obj::NUM, (int32_t)u(4))); break;
                case 'K': st.push_back(make(Obj::NUM, u(1))); break;
                case 'M': st.push_back(make(Obj::NUM, u(2))); break;
                case 'G': { uint64_t v = 0; need(8); for (int i = 0; i < 8; i++) v = v << 8 | *p++; double d; memcpy(&d, &v, 8); st.push_back(make(Obj::NUM, d)); break; }
                case 'X': { size_t k = u(4); need(k); P s = make(Obj::STR); s->str.assign((const char*)p, k); p += k; st.push_back(s); break; }
                case 'c': { P g = make(Obj::GLOBAL); g->str = line(); g->str += " " + line(); st.push_back(g); break; }
                case 'q': memo[u(1)] = st.back(); break;
                case 'r': memo[u(4)] = st.back(); break;
                case 'h': st.push_back(memo.at(u(1))); break;
                case 'j': st.push_back(memo.at(u(4))); break;
                case 'R': { P a = pop(), f = pop(); st.push_back(reduce(f, a)); break; }
                case 'Q': {                                              // ('storage', type, key, device, size)
                    P a = pop(), s = make(Obj::STORAGE);
                    const std::string& t = a->items.at(1)->str;
                    if (t != "torch HalfStorage" && t != "torch FloatStorage") throw std::runtime_error("unsupported dtype: " + t);
                    s->half = t == "torch HalfStorage"; s->str = a->items.at(2)->str;
                    st.push_back(s); break;
                }
                case 's': { P v = pop(), k = pop(); st.back()->kv.push_back({k, v}); break; }
                case 'u': { auto v = to_mark(); for (size_t i = 0; i + 1 < v.size(); i += 2) st.back()->kv.push_back({v[i], v[i + 1]}); break; }
                default: throw std::runtime_error("unsupported pickle opcode " + std::to_string(op));
            }
        }
    }
};
