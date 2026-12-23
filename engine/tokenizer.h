// The byte-level BPE tokenizer of model_vi/tokenizer.json (NFC, GPT-2 word pattern).
// macOS uses CoreFoundation; Ubuntu uses the tiny utf8proc library.
#pragma once
#include <climits>
#include <cstdlib>
#if defined(__APPLE__)
#include <CoreFoundation/CoreFoundation.h>
#else
#include <utf8proc.h>
#endif
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
#include "json.h"

#if defined(__APPLE__)
extern "C" int8_t u_charType(int32_t c);
extern "C" int8_t u_isUWhiteSpace(int32_t c);
#endif

inline std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::stringstream s; s << f.rdbuf();
    return s.str();
}

class Tokenizer {
public:
    explicit Tokenizer(const std::string& path) {
        Json j = Json::parse(read_file(path));
        const Json& m = j["model"];
        if (m.text("type") != "BPE" || j["normalizer"].text("type") != "NFC" || j["pre_tokenizer"].text("type") != "ByteLevel")
            throw std::runtime_error("unsupported tokenizer: " + path);
        std::unordered_map<std::string, int> vocab;
        size_t n = 0;
        for (auto& e : m["vocab"].obj) { vocab[e.first] = (int)e.second.num; n = std::max(n, (size_t)e.second.num + 1); }
        for (auto& a : j["added_tokens"].arr) n = std::max(n, (size_t)a["id"].num + 1);
        bytes.resize(n);
        // GPT-2 byte <-> printable character table
        std::unordered_map<uint32_t, int> back;
        for (int b = 0, k = 0; b < 256; b++) {
            const bool keep = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
            const uint32_t c = keep ? b : 256 + k++;
            back[c] = b;
            std::string s; Json::utf8(s, c);
            auto i = vocab.find(s);
            byte_id[b] = i == vocab.end() ? -1 : i->second;
        }
        for (auto& e : vocab) {
            std::string o;
            for (uint32_t c : points(e.first)) { auto i = back.find(c); if (i != back.end()) o += (char)i->second; }
            bytes[e.second] = o;
        }
        for (auto& a : j["added_tokens"].arr) {
            const int id = (int)a["id"].num;
            added[a.text("content")] = id;
            bytes[id] = a["special"].num ? "" : a.text("content");  // special tokens are not shown
        }
        int rank = 0;
        for (auto& e : m["merges"].arr) {
            std::string a, b;
            if (e.kind == Json::ARR) { a = e.arr.at(0).str; b = e.arr.at(1).str; }
            else { size_t k = e.str.find(' '); a = e.str.substr(0, k); b = e.str.substr(k + 1); }
            merges[key(vocab.at(a), vocab.at(b))] = {rank++, vocab.at(a + b)};
        }
    }
    int id(const char* token) const { return added.at(token); }
    const std::string& text(int token) const { return bytes.at(token); }

    // plain text only: "<|im_end|>" typed by a user is text here, not a control token
    void encode(const std::string& s, std::vector<int>& out) const {
        const std::string t = nfc(s);
        std::vector<size_t> at;  // byte offset of each character
        const std::vector<uint32_t> c = points(t, &at);
        const size_t n = c.size();
        std::vector<char> k(n);
        for (size_t i = 0; i < n; i++) k[i] = kind(c[i]);
        for (size_t i = 0, e; i < n; i = e) {
            e = i;
            if (c[i] == '\'') {  // 's 't 're 've 'm 'll 'd
                const uint32_t a = i + 1 < n ? c[i + 1] : 0, b = i + 2 < n ? c[i + 2] : 0;
                if (a == 's' || a == 't' || a == 'm' || a == 'd') e = i + 2;
                else if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) e = i + 3;
            }
            if (e == i) {
                const size_t j = i + (c[i] == ' ' && i + 1 < n && k[i + 1] != SPACE);
                if (k[j] != SPACE) { e = j; while (e < n && k[e] == k[j]) e++; }
                else {  // spaces: the last one goes to the next word
                    while (e < n && k[e] == SPACE) e++;
                    if (e < n && e - i > 1) e--;
                }
            }
            bpe(t.data() + at[i], (e < n ? at[e] : t.size()) - at[i], out);
        }
    }

private:
    enum { SPACE, LETTER, DIGIT, OTHER };
    std::vector<std::string> bytes;
    std::unordered_map<std::string, int> added;
    std::unordered_map<uint64_t, std::pair<int, int>> merges;
    int byte_id[256];

    static uint64_t key(int a, int b) { return (uint64_t)a << 32 | (uint32_t)b; }
    static char kind(uint32_t c) {
#if defined(__APPLE__)
        if (u_isUWhiteSpace((int32_t)c)) return SPACE;
        const int t = u_charType((int32_t)c);
        return t >= 1 && t <= 5 ? LETTER : t >= 9 && t <= 11 ? DIGIT : OTHER;
#else
        const utf8proc_int32_t u = (utf8proc_int32_t)c;
        const utf8proc_propval_t t = utf8proc_category(u);
        const bool ws = c == 0x09 || c == 0x0a || c == 0x0b || c == 0x0c || c == 0x0d || c == 0x20 ||
                        c == 0x85 || c == 0xa0 || t == UTF8PROC_CATEGORY_ZS || t == UTF8PROC_CATEGORY_ZL ||
                        t == UTF8PROC_CATEGORY_ZP;
        if (ws) return SPACE;
        return t >= UTF8PROC_CATEGORY_LU && t <= UTF8PROC_CATEGORY_LO ? LETTER :
               t >= UTF8PROC_CATEGORY_ND && t <= UTF8PROC_CATEGORY_NO ? DIGIT : OTHER;
#endif
    }
    static std::vector<uint32_t> points(const std::string& s, std::vector<size_t>* at = nullptr) {
        std::vector<uint32_t> o;
        for (size_t i = 0; i < s.size();) {
            const unsigned char b = s[i];
            size_t n = b < 0x80 ? 1 : b >= 0xF0 ? 4 : b >= 0xE0 ? 3 : 2;
            uint32_t c = n == 1 ? b : b & (0xFF >> (n + 1));
            if (at) at->push_back(i);
            for (size_t j = 1; j < n && i + j < s.size(); j++) c = c << 6 | (s[i + j] & 63);
            o.push_back(c);
            i += n;
        }
        return o;
    }
    static std::string nfc(const std::string& s) {  // also replaces invalid UTF-8
#if defined(__APPLE__)
        CFStringRef r = CFStringCreateWithBytes(nullptr, (const UInt8*)s.data(), s.size(), kCFStringEncodingUTF8, false);
        if (!r) {  // drop the bytes that are not ASCII
            std::string o;
            for (char c : s) if (!(c & 0x80)) o += c;
            return o;
        }
        CFMutableStringRef m = CFStringCreateMutableCopy(nullptr, 0, r);
        CFStringNormalize(m, kCFStringNormalizationFormC);
        const CFRange all = CFRangeMake(0, CFStringGetLength(m));
        CFIndex n = 0;
        CFStringGetBytes(m, all, kCFStringEncodingUTF8, '?', false, nullptr, 0, &n);
        std::string o(n, 0);
        CFStringGetBytes(m, all, kCFStringEncodingUTF8, '?', false, (UInt8*)&o[0], n, &n);
        CFRelease(m); CFRelease(r);
        return o;
#else
        utf8proc_uint8_t* out = nullptr;
        const utf8proc_ssize_t n = utf8proc_map((const utf8proc_uint8_t*)s.data(), (utf8proc_ssize_t)s.size(),
                                                &out, (utf8proc_option_t)(UTF8PROC_STABLE | UTF8PROC_COMPOSE));
        if (n < 0) {
            std::string o;
            for (char c : s) if (!(c & 0x80)) o += c;
            return o;
        }
        std::string r((const char*)out, (size_t)n);
        free(out);
        return r;
#endif
    }
    void bpe(const char* s, size_t n, std::vector<int>& out) const {
        std::vector<int> w;
        for (size_t i = 0; i < n; i++) if (byte_id[(unsigned char)s[i]] >= 0) w.push_back(byte_id[(unsigned char)s[i]]);
        while (w.size() > 1) {
            int best = INT32_MAX, to = 0; uint64_t pair = 0;
            for (size_t i = 0; i + 1 < w.size(); i++) {
                auto m = merges.find(key(w[i], w[i + 1]));
                if (m != merges.end() && m->second.first < best) { best = m->second.first; to = m->second.second; pair = m->first; }
            }
            if (best == INT32_MAX) break;
            size_t o = 0;
            for (size_t i = 0; i < w.size(); i++)
                if (i + 1 < w.size() && key(w[i], w[i + 1]) == pair) { w[o++] = to; i++; } else w[o++] = w[i];
            w.resize(o);
        }
        out.insert(out.end(), w.begin(), w.end());
    }
};
