// Minimal JSON reader (tokenizer.json, config.json, requests) and string escaping.
#pragma once
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

struct Json {
    enum Kind { NUL, BOOL, NUM, STR, ARR, OBJ } kind = NUL;
    double num = 0;
    std::string str;
    std::vector<Json> arr;
    std::vector<std::pair<std::string, Json>> obj;

    const Json* find(const char* k) const { for (auto& e : obj) if (e.first == k) return &e.second; return nullptr; }
    const Json& operator[](const char* k) const { auto* j = find(k); if (!j) throw std::runtime_error(std::string("missing key ") + k); return *j; }
    std::string text(const char* k) const { auto* j = find(k); return j && j->kind == STR ? j->str : ""; }
    double number(const char* k, double d) const { auto* j = find(k); return j && j->kind == NUM ? j->num : d; }

    static Json parse(const std::string& s) {
        const char *p = s.c_str(), *e = p + s.size();
        Json j = value(p, e, 0);
        ws(p, e);
        if (p != e) bad();
        return j;
    }
    static void utf8(std::string& o, uint32_t c) {
        if (c < 0x80) o += (char)c;
        else if (c < 0x800) { o += (char)(0xC0 | c >> 6); o += (char)(0x80 | (c & 63)); }
        else if (c < 0x10000) { o += (char)(0xE0 | c >> 12); o += (char)(0x80 | (c >> 6 & 63)); o += (char)(0x80 | (c & 63)); }
        else { o += (char)(0xF0 | c >> 18); o += (char)(0x80 | (c >> 12 & 63)); o += (char)(0x80 | (c >> 6 & 63)); o += (char)(0x80 | (c & 63)); }
    }
    static std::string quote(const std::string& s) {
        std::string o = "\"";
        char b[8];
        for (unsigned char c : s) {
            if (c == '"' || c == '\\') { o += '\\'; o += (char)c; }
            else if (c < 32) { snprintf(b, sizeof b, "\\u%04x", c); o += b; }
            else o += (char)c;
        }
        return o + "\"";
    }

private:
    [[noreturn]] static void bad() { throw std::runtime_error("invalid JSON"); }
    static void ws(const char*& p, const char* e) { while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) p++; }
    static uint32_t hex4(const char*& p, const char* e) {
        if (e - p < 4) bad();
        uint32_t v = 0;
        for (int i = 0; i < 4; i++) {
            char c = *p++;
            v = v * 16 + (c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : (bad(), 0));
        }
        return v;
    }
    static std::string string(const char*& p, const char* e) {
        std::string o;
        for (p++;;) {
            if (p >= e) bad();
            char c = *p++;
            if (c == '"') return o;
            if (c != '\\') { o += c; continue; }
            if (p >= e) bad();
            switch (c = *p++) {
                case 'n': o += '\n'; break; case 't': o += '\t'; break; case 'r': o += '\r'; break;
                case 'b': o += '\b'; break; case 'f': o += '\f'; break;
                case 'u': {
                    uint32_t u = hex4(p, e);
                    if (u >= 0xD800 && u < 0xDC00 && e - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                        p += 2;
                        uint32_t l = hex4(p, e);
                        u = l >= 0xDC00 && l < 0xE000 ? 0x10000 + ((u - 0xD800) << 10) + (l - 0xDC00) : 0xFFFD;
                    } else if (u >= 0xD800 && u < 0xE000) u = 0xFFFD;
                    utf8(o, u); break;
                }
                default: o += c;
            }
        }
    }
    static Json value(const char*& p, const char* e, int depth) {
        ws(p, e);
        if (p >= e || depth > 64) bad();
        Json j;
        if (*p == '"') { j.kind = STR; j.str = string(p, e); return j; }
        if (*p == '{' || *p == '[') {
            const bool o = *p++ == '{';
            const char close = o ? '}' : ']';
            j.kind = o ? OBJ : ARR;
            ws(p, e);
            if (p < e && *p == close) { p++; return j; }
            for (;;) {
                std::string k;
                if (o) { ws(p, e); if (p >= e || *p != '"') bad(); k = string(p, e); ws(p, e); if (p >= e || *p++ != ':') bad(); }
                Json v = value(p, e, depth + 1);
                if (o) j.obj.emplace_back(std::move(k), std::move(v)); else j.arr.push_back(std::move(v));
                ws(p, e);
                if (p >= e) bad();
                char c = *p++;
                if (c == close) return j;
                if (c != ',') bad();
            }
        }
        auto word = [&](const char* w) { size_t n = strlen(w); if ((size_t)(e - p) < n || strncmp(p, w, n)) return false; p += n; return true; };
        if (word("null")) return j;
        if (word("true")) { j.kind = BOOL; j.num = 1; return j; }
        if (word("false")) { j.kind = BOOL; return j; }
        char* q;
        j.num = strtod(p, &q);
        if (q == p) bad();
        p = q; j.kind = NUM;
        return j;
    }
};
