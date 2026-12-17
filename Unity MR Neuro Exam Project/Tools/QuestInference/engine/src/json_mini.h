// Tiny JSON reader (objects, arrays, strings, numbers, bools, null). Enough for data/weights.json.
#pragma once
#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace qi {
struct Json {
  enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
  bool b = false;
  double num = 0;
  std::string str;
  std::vector<Json> arr;
  std::map<std::string, Json> obj;

  const Json& operator[](const std::string& k) const {
    auto it = obj.find(k);
    if (it == obj.end()) throw std::runtime_error("json: missing key " + k);
    return it->second;
  }
  const Json& operator[](size_t i) const { return arr.at(i); }
  bool has(const std::string& k) const { return obj.count(k) != 0; }
  size_t size() const { return type == Arr ? arr.size() : obj.size(); }

  static Json parse(const std::string& s) {
    size_t p = 0;
    Json j = value(s, p);
    return j;
  }

 private:
  static void ws(const std::string& s, size_t& p) {
    while (p < s.size() && (s[p] == ' ' || s[p] == '\n' || s[p] == '\r' || s[p] == '\t')) ++p;
  }
  static Json value(const std::string& s, size_t& p) {
    ws(s, p);
    if (p >= s.size()) throw std::runtime_error("json: eof");
    Json j;
    char c = s[p];
    if (c == '{') {
      j.type = Obj; ++p; ws(s, p);
      if (s[p] == '}') { ++p; return j; }
      for (;;) {
        ws(s, p);
        std::string k = string(s, p);
        ws(s, p);
        if (s[p++] != ':') throw std::runtime_error("json: expected :");
        j.obj[k] = value(s, p);
        ws(s, p);
        if (s[p] == ',') { ++p; continue; }
        if (s[p] == '}') { ++p; break; }
        throw std::runtime_error("json: expected , or }");
      }
    } else if (c == '[') {
      j.type = Arr; ++p; ws(s, p);
      if (s[p] == ']') { ++p; return j; }
      for (;;) {
        j.arr.push_back(value(s, p));
        ws(s, p);
        if (s[p] == ',') { ++p; continue; }
        if (s[p] == ']') { ++p; break; }
        throw std::runtime_error("json: expected , or ]");
      }
    } else if (c == '"') {
      j.type = Str; j.str = string(s, p);
    } else if (s.compare(p, 4, "true") == 0) { j.type = Bool; j.b = true; p += 4; }
    else if (s.compare(p, 5, "false") == 0) { j.type = Bool; p += 5; }
    else if (s.compare(p, 4, "null") == 0) { p += 4; }
    else {
      char* end = nullptr;
      j.type = Num; j.num = strtod(s.c_str() + p, &end);
      if (end == s.c_str() + p) throw std::runtime_error("json: bad value");
      p = (size_t)(end - s.c_str());
    }
    return j;
  }
  static std::string string(const std::string& s, size_t& p) {
    if (s[p] != '"') throw std::runtime_error("json: expected string");
    ++p;
    std::string out;
    while (p < s.size() && s[p] != '"') {
      if (s[p] == '\\') {
        ++p;
        char e = s[p];
        if (e == 'n') out += '\n'; else if (e == 't') out += '\t'; else if (e == 'u') { out += '?'; p += 4; }
        else out += e;
        ++p;
      } else out += s[p++];
    }
    ++p;
    return out;
  }
};
}  // namespace qi
