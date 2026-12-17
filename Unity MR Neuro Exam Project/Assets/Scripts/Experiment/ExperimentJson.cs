using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;

namespace Experiment
{
    /// <summary>Tiny JSON reader/writer (objects, arrays, strings, numbers, bools, null) so the bridge needs no packages.</summary>
    public static class ExperimentJson
    {
        public readonly struct JsonRaw
        {
            public readonly string Json;
            public JsonRaw(string json) { Json = json; }
        }

        public static object Parse(string s)
        {
            int i = 0;
            object v = ReadValue(s, ref i);
            SkipWs(s, ref i);
            if (i != s.Length) throw new FormatException("trailing characters at " + i);
            return v;
        }

        private static void SkipWs(string s, ref int i) { while (i < s.Length && char.IsWhiteSpace(s[i])) i++; }

        private static object ReadValue(string s, ref int i)
        {
            SkipWs(s, ref i);
            if (i >= s.Length) throw new FormatException("unexpected end");
            char c = s[i];
            if (c == '{')
            {
                var d = new Dictionary<string, object>();
                i++; SkipWs(s, ref i);
                if (i < s.Length && s[i] == '}') { i++; return d; }
                while (true)
                {
                    SkipWs(s, ref i);
                    string key = ReadString(s, ref i);
                    SkipWs(s, ref i);
                    if (i >= s.Length || s[i] != ':') throw new FormatException("expected colon at " + i);
                    i++;
                    d[key] = ReadValue(s, ref i);
                    SkipWs(s, ref i);
                    if (i < s.Length && s[i] == ',') { i++; continue; }
                    if (i < s.Length && s[i] == '}') { i++; return d; }
                    throw new FormatException("expected comma or close brace at " + i);
                }
            }
            if (c == '[')
            {
                var l = new List<object>();
                i++; SkipWs(s, ref i);
                if (i < s.Length && s[i] == ']') { i++; return l; }
                while (true)
                {
                    l.Add(ReadValue(s, ref i));
                    SkipWs(s, ref i);
                    if (i < s.Length && s[i] == ',') { i++; continue; }
                    if (i < s.Length && s[i] == ']') { i++; return l; }
                    throw new FormatException("expected comma or close bracket at " + i);
                }
            }
            if (c == '"') return ReadString(s, ref i);
            if (string.CompareOrdinal(s, i, "true", 0, 4) == 0) { i += 4; return true; }
            if (string.CompareOrdinal(s, i, "false", 0, 5) == 0) { i += 5; return false; }
            if (string.CompareOrdinal(s, i, "null", 0, 4) == 0) { i += 4; return null; }
            int start = i;
            while (i < s.Length && "+-0123456789.eE".IndexOf(s[i]) >= 0) i++;
            if (start == i) throw new FormatException("unexpected character " + c + " at " + i);
            return double.Parse(s.Substring(start, i - start), CultureInfo.InvariantCulture);
        }

        private static string ReadString(string s, ref int i)
        {
            if (i >= s.Length || s[i] != '"') throw new FormatException("expected string at " + i);
            i++;
            var sb = new StringBuilder();
            while (i < s.Length)
            {
                char c = s[i++];
                if (c == '"') return sb.ToString();
                if (c != '\\') { sb.Append(c); continue; }
                if (i >= s.Length) break;
                char e = s[i++];
                switch (e)
                {
                    case 'n': sb.Append('\n'); break;
                    case 'r': sb.Append('\r'); break;
                    case 't': sb.Append('\t'); break;
                    case 'b': sb.Append('\b'); break;
                    case 'f': sb.Append('\f'); break;
                    case 'u': sb.Append((char)Convert.ToInt32(s.Substring(i, 4), 16)); i += 4; break;
                    default: sb.Append(e); break;
                }
            }
            throw new FormatException("unterminated string");
        }

        public static string Quote(string s)
        {
            if (s == null) return "null";
            var sb = new StringBuilder(s.Length + 2);
            sb.Append('"');
            foreach (char c in s)
            {
                switch (c)
                {
                    case '"': sb.Append("\\\""); break;
                    case '\\': sb.Append("\\\\"); break;
                    case '\n': sb.Append("\\n"); break;
                    case '\r': sb.Append("\\r"); break;
                    case '\t': sb.Append("\\t"); break;
                    default:
                        if (c < 0x20) sb.Append("\\u").Append(((int)c).ToString("x4"));
                        else sb.Append(c);
                        break;
                }
            }
            return sb.Append('"').ToString();
        }

        /// <summary>Serializes primitives, strings, nested dictionaries/lists and JsonRaw.</summary>
        public static string Write(object v)
        {
            switch (v)
            {
                case null: return "null";
                case JsonRaw r: return r.Json;
                case string s: return Quote(s);
                case bool b: return b ? "true" : "false";
                case float f: return float.IsFinite(f) ? f.ToString("R", CultureInfo.InvariantCulture) : "null";
                case double d: return double.IsFinite(d) ? d.ToString("R", CultureInfo.InvariantCulture) : "null";
                case long or int or short or byte or uint or ulong:
                    return Convert.ToString(v, CultureInfo.InvariantCulture);
                case System.Collections.IDictionary dict:
                {
                    var sb = new StringBuilder("{");
                    bool first = true;
                    foreach (System.Collections.DictionaryEntry e in dict)
                    {
                        if (!first) sb.Append(',');
                        first = false;
                        sb.Append(Quote(e.Key.ToString())).Append(':').Append(Write(e.Value));
                    }
                    return sb.Append('}').ToString();
                }
                case System.Collections.IEnumerable list:
                {
                    var sb = new StringBuilder("[");
                    bool first = true;
                    foreach (object o in list)
                    {
                        if (!first) sb.Append(',');
                        first = false;
                        sb.Append(Write(o));
                    }
                    return sb.Append(']').ToString();
                }
                default:
                    return Quote(v.ToString());
            }
        }

        public static string Str(Dictionary<string, object> o, string k, string def = null) =>
            o.TryGetValue(k, out object v) && v != null ? (v is string s ? s : Write(v)) : def;

        public static double Num(Dictionary<string, object> o, string k, double def)
        {
            if (!o.TryGetValue(k, out object v)) return def;
            if (v is double d) return d;
            if (v is string s && double.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out double p)) return p;
            return def;
        }

        public static bool Bool(Dictionary<string, object> o, string k, bool def)
        {
            if (!o.TryGetValue(k, out object v)) return def;
            if (v is bool b) return b;
            if (v is double d) return d != 0;
            if (v is string s && bool.TryParse(s, out bool p)) return p;
            return def;
        }
    }
}
