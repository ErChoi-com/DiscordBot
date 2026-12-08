package fleet

// Text helpers ported from services/ats_service.py. Every function here feeds a
// stored field (description, date_posted, location), and downstream code --
// the term tagger, the semantic gate, the archive dedup -- reads those fields
// byte for byte. So each one follows the Python algorithm step for step rather
// than "doing the same thing" idiomatically; the parity harness compares them.

import (
	"encoding/json"
	"fmt"
	"html"
	"regexp"
	"strconv"
	"strings"
	"time"
	"unicode"
)

var tagRE = regexp.MustCompile(`<[^>]+>`)

// pyIsSpace is Python's str.isspace, which str.split() uses. Go's
// unicode.IsSpace agrees except for the four ASCII separators 0x1c-0x1f.
func pyIsSpace(r rune) bool {
	if r >= 0x1c && r <= 0x1f {
		return true
	}
	return unicode.IsSpace(r)
}

// collapseSpace is Python's " ".join(text.split()).
func collapseSpace(text string) string {
	return strings.Join(strings.FieldsFunc(text, pyIsSpace), " ")
}

// HTMLToText is ats_service._html_to_text: unescape entities, replace tags
// with a space, drop soft hyphens, turn BOM/ZWSP/word-joiner into a space,
// collapse whitespace.
func HTMLToText(raw string) string {
	text := raw
	if text == "" {
		return ""
	}
	if strings.Contains(text, "&") {
		text = PyUnescape(text)
	}
	if strings.Contains(text, "<") {
		text = tagRE.ReplaceAllString(text, " ")
	}
	if !isASCII(text) {
		text = strings.ReplaceAll(text, string(rune(0x00AD)), "")
		text = strings.NewReplacer(string(rune(0xFEFF)), " ", string(rune(0x200B)), " ",
			string(rune(0x2060)), " ").Replace(text)
	}
	return collapseSpace(text)
}

func isASCII(s string) bool {
	for i := 0; i < len(s); i++ {
		if s[i] >= 0x80 {
			return false
		}
	}
	return true
}

// Python's html.unescape charref pattern.
var charrefRE = regexp.MustCompile(`&(#[0-9]+;?|#[xX][0-9a-fA-F]+;?|[^\t\n\f <&#;]{1,32};?)`)

// html._invalid_charrefs: numeric references the HTML5 spec remaps.
var invalidCharrefs = map[int]string{
	0x00: "�", 0x0d: "\r", 0x80: "€", 0x81: string(rune(0x81)), 0x82: "‚",
	0x83: "ƒ", 0x84: "„", 0x85: "…", 0x86: "†", 0x87: "‡",
	0x88: "ˆ", 0x89: "‰", 0x8a: "Š", 0x8b: "‹", 0x8c: "Œ",
	0x8d: string(rune(0x8d)), 0x8e: "Ž", 0x8f: string(rune(0x8f)), 0x90: string(rune(0x90)), 0x91: "‘",
	0x92: "’", 0x93: "“", 0x94: "”", 0x95: "•", 0x96: "–",
	0x97: "—", 0x98: "˜", 0x99: "™", 0x9a: "š", 0x9b: "›",
	0x9c: "œ", 0x9d: string(rune(0x9d)), 0x9e: "ž", 0x9f: "Ÿ",
}

// html._invalid_codepoints: references Python drops entirely.
func invalidCodepoint(n int) bool {
	switch {
	case n >= 0x1 && n <= 0x8, n == 0xb, n >= 0xe && n <= 0x1f, n >= 0x7f && n <= 0x9f,
		n >= 0xfdd0 && n <= 0xfdef:
		return true
	}
	low := n & 0xffff
	return (low == 0xfffe || low == 0xffff) && n <= 0x10ffff
}

// PyUnescape is Python's html.unescape. Numeric references follow Python's
// rules exactly (including dropping the invalid code points); named ones are
// resolved by Go's html package, which implements the same HTML5 table and the
// same longest-legacy-prefix rule.
func PyUnescape(s string) string {
	if !strings.Contains(s, "&") {
		return s
	}
	return charrefRE.ReplaceAllStringFunc(s, func(m string) string {
		body := m[1:]
		if strings.HasPrefix(body, "#") {
			var num int64
			var err error
			digits := strings.TrimSuffix(body[1:], ";")
			if strings.HasPrefix(digits, "x") || strings.HasPrefix(digits, "X") {
				num, err = strconv.ParseInt(digits[1:], 16, 64)
			} else {
				num, err = strconv.ParseInt(digits, 10, 64)
			}
			if err != nil {
				// Overflow: Python's int() never overflows, and anything this
				// large is > 0x10FFFF.
				return "�"
			}
			n := int(num)
			if r, ok := invalidCharrefs[n]; ok {
				return r
			}
			if (n >= 0xD800 && n <= 0xDFFF) || n > 0x10FFFF {
				return "�"
			}
			if invalidCodepoint(n) {
				return ""
			}
			return string(rune(n))
		}
		return html.UnescapeString(m)
	})
}

// StripTags is ats_service._strip_tags (the rendered-board helper, which only
// knows six entities).
var anySpaceRE = regexp.MustCompile(`\s+`)

func StripTags(fragment string) string {
	text := tagRE.ReplaceAllString(fragment, " ")
	text = strings.NewReplacer("&amp;", "&", "&#039;", "'", "&quot;", `"`, "&nbsp;", " ",
		"&lt;", "<", "&gt;", ">").Replace(text)
	return strings.TrimFunc(pyRegexSpace(text), pyIsSpace)
}

// pyRegexSpace is re.sub(r"\s+", " ", text) with Python's Unicode \s.
func pyRegexSpace(text string) string {
	var b strings.Builder
	inSpace := false
	for _, r := range text {
		if pyIsSpace(r) {
			if !inSpace {
				b.WriteByte(' ')
			}
			inSpace = true
			continue
		}
		inSpace = false
		b.WriteRune(r)
	}
	return b.String()
}

// Str is Python's str(value or "") for the JSON values the scrapers read.
func Str(v any) string {
	switch t := v.(type) {
	case nil:
		return ""
	case string:
		return t
	case bool:
		if !t {
			return ""
		}
		return "True"
	case json.Number:
		if t.String() == "0" {
			return ""
		}
		return pyNumber(t)
	case float64:
		if t == 0 {
			return ""
		}
		return pyNumber(json.Number(strconv.FormatFloat(t, 'f', -1, 64)))
	case []any:
		if len(t) == 0 {
			return ""
		}
		return pyRepr(t)
	case map[string]any:
		if len(t) == 0 {
			return ""
		}
		return pyRepr(t)
	}
	return fmt.Sprint(v)
}

// Strip is str(x or "").strip().
func Strip(v any) string { return strings.TrimFunc(Str(v), pyIsSpace) }

// Truthy is Python's bool() for JSON values.
func Truthy(v any) bool {
	switch t := v.(type) {
	case nil:
		return false
	case string:
		return t != ""
	case bool:
		return t
	case json.Number:
		f, err := t.Float64()
		return err != nil || f != 0
	case float64:
		return t != 0
	case []any:
		return len(t) > 0
	case map[string]any:
		return len(t) > 0
	}
	return true
}

// Or is Python's `a or b`.
func Or(vals ...any) any {
	for _, v := range vals {
		if Truthy(v) {
			return v
		}
	}
	if len(vals) == 0 {
		return nil
	}
	return vals[len(vals)-1]
}

// pyNumber renders a JSON number the way json.loads then str() would: ints as
// ints, floats in Python's repr.
func pyNumber(n json.Number) string {
	s := n.String()
	if !strings.ContainsAny(s, ".eE") {
		return strings.TrimPrefix(s, "+")
	}
	f, err := n.Float64()
	if err != nil {
		return s
	}
	return pyFloatRepr(f)
}

func pyFloatRepr(f float64) string {
	if f == float64(int64(f)) && f < 1e16 && f > -1e16 {
		return strconv.FormatFloat(f, 'f', 1, 64)
	}
	s := strconv.FormatFloat(f, 'g', -1, 64)
	if strings.Contains(s, "e") {
		// Python writes e+16 / e-05.
		mant, exp, _ := strings.Cut(s, "e")
		sign := "+"
		if strings.HasPrefix(exp, "-") {
			sign = "-"
		}
		exp = strings.TrimLeft(exp, "+-")
		if len(exp) < 2 {
			exp = "0" + exp
		}
		return mant + "e" + sign + exp
	}
	return s
}

// pyRepr is a best-effort Python repr for the rare container that reaches
// str(). Only used where a board sends a structure where a string belongs.
func pyRepr(v any) string {
	switch t := v.(type) {
	case nil:
		return "None"
	case string:
		return "'" + strings.ReplaceAll(strings.ReplaceAll(t, `\`, `\\`), "'", `\'`) + "'"
	case bool:
		if t {
			return "True"
		}
		return "False"
	case json.Number:
		return pyNumber(t)
	case []any:
		parts := make([]string, len(t))
		for i, e := range t {
			parts[i] = pyRepr(e)
		}
		return "[" + strings.Join(parts, ", ") + "]"
	case map[string]any:
		// Python dicts keep insertion order; JSON objects decoded into a Go
		// map lose it. Callers that need order decode with OrderedObject.
		parts := make([]string, 0, len(t))
		for _, k := range sortedKeys(t) {
			parts = append(parts, pyRepr(k)+": "+pyRepr(t[k]))
		}
		return "{" + strings.Join(parts, ", ") + "}"
	}
	return fmt.Sprint(v)
}

// JoinLocation is ats_service._join_location.
func JoinLocation(parts ...any) string {
	out := make([]string, 0, len(parts))
	for _, p := range parts {
		if !Truthy(p) {
			continue
		}
		s := strings.TrimFunc(Str(p), pyIsSpace)
		if s == "" {
			continue
		}
		out = append(out, s)
	}
	return strings.Join(out, ", ")
}

// Get walks nested JSON objects: Get(job, "location", "name").
func Get(v any, path ...string) any {
	node := v
	for _, key := range path {
		m, ok := node.(map[string]any)
		if !ok {
			return nil
		}
		node = m[key]
	}
	return node
}

// FirstName is ats_service._first_name.
func FirstName(items any, path ...string) string {
	list, ok := items.([]any)
	if !ok {
		return ""
	}
	for _, item := range list {
		node := Get(item, path...)
		if s, ok := node.(string); ok && strings.TrimFunc(s, pyIsSpace) != "" {
			return strings.TrimFunc(s, pyIsSpace)
		}
	}
	return ""
}

// FindJobPosting is ats_service._find_jobposting.
func FindJobPosting(raw any) map[string]any {
	if m, ok := raw.(map[string]any); ok {
		if g, ok := m["@graph"].([]any); ok {
			raw = g
		}
	}
	if list, ok := raw.([]any); ok {
		for _, node := range list {
			if found := FindJobPosting(node); found != nil {
				return found
			}
		}
		return nil
	}
	if m, ok := raw.(map[string]any); ok && m["@type"] == "JobPosting" {
		return m
	}
	return nil
}

// LDAddress is ats_service._ld_address.
func LDAddress(place any) string {
	p, ok := place.(map[string]any)
	if !ok {
		return ""
	}
	addr, ok := p["address"].(map[string]any)
	if !ok {
		return ""
	}
	return JoinLocation(addr["addressLocality"], addr["addressRegion"], addr["addressCountry"])
}

// ---- date_posted -----------------------------------------------------------

var utcSuffixRE = regexp.MustCompile(`\s+(UTC|GMT)$`)

// NormalisePosted is ats_service._normalise_posted.
func NormalisePosted(value any) string {
	text := Strip(value)
	if text == "" {
		return ""
	}
	probe := strings.ReplaceAll(text, "Z", "+00:00")
	if PyFromISOFormat(probe) {
		return text
	}
	trimmed := utcSuffixRE.ReplaceAllString(text, "+00:00")
	if trimmed != text {
		candidate := strings.Replace(trimmed, " ", "T", 1)
		if PyFromISOFormat(candidate) {
			return candidate
		}
	}
	for _, parse := range postedFormats {
		if d, ok := parse(text); ok {
			return d
		}
	}
	return text
}

var monthAbbr = map[string]int{"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
	"jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12}
var monthFull = map[string]int{"january": 1, "february": 2, "march": 3, "april": 4, "may": 5,
	"june": 6, "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12}

// strptime pieces: %d, %m and %Y as Python's _strptime regexes define them; a
// format space matches one or more whitespace characters.
const (
	pD = `(3[01]|[12]\d|0[1-9]|[1-9]| [1-9])`
	pM = `(1[0-2]|0[1-9]|[1-9])`
	pY = `(\d\d\d\d)`
	pB = `([A-Za-z]+)`
)

var (
	reBdY         = regexp.MustCompile(`(?i)^` + pB + `\s+` + pD + `,\s+` + pY + `$`)
	reMdY         = regexp.MustCompile(`^` + pM + `/` + pD + `/` + pY + `$`)
	redBY         = regexp.MustCompile(`(?i)^` + pD + `\s+` + pB + `\s+` + pY + `$`)
	postedFormats = []func(string) (string, bool){
		func(s string) (string, bool) { return monthName(reBdY, s, 1, 2, monthAbbr) }, // %b %d, %Y
		func(s string) (string, bool) { return monthName(reBdY, s, 1, 2, monthFull) }, // %B %d, %Y
		func(s string) (string, bool) { // %m/%d/%Y
			m := reMdY.FindStringSubmatch(s)
			if m == nil {
				return "", false
			}
			return isoDate(m[3], atoi(m[1]), atoi(strings.TrimSpace(m[2])))
		},
		func(s string) (string, bool) { return monthName(redBY, s, 2, 1, monthAbbr) }, // %d %b %Y
	}
)

func monthName(re *regexp.Regexp, s string, monIdx, dayIdx int, table map[string]int) (string, bool) {
	m := re.FindStringSubmatch(s)
	if m == nil {
		return "", false
	}
	mon, ok := table[strings.ToLower(m[monIdx])]
	if !ok {
		return "", false
	}
	return isoDate(m[3], mon, atoi(strings.TrimSpace(m[dayIdx])))
}

func isoDate(year string, month, day int) (string, bool) {
	y := atoi(year)
	if day < 1 || day > daysIn(y, month) {
		return "", false
	}
	return fmt.Sprintf("%04d-%02d-%02d", y, month, day), true
}

func atoi(s string) int { n, _ := strconv.Atoi(s); return n }

func daysIn(year, month int) int {
	if month < 1 || month > 12 {
		return 0
	}
	return time.Date(year, time.Month(month)+1, 0, 0, 0, 0, 0, time.UTC).Day()
}

// PyFromISOFormat reports whether Python 3.11+'s datetime.fromisoformat would
// accept the text: a date (calendar or ISO week, basic or extended), then
// optionally any single separator character and a time, then an optional UTC
// offset or Z.
func PyFromISOFormat(s string) bool {
	rs := []rune(s)
	dateLen, ok := isoDatePrefix(string(rs))
	if !ok {
		return false
	}
	if dateLen == len(rs) {
		return true
	}
	// Separator: any single character, then the time.
	rest := string(rs[dateLen+1:])
	if rest == "" {
		return false
	}
	return isoTime(rest)
}

var (
	reDateExt  = regexp.MustCompile(`^(\d{4})-(\d{2})-(\d{2})`)
	reDateBas  = regexp.MustCompile(`^(\d{4})(\d{2})(\d{2})`)
	reWeekExt  = regexp.MustCompile(`^(\d{4})-W(\d{2})(?:-(\d))?`)
	reWeekBas  = regexp.MustCompile(`^(\d{4})W(\d{2})(\d)?`)
	reTimePart = regexp.MustCompile(`^(\d{2})(?::?(\d{2})(?::?(\d{2})(?:[.,](\d+))?)?)?`)
)

// isoDatePrefix returns the rune length of the date component Python would
// read. Python decides the date's length from the string's shape: a 'T' or
// separator position after 10 (extended) or 8 (basic) characters.
func isoDatePrefix(s string) (int, bool) {
	if m := reWeekExt.FindStringSubmatch(s); m != nil {
		n := len(m[0])
		return n, validWeek(atoi(m[1]), atoi(m[2]), m[3])
	}
	if m := reWeekBas.FindStringSubmatch(s); m != nil {
		n := len(m[0])
		return n, validWeek(atoi(m[1]), atoi(m[2]), m[3])
	}
	if m := reDateExt.FindStringSubmatch(s); m != nil {
		return 10, validYMD(atoi(m[1]), atoi(m[2]), atoi(m[3]))
	}
	if m := reDateBas.FindStringSubmatch(s); m != nil {
		return 8, validYMD(atoi(m[1]), atoi(m[2]), atoi(m[3]))
	}
	return 0, false
}

func validYMD(y, m, d int) bool { return y >= 1 && d >= 1 && d <= daysIn(y, m) }

func validWeek(y, w int, day string) bool {
	if y < 1 || w < 1 || w > 53 {
		return false
	}
	if day != "" {
		d := atoi(day)
		if d < 1 || d > 7 {
			return false
		}
	}
	if w == 53 {
		// Only years whose Jan 1 is a Thursday, or a leap year starting Wednesday.
		jan1 := time.Date(y, 1, 1, 0, 0, 0, 0, time.UTC).Weekday()
		leap := daysIn(y, 2) == 29
		return jan1 == time.Thursday || (leap && jan1 == time.Wednesday)
	}
	return true
}

func isoTime(s string) bool {
	tzAt := strings.IndexAny(s, "+-Z")
	timePart, tz := s, ""
	if tzAt >= 0 {
		timePart, tz = s[:tzAt], s[tzAt:]
	}
	m := reTimePart.FindStringSubmatch(timePart)
	if m == nil || len(m[0]) != len(timePart) {
		return false
	}
	if atoi(m[1]) > 23 || (m[2] != "" && atoi(m[2]) > 59) || (m[3] != "" && atoi(m[3]) > 59) {
		return false
	}
	// Basic and extended forms may not be mixed; Python rejects "12:3045".
	if strings.Count(timePart, ":") == 1 && m[3] != "" {
		return false
	}
	if tz == "" {
		return true
	}
	if tz == "Z" {
		return true
	}
	off := tz[1:]
	om := reTimePart.FindStringSubmatch(off)
	if om == nil || len(om[0]) != len(off) {
		return false
	}
	return atoi(om[1]) <= 23 && (om[2] == "" || atoi(om[2]) <= 59) && (om[3] == "" || atoi(om[3]) <= 59)
}
