package fleet

// The archive identity of a posting (services/jba/merge_data._identity) and
// the read-only "have we already archived this?" check that runs before a
// board's bodies are converted or its detail pages fetched
// (ats_service._fresh_only / _needs_enrichment over
// archive_index.filter_new_listings).
//
// This check may only ever SKIP work Python would also have discarded: the
// Python side still runs the authoritative _drop_already_archived on every
// row Go returns. Any error here therefore fails open -- everything is kept.

import (
	"database/sql"
	"encoding/json"
	"net/url"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"

	_ "modernc.org/sqlite"
)

var (
	reGHHost     = regexp.MustCompile(`(?i)^(?:job-)?boards(?:\.eu)?\.greenhouse\.io$`)
	reGHPath     = regexp.MustCompile(`/(?:embed/job_app|[^/]+/jobs)/(\d+)`)
	reICIMSHost  = regexp.MustCompile(`(?i)\.icims\.com$`)
	reICIMSPath  = regexp.MustCompile(`/jobs/(\d+)(?:/|$)`)
	reUUIDPath   = regexp.MustCompile(`^/([^/]+)/([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})`)
	reWDReq      = regexp.MustCompile(`_([A-Za-z]{0,4}-?\d{3,}[\w-]*)$`)
	reWDNumeric  = regexp.MustCompile(`/(\d{4,})(?:$|\?)`)
	reBambooPath = regexp.MustCompile(`^/careers/(\d+)`)
	reTaleoPath  = regexp.MustCompile(`^/careersection/[^/]+/jobdetail\.ftl$`)
	reAvaPath    = regexp.MustCompile(`/JobDetail/[^/]*/(\d+)/?$`)
	reWDJobs     = regexp.MustCompile(`/jobs/(\d+)`)
)

// splitURL is urllib.parse.urlsplit for the parts the identity reads: the
// netloc and path exactly as written (Go's url.Parse would decode the path).
func splitURL(raw string) (netloc, path, query string) {
	s := strings.TrimLeft(raw, "\x00\x01\x02\x03\x04\x05\x06\x07\x08\t\n\v\f\r\x0e\x0f\x10\x11\x12\x13\x14\x15\x16\x17\x18\x19\x1a\x1b\x1c\x1d\x1e\x1f ")
	s = strings.NewReplacer("\t", "", "\r", "", "\n", "").Replace(s)
	if i := strings.Index(s, ":"); i > 0 && validScheme(s[:i]) {
		s = s[i+1:]
	}
	if strings.HasPrefix(s, "//") {
		s = s[2:]
		end := strings.IndexAny(s, "/?#")
		if end < 0 {
			end = len(s)
		}
		netloc, s = s[:end], s[end:]
	}
	if i := strings.Index(s, "#"); i >= 0 {
		s = s[:i]
	}
	if i := strings.Index(s, "?"); i >= 0 {
		s, query = s[:i], s[i+1:]
	}
	return netloc, s, query
}

func validScheme(s string) bool {
	if s == "" || !(s[0] >= 'a' && s[0] <= 'z' || s[0] >= 'A' && s[0] <= 'Z') {
		return false
	}
	for _, c := range s {
		if !(c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' || c == '+' || c == '-' || c == '.') {
			return false
		}
	}
	return true
}

// queryFirst is (parse_qs(query).get(name) or [""])[0].
func queryFirst(query, name string) string {
	for _, part := range strings.Split(query, "&") {
		if part == "" {
			continue
		}
		k, v, _ := strings.Cut(part, "=")
		if v == "" {
			continue // parse_qs drops blank values
		}
		if unquotePlus(k) == name {
			return unquotePlus(v)
		}
	}
	return ""
}

func unquotePlus(s string) string {
	s = strings.ReplaceAll(s, "+", " ")
	if out, err := url.PathUnescape(s); err == nil {
		return out
	}
	return s
}

func isDigits(s string) bool {
	if s == "" {
		return false
	}
	for _, c := range s {
		if c < '0' || c > '9' {
			return false
		}
	}
	return true
}

// atsJobID is merge_data._ats_job_id.
func atsJobID(jobURL string) string {
	u := strings.TrimFunc(jobURL, pyIsSpace)
	if u == "" {
		return ""
	}
	netloc, path, query := splitURL(u)
	host := strings.ToLower(netloc)

	if gh := queryFirst(query, "gh_jid"); isDigits(gh) {
		return "greenhouse:" + gh
	}
	if reGHHost.MatchString(host) {
		if m := reGHPath.FindStringSubmatch(path); m != nil {
			return "greenhouse:" + m[1]
		}
	}
	if reICIMSHost.MatchString(host) {
		if m := reICIMSPath.FindStringSubmatch(path); m != nil {
			return "icims:" + host + ":" + m[1]
		}
	}
	if strings.HasSuffix(host, "jobs.ashbyhq.com") {
		if m := reUUIDPath.FindStringSubmatch(path); m != nil {
			return "ashby:" + strings.ToLower(m[2])
		}
	}
	if strings.HasSuffix(host, "jobs.lever.co") {
		if m := reUUIDPath.FindStringSubmatch(path); m != nil {
			return "lever:" + strings.ToLower(m[2])
		}
	}
	if strings.HasSuffix(host, ".bamboohr.com") {
		if m := reBambooPath.FindStringSubmatch(path); m != nil {
			return "bamboohr:" + host + ":" + m[1]
		}
	}
	if strings.Contains(host, "myworkdayjobs.com") {
		trimmed := strings.TrimRight(path, "/")
		last := trimmed[strings.LastIndex(trimmed, "/")+1:]
		if m := reWDReq.FindStringSubmatch(last); m != nil {
			return "workday:" + host + ":" + strings.ToUpper(m[1])
		}
		if m := reWDNumeric.FindStringSubmatch(path); m != nil {
			return "workday:" + host + ":" + m[1]
		}
	}
	if strings.HasSuffix(host, ".taleo.net") && reTaleoPath.MatchString(path) {
		if job := queryFirst(query, "job"); isDigits(job) {
			return "taleo:" + host + ":" + job
		}
	}
	if strings.HasSuffix(host, ".avature.net") {
		if m := reAvaPath.FindStringSubmatch(path); m != nil {
			return "avature:" + host + ":" + m[1]
		}
	}
	return ""
}

// DedupKey is merge_data._dedup_key for a row built by a scraper (job_url,
// company and _source_site are always present on those).
func DedupKey(jobURL, company, sourceSite string) string {
	if id := atsJobID(jobURL); id != "" {
		return "ats:" + id
	}
	if sourceSite == "workday" {
		if m := reWDJobs.FindStringSubmatch(jobURL); m != nil {
			return "workday:" + company + ":" + m[1]
		}
	}
	return jobURL
}

func postedKey(v string) string {
	t := strings.TrimFunc(v, pyIsSpace)
	if t == "migrated" {
		return ""
	}
	return t
}

// Identity is merge_data._identity: (base_key, date_posted).
func Identity(jobURL, company, sourceSite, datePosted string) (string, string) {
	key := DedupKey(jobURL, company, sourceSite)
	if strings.HasPrefix(key, "ats:") {
		return key, ""
	}
	return key, postedKey(datePosted)
}

// collides is merge_data._collides.
func collides(posted string, seen map[string]struct{}) bool {
	if len(seen) == 0 {
		return false
	}
	if posted == "" {
		return true
	}
	_, ok := seen[posted]
	return ok
}

// Archive answers "already archived" questions from the two stores the
// Python dedup reads, both opened read-only.
type Archive struct {
	indexPath string
	jobsPath  string
	now       func() time.Time
	disabled  bool
}

const dedupWindowDays = 90

func NewArchive(dataDir string, enabled bool) *Archive {
	return &Archive{
		indexPath: filepath.Join(dataDir, "jba", "jobs", "archive_index.db"),
		jobsPath:  filepath.Join(dataDir, "jba", "jobs", "jobs.db"),
		now:       time.Now,
		disabled:  !enabled,
	}
}

func openRO(path string) (*sql.DB, error) {
	// The bot holds jobs.db in WAL mode; AGENTS.md requires mode=ro for every
	// outside reader.
	uri := "file:" + filepath.ToSlash(path) + "?mode=ro&_pragma=busy_timeout(5000)"
	db, err := sql.Open("sqlite", uri)
	if err != nil {
		return nil, err
	}
	db.SetMaxOpenConns(1)
	return db, nil
}

// windowCutoff is archive_index.window_cutoff: an isoformat() string.
func (a *Archive) windowCutoff() string {
	t := a.now().UTC().Add(-dedupWindowDays * 24 * time.Hour)
	if t.Nanosecond()/1000 == 0 {
		return t.Format("2006-01-02T15:04:05") + "+00:00"
	}
	return t.Format("2006-01-02T15:04:05.000000") + "+00:00"
}

// sightings returns base_key -> dates for the keys, from the index (inside the
// window) and the current-week jobs table. ok=false means a store failed in a
// way Python would also have failed open on as a whole.
func (a *Archive) sightings(bases []string) map[string]map[string]struct{} {
	found := map[string]map[string]struct{}{}
	add := func(base, posted string) {
		set := found[base]
		if set == nil {
			set = map[string]struct{}{}
			found[base] = set
		}
		set[posted] = struct{}{}
	}
	uniq := uniqueNonEmpty(bases)
	if len(uniq) == 0 {
		return found
	}
	if !fileExists(a.indexPath) {
		// recent_sightings: no index, no sightings.
	} else if db, err := openRO(a.indexPath); err == nil {
		since := a.windowCutoff()
		local := map[string]map[string]struct{}{}
		okAll := true
		for _, chunk := range chunks(uniq, 500) {
			q := "SELECT base_key, date_posted FROM archive_seen WHERE base_key IN (" +
				placeholders(len(chunk)) + ") AND first_seen != '' AND first_seen >= ?"
			args := append(toArgs(chunk), since)
			rows, err := db.Query(q, args...)
			if err != nil {
				okAll = false
				break
			}
			for rows.Next() {
				var base, posted string
				if rows.Scan(&base, &posted) == nil {
					if local[base] == nil {
						local[base] = map[string]struct{}{}
					}
					local[base][posted] = struct{}{}
				}
			}
			if rows.Err() != nil {
				okAll = false
			}
			rows.Close()
			if !okAll {
				break
			}
		}
		db.Close()
		// recent_sightings returns {} on any sqlite error.
		if okAll {
			for b, set := range local {
				for p := range set {
					add(b, p)
				}
			}
		}
	}
	if !fileExists(a.jobsPath) {
		// _current_week_sightings: no database, nothing this week.
	} else if db, err := openRO(a.jobsPath); err == nil {
		local := map[string]map[string]struct{}{}
		okAll := true
		for _, chunk := range chunks(uniq, 500) {
			rows, err := db.Query("SELECT dedup_key, data FROM jobs WHERE dedup_key IN ("+
				placeholders(len(chunk))+")", toArgs(chunk)...)
			if err != nil {
				okAll = false
				break
			}
			for rows.Next() {
				var base string
				var payload sql.NullString
				if rows.Scan(&base, &payload) != nil {
					continue
				}
				posted := ""
				var record map[string]any
				dec := json.NewDecoder(strings.NewReader(payload.String))
				dec.UseNumber()
				if dec.Decode(&record) == nil {
					posted = postedKey(Str(record["date_posted"]))
				}
				if local[base] == nil {
					local[base] = map[string]struct{}{}
				}
				local[base][posted] = struct{}{}
			}
			if rows.Err() != nil {
				okAll = false
			}
			rows.Close()
			if !okAll {
				break
			}
		}
		db.Close()
		if okAll {
			for b, set := range local {
				for p := range set {
					add(b, p)
				}
			}
		}
	}
	return found
}

// Stub is the identity-bearing part of a not-yet-built row.
type Stub struct {
	URL     string
	Company string
	Posted  string // already normalised, as the row would carry it
}

// FreshURLs is _fresh_only's core: of the stubs (all with a URL), the set of
// URLs filter_new_listings would keep. nil means "keep everything" (disabled
// or nothing to check).
func (a *Archive) FreshURLs(platform string, stubs []Stub) map[string]struct{} {
	keep := a.Fresh(platform, stubs)
	if keep == nil {
		return nil
	}
	urls := map[string]struct{}{}
	for i, k := range keep {
		if k {
			urls[stubs[i].URL] = struct{}{}
		}
	}
	return urls
}

// Fresh is archive_index.filter_new_listings: which stubs it keeps, by index.
// nil means keep everything.
func (a *Archive) Fresh(platform string, stubs []Stub) []bool {
	if a == nil || a.disabled || len(stubs) == 0 {
		return nil
	}
	type ident struct{ base, posted string }
	ids := make([]ident, len(stubs))
	bases := make([]string, 0, len(stubs))
	for i, s := range stubs {
		b, p := Identity(s.URL, s.Company, platform, s.Posted)
		ids[i] = ident{b, p}
		if b != "" {
			bases = append(bases, b)
		}
	}
	archived := a.sightings(bases)

	// _preferred_within_batch: the oldest copy of each identity, by
	// (date_posted or "9999", scraped_at or "9999"); stubs carry no scraped_at.
	stamp := func(i int) string {
		if stubs[i].Posted == "" {
			return "9999"
		}
		return stubs[i].Posted
	}
	best := map[ident]int{}
	for i, id := range ids {
		if id.base == "" {
			continue
		}
		cur, ok := best[id]
		if !ok || stamp(i) < stamp(cur) {
			best[id] = i
		}
	}

	kept := make([]bool, len(stubs))
	batch := map[string]map[string]struct{}{}
	for i, id := range ids {
		if id.base == "" {
			kept[i] = true
			continue
		}
		if collides(id.posted, archived[id.base]) || collides(id.posted, batch[id.base]) {
			continue
		}
		if best[id] != i {
			continue
		}
		if batch[id.base] == nil {
			batch[id.base] = map[string]struct{}{}
		}
		batch[id.base][id.posted] = struct{}{}
		kept[i] = true
	}
	return kept
}

// ---- small helpers ----------------------------------------------------------

func uniqueNonEmpty(in []string) []string {
	seen := map[string]struct{}{}
	out := make([]string, 0, len(in))
	for _, s := range in {
		if s == "" {
			continue
		}
		if _, ok := seen[s]; ok {
			continue
		}
		seen[s] = struct{}{}
		out = append(out, s)
	}
	return out
}

func chunks(in []string, n int) [][]string {
	var out [][]string
	for i := 0; i < len(in); i += n {
		j := i + n
		if j > len(in) {
			j = len(in)
		}
		out = append(out, in[i:j])
	}
	return out
}

func placeholders(n int) string {
	return strings.TrimSuffix(strings.Repeat("?,", n), ",")
}

func toArgs(in []string) []any {
	out := make([]any, len(in))
	for i, s := range in {
		out[i] = s
	}
	return out
}

func sortedKeys[V any](m map[string]V) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}
