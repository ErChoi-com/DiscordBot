package fleet

// Behaviour tests: the real scrapers and fan-out, run against a local HTTP
// server that stands in for every vendor host, with a temporary data dir.

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

// rewrite sends every request to the test server, keeping the original host
// in X-Orig-Host so the handler can tell vendors apart.
type rewrite struct{ target *url.URL }

func (rw rewrite) RoundTrip(req *http.Request) (*http.Response, error) {
	out := req.Clone(req.Context())
	out.Header.Set("X-Orig-Host", req.URL.Host)
	out.URL.Scheme = rw.target.Scheme
	out.URL.Host = rw.target.Host
	out.Host = rw.target.Host
	return http.DefaultTransport.RoundTrip(out)
}

func testRun(t *testing.T, platform string, handler http.HandlerFunc, req *Request) (*Run, string) {
	t.Helper()
	srv := httptest.NewServer(handler)
	t.Cleanup(srv.Close)
	target, _ := url.Parse(srv.URL)
	dataDir := t.TempDir()
	if err := os.MkdirAll(filepath.Join(dataDir, "dead_slugs"), 0o755); err != nil {
		t.Fatal(err)
	}
	if req == nil {
		req = &Request{}
	}
	req.Platform = platform
	req.DataDir = dataDir
	r := NewRun(context.Background(), platform, req, t.Logf)
	r.HTTP = &Client{hc: &http.Client{Transport: rewrite{target}}}
	return r, dataDir
}

func writeJSON(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(v)
}

func greenhouseBoard(n int) map[string]any {
	jobs := []any{}
	for i := 0; i < n; i++ {
		jobs = append(jobs, map[string]any{
			"title":           "  Engineer " + strconv.Itoa(i) + " ",
			"absolute_url":    "https://boards.greenhouse.io/acme/jobs/" + strconv.Itoa(1000+i),
			"location":        map[string]any{"name": "Toronto, ON"},
			"first_published": "2026-11-0" + strconv.Itoa(1+i%9) + "T10:00:00Z",
			"content":         "&lt;p&gt;Build &amp;amp; ship&lt;/p&gt;",
			"company_name":    "Acme",
		})
	}
	return map[string]any{"jobs": jobs}
}

func TestGreenhouseRowsAndValidators(t *testing.T) {
	var conditional atomic.Int32
	handler := func(w http.ResponseWriter, req *http.Request) {
		if req.Header.Get("If-None-Match") == `W/"v1"` {
			conditional.Add(1)
			w.WriteHeader(http.StatusNotModified)
			return
		}
		w.Header().Set("ETag", `W/"v1"`)
		writeJSON(w, greenhouseBoard(3))
	}
	r, dataDir := testRun(t, "greenhouse", handler, &Request{NoArchiveDedup: true, RunID: "run1"})
	rows := scrapeGreenhouse(r, "acme", 10)
	if len(rows) != 3 {
		t.Fatalf("got %d rows, want 3", len(rows))
	}
	row := rows[0]
	if row["title"] != "Engineer 0" || row["location"] != "Toronto, ON" ||
		// One unescape pass, as html.unescape: &amp;amp; stays &amp;.
		row["description"] != "Build &amp; ship" || row["company_name"] != "Acme" ||
		row["date_posted"] != "2026-11-01T10:00:00Z" {
		t.Fatalf("row shape: %#v", row)
	}
	if _, has := row["employment_type"]; has {
		t.Fatal("greenhouse rows carry no employment_type")
	}

	// Pending only: nothing is skipped until the run is committed.
	if n := r.ETags.Promote("run1", map[string]bool{"acme": true}); n != 1 {
		t.Fatalf("promoted %d, want 1", n)
	}
	again, _ := testRunSameDir(t, "greenhouse", handler, dataDir)
	if rows := scrapeGreenhouse(again, "acme", 10); len(rows) != 3 || conditional.Load() != 0 {
		t.Fatalf("uncommitted validator was used: rows=%d conditional=%d", len(rows), conditional.Load())
	}
	// LoadETags on the second run discarded the first run's pending rows, so
	// a commit of run1 now has nothing to persist.
	if n, err := CommitRun(dataDir, "greenhouse", "run1"); err != nil || n != 0 {
		t.Fatalf("commit after reset: n=%d err=%v", n, err)
	}
	again.ETags.Promote("run2", map[string]bool{"acme": true})
	if n, err := CommitRun(dataDir, "greenhouse", "run2"); err != nil || n != 1 {
		t.Fatalf("commit: n=%d err=%v", n, err)
	}
	third, _ := testRunSameDir(t, "greenhouse", handler, dataDir)
	if rows := scrapeGreenhouse(third, "acme", 10); len(rows) != 0 || conditional.Load() != 1 {
		t.Fatalf("committed validator not used: rows=%d conditional=%d", len(rows), conditional.Load())
	}
	if third.ETags.Unchanged() != 1 {
		t.Fatalf("unchanged=%d, want 1", third.ETags.Unchanged())
	}
}

func testRunSameDir(t *testing.T, platform string, handler http.HandlerFunc, dataDir string) (*Run, string) {
	t.Helper()
	srv := httptest.NewServer(handler)
	t.Cleanup(srv.Close)
	target, _ := url.Parse(srv.URL)
	req := &Request{Platform: platform, DataDir: dataDir, NoArchiveDedup: true}
	r := NewRun(context.Background(), platform, req, t.Logf)
	r.HTTP = &Client{hc: &http.Client{Transport: rewrite{target}}}
	return r, dataDir
}

func TestLeverDeadOnlyAfterEveryRegion(t *testing.T) {
	var hosts []string
	handler := func(w http.ResponseWriter, req *http.Request) {
		host := req.Header.Get("X-Orig-Host")
		hosts = append(hosts, host)
		if req.URL.Path == "/v0/postings/eu-co" && host == "api.eu.lever.co" {
			writeJSON(w, []any{map[string]any{
				"text": "Analyst", "hostedUrl": "https://jobs.lever.co/eu-co/x",
				"applyUrl": "https://jobs.lever.co/eu-co/x/apply", "createdAt": 1700000000123,
				"categories":       map[string]any{"location": "Berlin", "commitment": "Full-time"},
				"descriptionPlain": " Plain text ",
			}})
			return
		}
		http.NotFound(w, req)
	}
	r, dataDir := testRun(t, "lever", handler, &Request{NoArchiveDedup: true})
	rows := scrapeLever(r, "eu-co", 10)
	if len(rows) != 1 || rows[0]["employment_type"] != "Full-time" ||
		rows[0]["apply_link"] != "https://jobs.lever.co/eu-co/x/apply" ||
		rows[0]["date_posted"] != "2023-11-14T22:13:20.123000+00:00" || rows[0]["description"] != "Plain text" {
		t.Fatalf("eu rows: %#v", rows)
	}
	if r.Dead.IsDead("eu-co") {
		t.Fatal("a board found on the EU host was marked dead")
	}
	if rows := scrapeLever(r, "gone", 10); rows != nil {
		t.Fatalf("gone: %#v", rows)
	}
	if !r.Dead.IsDead("gone") {
		t.Fatal("404 on both regions should mark dead")
	}
	if err := r.Dead.Flush(); err != nil {
		t.Fatal(err)
	}
	raw, _ := os.ReadFile(filepath.Join(dataDir, "dead_slugs", "lever.json"))
	var saved map[string]string
	if err := json.Unmarshal(raw, &saved); err != nil || saved["gone"] == "" {
		t.Fatalf("dead file: %s (%v)", raw, err)
	}
}

func TestDeadSlugFlushMergesAndReadsAllShapes(t *testing.T) {
	dir := t.TempDir()
	deadDir := filepath.Join(dir, "dead_slugs")
	os.MkdirAll(deadDir, 0o755)
	today := time.Now().Format("2006-01-02")
	old := time.Now().AddDate(0, 0, -100).Format("2006-01-02")
	path := filepath.Join(deadDir, "ashby.json")

	// The {slug: {"date": ...}} shape, with one mark past the TTL.
	os.WriteFile(path, []byte(`{"keep": {"date": "`+today+`"}, "expired": {"date": "`+old+`"}, "revive": "`+today+`"}`), 0o644)
	d := NewDeadSlugs(dir, "ashby", t.Logf)
	if !d.IsDead("keep") || !d.IsDead("revive") {
		t.Fatal("recent marks should read as dead")
	}
	d.MarkDead("new")
	d.MarkAlive("revive")
	// Another writer adds a mark between load and save; it must survive.
	os.WriteFile(path, []byte(`["keep", "revive", "expired", "other"]`), 0o644)
	if err := d.Flush(); err != nil {
		t.Fatal(err)
	}
	raw, _ := os.ReadFile(path)
	var saved map[string]string
	if err := json.Unmarshal(raw, &saved); err != nil {
		t.Fatalf("%s: %v", raw, err)
	}
	for _, slug := range []string{"keep", "new", "other"} {
		if _, ok := saved[slug]; !ok {
			t.Errorf("%s missing from %s", slug, raw)
		}
	}
	if _, ok := saved["revive"]; ok {
		t.Error("a slug cleared this run was written back")
	}
	if !bytes.HasPrefix(raw, []byte("{\n  \"")) {
		t.Errorf("not Python's indent=2 layout: %q", raw)
	}

	// A live harvest lock (this process) stops the save.
	os.WriteFile(filepath.Join(deadDir, ".harvest.lock"), []byte(strconv.Itoa(os.Getpid())), 0o644)
	before, _ := os.ReadFile(path)
	d2 := NewDeadSlugs(dir, "ashby", t.Logf)
	d2.MarkDead("blocked")
	d2.Flush()
	after, _ := os.ReadFile(path)
	if !bytes.Equal(before, after) {
		t.Fatal("flush wrote while the harvest lock was held")
	}
}

func TestScrapeChunksAndDeadline(t *testing.T) {
	handler := func(w http.ResponseWriter, req *http.Request) {
		if strings.Contains(req.URL.Path, "/slow/") {
			select {
			case <-time.After(5 * time.Second):
			case <-req.Context().Done():
			}
			return
		}
		writeJSON(w, greenhouseBoard(3))
	}
	slugs := []string{"a", "b", "c", "slow"}
	req := &Request{Slugs: slugs, Workers: 4, ChunkRows: 4, BudgetS: 1.5, NoArchiveDedup: true,
		DryRun: true, RunID: "r"}
	r, dataDir := testRun(t, "greenhouse", handler, req)
	var out bytes.Buffer
	started := time.Now()
	sum := Scrape(r, req, scrapeGreenhouse, NewEmitter(&out))
	if took := time.Since(started); took > 4*time.Second {
		t.Fatalf("Scrape ignored its budget: %v", took)
	}
	var chunks, rows int
	for _, line := range strings.Split(strings.TrimSpace(out.String()), "\n") {
		var msg rowsMsg
		if err := json.Unmarshal([]byte(line), &msg); err != nil || msg.Type != "rows" {
			t.Fatalf("bad line %q", line)
		}
		chunks++
		rows += len(msg.Rows)
		if len(msg.Rows) > 6 {
			t.Fatalf("chunk of %d rows; chunks flush once they reach 4", len(msg.Rows))
		}
	}
	if rows != 9 || sum.Rows != 9 || sum.Completed != 3 || sum.Submitted != 4 || sum.TimedOutPending != 1 {
		t.Fatalf("rows=%d chunks=%d summary=%+v", rows, chunks, sum)
	}
	if sum.PendingETags != 0 {
		t.Fatalf("dry run staged %d validators", sum.PendingETags)
	}
	if _, err := os.Stat(filepath.Join(dataDir, "ats_fleet", "etags.db")); err == nil {
		t.Fatal("dry run created the validator store")
	}
}

type brokenPipe struct{}

func (brokenPipe) Write([]byte) (int, error) { return 0, errors.New("pipe closed") }

func TestBrokenStdoutStagesNoValidatorsAndStops(t *testing.T) {
	var fetches atomic.Int32
	handler := func(w http.ResponseWriter, req *http.Request) {
		fetches.Add(1)
		w.Header().Set("ETag", `W/"v"`)
		writeJSON(w, greenhouseBoard(3))
	}
	slugs := make([]string, 40)
	for i := range slugs {
		slugs[i] = "co" + strconv.Itoa(i)
	}
	req := &Request{Slugs: slugs, Workers: 2, ChunkRows: 3, NoArchiveDedup: true, RunID: "r"}
	r, dataDir := testRun(t, "greenhouse", handler, req)
	sum := Scrape(r, req, scrapeGreenhouse, NewEmitter(brokenPipe{}))
	if sum.Error == "" || sum.PendingETags != 0 || sum.Rows != 0 {
		t.Fatalf("summary=%+v", sum)
	}
	if n := fetches.Load(); n >= int32(len(slugs)) {
		t.Fatalf("kept fetching all %d boards for a parent that stopped reading", n)
	}
	if n, err := CommitRun(dataDir, "greenhouse", "r"); err != nil || n != 0 {
		t.Fatalf("a failed run left %d validators to commit (err %v)", n, err)
	}
}

func TestUnreadableDeadFileIsNeverSavedOver(t *testing.T) {
	dir := t.TempDir()
	deadDir := filepath.Join(dir, "dead_slugs")
	os.MkdirAll(deadDir, 0o755)
	path := filepath.Join(deadDir, "lever.json")
	half := []byte(`{"a": "2026-11-01", "b": "2026-11`)
	os.WriteFile(path, half, 0o644)
	d := NewDeadSlugs(dir, "lever", t.Logf)
	d.MarkDead("new")
	if err := d.Flush(); err == nil {
		t.Fatal("Flush saved over a file it could not parse")
	}
	if got, _ := os.ReadFile(path); !bytes.Equal(got, half) {
		t.Fatalf("file changed: %s", got)
	}
}

func TestPanickingBoardIsAFailedFuture(t *testing.T) {
	handler := func(w http.ResponseWriter, req *http.Request) {
		// jobs[].location is a string: Python's .get on it raises.
		writeJSON(w, map[string]any{"jobs": []any{map[string]any{
			"title": "X", "absolute_url": "https://boards.greenhouse.io/a/jobs/1", "location": "Toronto"}}})
	}
	req := &Request{Slugs: []string{"a"}, Workers: 1, NoArchiveDedup: true, DryRun: true}
	r, _ := testRun(t, "greenhouse", handler, req)
	sum := Scrape(r, req, scrapeGreenhouse, NewEmitter(&bytes.Buffer{}))
	if sum.Completed != 0 || sum.Rows != 0 {
		t.Fatalf("summary=%+v", sum)
	}
}
