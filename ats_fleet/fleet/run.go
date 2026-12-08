package fleet

// One platform's fan-out: the per-run state the Python module kept in globals
// (refusal breaker, deadline, dead slugs, validators) and the shared fetch
// helpers every scraper goes through.

import (
	"context"
	"fmt"
	"os"
	"sync"
	"time"
)

// Row is one posting, with exactly the keys the Python scraper would set.
type Row = map[string]any

// Scraper reads one company's board.
type Scraper func(r *Run, slug string, maxJobs int) []Row

const refusalTrip = 25

// Run is the state of one platform fan-out.
type Run struct {
	Platform string
	Ctx      context.Context
	HTTP     *Client
	Dead     *DeadSlugs
	ETags    *ETags
	Archive  *Archive

	// From the request: capacity numbers Python owns (services.capacity).
	EnrichWidth       int
	TimeoutMultiplier float64
	enrichGate        chan struct{}

	deadline time.Time

	mu       sync.Mutex
	streak   int
	answered bool
	open     bool

	prefilterDropped int
	statsMu          sync.Mutex

	Logf func(format string, args ...any)
}

// NewRun builds the state for one platform.
func NewRun(ctx context.Context, platform string, req *Request, logf func(string, ...any)) *Run {
	gate := req.EnrichGate
	if gate < 1 {
		gate = 1
	}
	width := req.EnrichWidth
	if width < 1 {
		width = 1
	}
	mult := req.TimeoutMultiplier
	if mult <= 0 {
		mult = 1
	}
	return &Run{
		Platform:          platform,
		Ctx:               ctx,
		HTTP:              NewClient(),
		Dead:              NewDeadSlugs(req.DataDir, platform, logf),
		ETags:             LoadETags(req.DataDir, platform, !req.NoETags && !req.DryRun),
		Archive:           NewArchive(req.DataDir, !req.NoArchiveDedup),
		EnrichWidth:       width,
		TimeoutMultiplier: mult,
		enrichGate:        make(chan struct{}, gate),
		Logf:              logf,
	}
}

// ---- deadline and breaker -----------------------------------------------------

// Expired is platform_is_expired(platform, threshold).
func (r *Run) Expired(threshold time.Duration) bool {
	if r.deadline.IsZero() {
		return false
	}
	return time.Until(r.deadline) <= threshold
}

// Remaining is platform_remaining_budget; ok=false when uncapped.
func (r *Run) Remaining() (time.Duration, bool) {
	if r.deadline.IsZero() {
		return 0, false
	}
	return time.Until(r.deadline), true
}

func (r *Run) Refusing() bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.open
}

func (r *Run) noteAnswered() {
	r.mu.Lock()
	r.answered = true
	r.streak = 0
	r.mu.Unlock()
}

// noteRefused returns true when this refusal opened the breaker.
func (r *Run) noteRefused() bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.answered || r.open {
		return false
	}
	r.streak++
	if r.streak < refusalTrip {
		return false
	}
	r.open = true
	return true
}

// RefusalStreak is refusal_report()[platform], or 0 when the breaker is shut.
func (r *Run) RefusalStreak() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	if !r.open {
		return 0
	}
	return r.streak
}

func (r *Run) sleep(d time.Duration) {
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-t.C:
	case <-r.Ctx.Done():
	}
}

// handleNotModified is _handle_not_modified.
func (r *Run) handleNotModified(slug string, sentValidator bool) bool {
	if !sentValidator {
		return false
	}
	r.noteAnswered()
	r.Dead.MarkAlive(slug)
	r.ETags.NoteUnchanged()
	return true
}

func (r *Run) conditional(url string, revalidate bool) map[string]string {
	if !revalidate || !Revalidated[r.Platform] {
		return nil
	}
	return r.ETags.Conditional(url)
}

func (r *Run) get(url string, headers map[string]string) (*Response, error) {
	return r.HTTP.Do(r.Ctx, "GET", url, headers, nil)
}

// Get is the plain fetch a detail page or a name page uses (_http_get).
func (r *Run) Get(url string, headers map[string]string) (*Response, error) {
	return r.get(url, headers)
}

func isRetryable(status int) bool { return status == 429 || status == 503 || status == 502 }

// FetchBoardJSON is _fetch_board_json. expect is "dict", "list" or "".
type BoardJSONOpts struct {
	Revalidate   bool
	Expect       string
	Body         any
	NoMarkDead   bool
	ExtraHeaders map[string]string
}

func (r *Run) FetchBoardJSON(slug, url string, o BoardJSONOpts) any {
	revalidate := o.Revalidate && o.Body == nil
	if r.Refusing() || r.Expired(0) {
		return nil
	}
	validators := r.conditional(url, revalidate)
	headers := MakeHeaders(validators, o.ExtraHeaders)
	for attempt := 0; attempt < 3; attempt++ {
		var resp *Response
		var err error
		if o.Body == nil {
			resp, err = r.get(url, headers)
		} else {
			resp, err = r.HTTP.Do(r.Ctx, "POST", url, headers, o.Body)
		}
		if err != nil {
			return nil
		}
		switch {
		case resp.Status == 200:
			r.noteAnswered()
			r.Dead.MarkAlive(slug)
			if revalidate {
				r.ETags.Record(slug, url, resp.Header.Get("ETag"), resp.Header.Get("Last-Modified"))
			}
			data, err := resp.JSON()
			if err != nil {
				r.ETags.Forget(url)
				return nil
			}
			if !shapeIs(data, o.Expect) {
				r.ETags.Forget(url)
				return nil
			}
			return data
		case resp.Status == 304 && r.handleNotModified(slug, len(validators) > 0):
			return nil
		case resp.Status == 404 || resp.Status == 410:
			r.noteAnswered()
			if !o.NoMarkDead {
				r.Dead.MarkDead(slug)
			}
			return nil
		case (resp.Status == 403 || resp.Status == 429) && r.noteRefused():
			r.Logf("[ats] %s: %d consecutive refusals (HTTP %d) and no successful request — "+
				"stopping this platform for the rest of the cycle", r.Platform, refusalTrip, resp.Status)
			return nil
		}
		if isRetryable(resp.Status) && attempt < 2 && !r.Refusing() && !r.Expired(0) {
			r.sleep(RetryBackoff(attempt))
			headers["User-Agent"] = randomUA()
			continue
		}
		return nil
	}
	return nil
}

func shapeIs(v any, expect string) bool {
	switch expect {
	case "dict":
		_, ok := v.(map[string]any)
		return ok
	case "list":
		_, ok := v.([]any)
		return ok
	}
	return true
}

// FetchBoardHTML is _fetch_board_html.
func (r *Run) FetchBoardHTML(slug, url string, revalidate bool) string {
	if r.Refusing() || r.Expired(0) {
		return ""
	}
	validators := r.conditional(url, revalidate)
	headers := MakeHeaders(map[string]string{"Accept": "text/html,application/xhtml+xml"}, validators)
	for attempt := 0; attempt < 3; attempt++ {
		resp, err := r.get(url, headers)
		if err != nil {
			return ""
		}
		switch {
		case resp.Status == 200:
			if redirectedOffBoard(resp, slug) {
				r.Dead.MarkDead(slug)
				return ""
			}
			r.Dead.MarkAlive(slug)
			if revalidate {
				r.ETags.Record(slug, url, resp.Header.Get("ETag"), resp.Header.Get("Last-Modified"))
			}
			return resp.Text()
		case resp.Status == 304 && r.handleNotModified(slug, len(validators) > 0):
			return ""
		case resp.Status == 404 || resp.Status == 410:
			r.Dead.MarkDead(slug)
			return ""
		}
		if isRetryable(resp.Status) && attempt < 2 && !r.Expired(0) {
			r.sleep(RetryBackoff(attempt))
			headers["User-Agent"] = randomUA()
			continue
		}
		return ""
	}
	return ""
}

func redirectedOffBoard(resp *Response, slug string) bool {
	if slug == "" || !resp.Redirected || resp.FinalURL == "" {
		return false
	}
	return !containsFold(resp.FinalURL, slug)
}

// ---- shared row building ------------------------------------------------------

// Shaped is what a platform's shape() returns: title, location, url, posted,
// and optionally a description (or a func producing it lazily) and an
// employment type.
type Shaped struct {
	Title, Loc, URL any
	Posted          any
	Description     any // string, nil, or func() string
	HasDescription  bool
	EmploymentType  any
	HasEmployment   bool
}

// BoardRows is _board_rows with the fleet's empty keywords and location.
func (r *Run) BoardRows(slug string, jobs any, maxJobs int, shape func(map[string]any) (Shaped, bool),
	company string, companyName any) []Row {
	list, _ := jobs.([]any)
	type item struct {
		title, loc, url string
		posted          any
		desc            any
		emp             any
	}
	var shaped []item
	for _, j := range list {
		job, ok := j.(map[string]any)
		if !ok {
			continue
		}
		s, ok := safeShape(shape, job)
		if !ok {
			continue
		}
		title := Strip(s.Title)
		url := Strip(s.URL)
		if title == "" || url == "" {
			continue
		}
		var desc any = ""
		if s.HasDescription {
			desc = s.Description
		}
		var emp any = ""
		if s.HasEmployment {
			emp = s.EmploymentType
		}
		shaped = append(shaped, item{title, Strip(s.Loc), url, s.Posted, desc, emp})
	}

	stubs := make([]Stub, 0, len(shaped))
	for _, it := range shaped {
		stubs = append(stubs, Stub{URL: it.url, Company: slug, Posted: NormalisePosted(it.posted)})
	}
	fresh := r.freshURLs(stubs)

	rows := []Row{}
	for _, it := range shaped {
		if fresh != nil {
			if _, ok := fresh[it.url]; !ok {
				continue
			}
		}
		desc := ""
		switch d := it.desc.(type) {
		case func() string:
			desc = safeString(d)
		default:
			desc = Str(d)
		}
		c := company
		if c == "" {
			c = slug
		}
		rows = append(rows, Row{
			"title":           it.title,
			"company":         c,
			"location":        it.loc,
			"job_url":         it.url,
			"date_posted":     NormalisePosted(it.posted),
			"description":     desc,
			"employment_type": Str(it.emp),
			"_source_site":    r.Platform,
			"_source_sites":   []string{r.Platform},
			"company_name":    Str(companyName),
		})
		if len(rows) >= maxJobs {
			break
		}
	}
	return rows
}

// freshURLs runs the archive prefilter, counting what it skips.
func (r *Run) freshURLs(stubs []Stub) map[string]struct{} {
	if len(stubs) == 0 {
		return nil
	}
	fresh := r.Archive.FreshURLs(r.Platform, stubs)
	if fresh != nil {
		dropped := 0
		for _, s := range stubs {
			if _, ok := fresh[s.URL]; !ok {
				dropped++
			}
		}
		r.statsMu.Lock()
		r.prefilterDropped += dropped
		r.statsMu.Unlock()
	}
	return fresh
}

// FreshOnly is _fresh_only over arbitrary items: url() and posted() read an
// item's URL and raw posting date; items without a URL are kept.
func (r *Run) FreshOnly(slug string, n int, url func(i int) string, posted func(i int) any) []int {
	keep := make([]int, 0, n)
	stubs := []Stub{}
	urls := make([]string, n)
	for i := 0; i < n; i++ {
		urls[i] = safeURL(url, i)
		if urls[i] == "" {
			continue
		}
		p := ""
		if posted != nil {
			p = NormalisePosted(safeAny(posted, i))
		}
		stubs = append(stubs, Stub{URL: urls[i], Company: slug, Posted: p})
	}
	var fresh map[string]struct{}
	if len(stubs) > 0 {
		fresh = r.freshURLs(stubs)
	}
	for i := 0; i < n; i++ {
		if urls[i] == "" || fresh == nil {
			keep = append(keep, i)
			continue
		}
		if _, ok := fresh[urls[i]]; ok {
			keep = append(keep, i)
		}
	}
	return keep
}

func safeShape(shape func(map[string]any) (Shaped, bool), job map[string]any) (s Shaped, ok bool) {
	defer func() {
		if recover() != nil {
			ok = false
		}
	}()
	return shape(job)
}

func safeString(f func() string) (s string) {
	defer func() {
		if recover() != nil {
			s = ""
		}
	}()
	return f()
}

func safeURL(f func(int) string, i int) (s string) {
	defer func() {
		if recover() != nil {
			s = ""
		}
	}()
	return trimSpace(f(i))
}

func safeAny(f func(int) any, i int) (v any) {
	defer func() {
		if recover() != nil {
			v = ""
		}
	}()
	return f(i)
}

func stderrf(format string, args ...any) { fmt.Fprintf(os.Stderr, format+"\n", args...) }
