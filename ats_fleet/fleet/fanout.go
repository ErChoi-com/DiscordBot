package fleet

// The fan-out (ats_service.scrape_ats_platform's job, minus what stays in
// Python) and the wire protocol to the bot.
//
// Protocol, one JSON object per line:
//
//	stdin  : one Request
//	stdout : {"type":"rows","rows":[...]} as chunks fill, then one
//	         {"type":"summary", ...} as the last line
//	stderr : log lines, "[ats] ..." as Python printed them
//
// Python keeps the archive write, the authoritative dedup, level stamping and
// company naming; this process fetches, parses, prefilters and enriches.

import (
	"context"
	"encoding/json"
	"io"
	"sync"
	"time"
)

// Request is what Python sends on stdin.
type Request struct {
	Platform          string   `json:"platform"`
	Slugs             []string `json:"slugs"`
	BudgetS           float64  `json:"budget_s"`
	Workers           int      `json:"workers"`
	EnrichGate        int      `json:"enrich_gate"`
	EnrichWidth       int      `json:"enrich_width"`
	TimeoutMultiplier float64  `json:"timeout_multiplier"`
	MaxPerCompany     int      `json:"max_per_company"`
	ChunkRows         int      `json:"chunk_rows"`
	DataDir           string   `json:"data_dir"`
	RunID             string   `json:"run_id"`
	NoETags           bool     `json:"no_etags"`
	NoArchiveDedup    bool     `json:"no_archive_dedup"`
	// DryRun writes no state: no validators and no dead-slug file. It is for
	// parity and validation runs, which scrape without logging.
	DryRun bool `json:"dry_run"`
}

// Summary is the last stdout line.
type Summary struct {
	Type             string  `json:"type"`
	Platform         string  `json:"platform"`
	RunID            string  `json:"run_id"`
	Submitted        int     `json:"submitted"`
	Completed        int     `json:"completed"`
	Rows             int     `json:"rows"`
	Unchanged        int     `json:"unchanged"`
	Refusals         int     `json:"refusals"`
	PendingETags     int     `json:"pending_etags"`
	PrefilterDropped int     `json:"prefilter_dropped"`
	DeadMarked       int     `json:"dead_marked"`
	DeadCleared      int     `json:"dead_cleared"`
	TimedOutPending  int     `json:"timed_out_pending"`
	Seconds          float64 `json:"seconds"`
	Error            string  `json:"error,omitempty"`
}

type rowsMsg struct {
	Type string `json:"type"`
	Rows []Row  `json:"rows"`
}

// Emitter writes protocol lines; safe for one writer goroutine at a time.
type Emitter struct {
	mu  sync.Mutex
	enc *json.Encoder
}

func NewEmitter(w io.Writer) *Emitter {
	enc := json.NewEncoder(w)
	enc.SetEscapeHTML(false)
	return &Emitter{enc: enc}
}

func (e *Emitter) Rows(rows []Row) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.enc.Encode(rowsMsg{Type: "rows", Rows: rows})
}

func (e *Emitter) Summary(s Summary) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	s.Type = "summary"
	return e.enc.Encode(s)
}

type slugResult struct {
	slug string
	rows []Row
	ok   bool
}

// Scrape runs one platform's fan-out and streams its rows.
func Scrape(r *Run, req *Request, scraper Scraper, emit *Emitter) Summary {
	start := time.Now()
	sum := Summary{Platform: r.Platform, RunID: req.RunID, Submitted: len(req.Slugs)}

	maxJobs := req.MaxPerCompany
	if maxJobs <= 0 {
		maxJobs = 10000
	}
	workers := req.Workers
	if workers < 1 {
		workers = 1
	}
	if workers > len(req.Slugs) && len(req.Slugs) > 0 {
		workers = len(req.Slugs)
	}
	chunk := req.ChunkRows
	if chunk <= 0 {
		chunk = 2000
	}
	if req.BudgetS > 0 {
		r.deadline = start.Add(time.Duration(req.BudgetS * float64(time.Second)))
	}
	ctx, cancel := context.WithCancel(r.Ctx)
	defer cancel()
	r.Ctx = ctx

	queue := make(chan string)
	results := make(chan slugResult, workers)
	var wg sync.WaitGroup
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for slug := range queue {
				rows, ok := runOne(r, scraper, slug, maxJobs)
				select {
				case results <- slugResult{slug, rows, ok}:
				case <-r.Ctx.Done():
					return
				}
			}
		}()
	}
	// Feed slugs until the deadline: a slug not started by then is what
	// Python's cancel of queued futures drops.
	go func() {
		defer close(queue)
		for _, slug := range req.Slugs {
			if r.Expired(0) {
				return
			}
			select {
			case queue <- slug:
			case <-r.Ctx.Done():
				return
			}
		}
	}()
	go func() { wg.Wait(); close(results) }()

	var deadlineC <-chan time.Time
	if !r.deadline.IsZero() {
		t := time.NewTimer(time.Until(r.deadline))
		defer t.Stop()
		deadlineC = t.C
	}

	// A slug is reached once its rows are written to stdout, not when they are
	// buffered: only those boards may cache a validator (see ats_etags).
	reached := map[string]bool{}
	var buf []Row
	var bufSlugs []string
	flush := func() bool {
		if len(buf) > 0 {
			if err := emit.Rows(buf); err != nil {
				sum.Error = "stdout: " + err.Error()
				return false
			}
			sum.Rows += len(buf)
		}
		for _, slug := range bufSlugs {
			reached[slug] = true
		}
		buf, bufSlugs = nil, nil
		return true
	}
collect:
	for {
		select {
		case res, open := <-results:
			if !open {
				break collect
			}
			if !res.ok {
				continue
			}
			sum.Completed++
			buf = append(buf, res.rows...)
			bufSlugs = append(bufSlugs, res.slug)
			if len(buf) >= chunk && !flush() {
				// Nobody is reading: the parent died or gave up. Stop
				// fetching rather than scrape on for no one.
				cancel()
				break collect
			}
		case <-deadlineC:
			sum.TimedOutPending = sum.Submitted - sum.Completed
			r.Logf("[ats] timed out waiting on %d of %d fetches", sum.TimedOutPending, sum.Submitted)
			break collect
		}
	}
	if sum.Error == "" && !flush() {
		cancel()
	}

	// A failed run stages nothing: its rows may not have reached the archive.
	if sum.Error == "" {
		sum.PendingETags = r.ETags.Promote(req.RunID, reached)
	}
	sum.Unchanged = r.ETags.Unchanged()
	sum.Refusals = r.RefusalStreak()
	if req.DryRun {
		r.Logf("[ats] %s: dry run, dead slugs not saved", r.Platform)
	} else if err := r.Dead.Flush(); err != nil {
		r.Logf("[ats] %s: dead slugs not saved: %v", r.Platform, err)
	}
	sum.DeadMarked, sum.DeadCleared = r.Dead.Counts()
	r.statsMu.Lock()
	sum.PrefilterDropped = r.prefilterDropped
	r.statsMu.Unlock()
	sum.Seconds = time.Since(start).Seconds()
	return sum
}

// runOne calls one scraper; a panic is a failed future (not counted).
func runOne(r *Run, scraper Scraper, slug string, maxJobs int) (rows []Row, ok bool) {
	defer func() {
		if p := recover(); p != nil {
			r.Logf("[ats] %s: %s raised: %v", r.Platform, slug, p)
			rows, ok = nil, false
		}
	}()
	return scraper(r, slug, maxJobs), true
}
