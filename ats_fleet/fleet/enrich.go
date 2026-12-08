package fleet

// Per-posting enrichment (ats_service._enrich_rows / _enrich_map): one detail
// page per row that the archive does not already hold, at most EnrichWidth in
// flight for one company and at most the platform gate in flight overall.

import (
	"sync"
	"time"
)

// Meta is what a detail fetch found; a missing key is the same as "".
type Meta map[string]string

// fanoutBudget is _fanout_budget.
func fanoutBudget(count, workers int) time.Duration {
	if count < 1 {
		count = 1
	}
	if workers < 1 {
		workers = 1
	}
	waves := (count + workers - 1) / workers
	return RequestTimeout * time.Duration(waves+1)
}

// needsEnrichment is _needs_enrichment: rows minus those the archive holds.
func (r *Run) needsEnrichment(rows []Row) []Row {
	stubs := make([]Stub, len(rows))
	for i, row := range rows {
		stubs[i] = Stub{URL: Str(row["job_url"]), Company: Str(row["company"]), Posted: Str(row["date_posted"])}
	}
	keep := r.Archive.Fresh(r.Platform, stubs)
	if keep == nil {
		return rows
	}
	out := make([]Row, 0, len(rows))
	for i, k := range keep {
		if k {
			out = append(out, rows[i])
		}
	}
	return out
}

// EnrichRows fills date_posted, location, description, employment_type and
// company_name from each row's page, never blanking what the listing gave.
func (r *Run) EnrichRows(rows []Row, fetch func(r *Run, url string) Meta) {
	if len(rows) == 0 {
		return
	}
	if r.Expired(2 * time.Second) {
		return
	}
	rows = r.needsEnrichment(rows)
	if len(rows) == 0 {
		return
	}
	width := r.EnrichWidth
	budget := time.Duration(float64(fanoutBudget(len(rows), width)) * r.TimeoutMultiplier)
	if rem, ok := r.Remaining(); ok {
		if rem < 500*time.Millisecond {
			rem = 500 * time.Millisecond
		}
		if rem < budget {
			budget = rem
		}
	}
	deadline := time.Now().Add(budget)

	urls := make([]string, len(rows))
	for i, row := range rows {
		urls[i] = Str(row["job_url"])
	}
	byURL := r.enrichMap(urls, width, deadline, func(url string) Meta {
		if r.Expired(0) {
			return Meta{}
		}
		return fetch(r, url)
	})
	for _, row := range rows {
		meta := byURL[Str(row["job_url"])]
		if meta == nil {
			continue
		}
		if v := meta["date_posted"]; v != "" {
			row["date_posted"] = NormalisePosted(v)
		}
		if v := meta["location"]; v != "" {
			row["location"] = v
		}
		if v := meta["description"]; v != "" && !Truthy(row["description"]) {
			row["description"] = v
		}
		if v := meta["employment_type"]; v != "" && !Truthy(row["employment_type"]) {
			row["employment_type"] = v
		}
		if v := meta["company_name"]; v != "" {
			row["company_name"] = v
		}
	}
}

// enrichMap is _enrich_map: a sliding window of `width`, each task holding a
// platform gate slot taken before it starts; results after the deadline are
// dropped, keys not started by then are skipped.
func (r *Run) enrichMap(keys []string, width int, deadline time.Time, fn func(string) Meta) map[string]Meta {
	if width < 1 {
		width = 1
	}
	out := map[string]Meta{}
	var mu sync.Mutex
	window := make(chan struct{}, width)
	var wg sync.WaitGroup
	timedOut := false
	left := 0
	for i, key := range keys {
		remaining := time.Until(deadline)
		if remaining <= 0 {
			timedOut, left = true, len(keys)-i
			break
		}
		t := time.NewTimer(remaining)
		acquired := false
		select {
		case window <- struct{}{}:
			select {
			case r.enrichGate <- struct{}{}:
				acquired = true
			case <-t.C:
				<-window
			case <-r.Ctx.Done():
				<-window
			}
		case <-t.C:
		case <-r.Ctx.Done():
		}
		t.Stop()
		if !acquired {
			timedOut, left = true, len(keys)-i
			break
		}
		wg.Add(1)
		go func(key string) {
			defer wg.Done()
			defer func() { <-r.enrichGate; <-window }()
			meta := safeMeta(fn, key)
			if time.Now().After(deadline) {
				return
			}
			mu.Lock()
			out[key] = meta
			mu.Unlock()
		}(key)
	}
	// Wait for what is in flight, but no longer than the deadline.
	done := make(chan struct{})
	go func() { wg.Wait(); close(done) }()
	select {
	case <-done:
	case <-time.After(time.Until(deadline)):
		timedOut = true
	}
	if timedOut {
		mu.Lock()
		missing := 0
		for _, k := range keys {
			if _, ok := out[k]; !ok {
				missing++
			}
		}
		mu.Unlock()
		if left > missing {
			missing = left
		}
		r.Logf("[ats] timed out waiting on %d of %d fetches", missing, len(keys))
	}
	mu.Lock()
	defer mu.Unlock()
	res := make(map[string]Meta, len(out))
	for k, v := range out {
		res[k] = v
	}
	return res
}

func safeMeta(fn func(string) Meta, key string) (m Meta) {
	defer func() {
		if recover() != nil {
			m = nil
		}
	}()
	return fn(key)
}
