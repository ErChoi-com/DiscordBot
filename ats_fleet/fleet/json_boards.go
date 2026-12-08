package fleet

// Greenhouse, Lever and Ashby: one JSON request per company carries every
// field, so none of them enriches. Ported from ats_service._scrape_greenhouse,
// _scrape_lever and _scrape_ashby.

import (
	"strings"
	"time"
)

// mustDict is Python's `x.get(...)` on a value that may not be a dict: the
// AttributeError fails the whole company's future, so this panics and runOne
// records the slug as not completed.
func mustDict(v any) map[string]any {
	if v == nil {
		return map[string]any{}
	}
	m, ok := v.(map[string]any)
	if !ok {
		panic("value has no .get")
	}
	return m
}

// orEmptyDict is `(x or {})` followed by .get: falsy becomes {}, a truthy
// non-dict fails the future.
func orEmptyDict(v any) map[string]any {
	if !Truthy(v) {
		return map[string]any{}
	}
	return mustDict(v)
}

func dictsOnly(v any) []map[string]any {
	list, _ := v.([]any)
	out := make([]map[string]any, 0, len(list))
	for _, item := range list {
		if m, ok := item.(map[string]any); ok {
			out = append(out, m)
		}
	}
	return out
}

func scrapeGreenhouse(r *Run, slug string, maxJobs int) []Row {
	const platform = "greenhouse"
	if r.Dead.IsDead(slug) {
		return nil
	}
	url := "https://boards-api.greenhouse.io/v1/boards/" + slug + "/jobs?content=true"
	validators := r.conditional(url, true)
	headers := MakeHeaders(validators)
	var resp *Response
	for attempt := 0; attempt < 3; attempt++ {
		var err error
		resp, err = r.get(url, headers)
		if err != nil {
			return nil
		}
		if resp.Status == 200 {
			r.Dead.MarkAlive(slug)
			r.ETags.Record(slug, url, resp.Header.Get("ETag"), resp.Header.Get("Last-Modified"))
			break
		}
		if resp.Status == 304 && r.handleNotModified(slug, len(validators) > 0) {
			return nil
		}
		if resp.Status == 404 || resp.Status == 410 {
			r.Dead.MarkDead(slug)
			return nil
		}
		if isRetryable(resp.Status) && attempt < 2 {
			r.sleep(RetryBackoff(attempt))
			headers["User-Agent"] = randomUA()
			continue
		}
		return nil
	}
	if resp == nil || resp.Status != 200 {
		return nil
	}
	data, err := resp.JSON()
	if err != nil {
		r.ETags.Forget(url)
		return nil
	}
	_ = platform
	jobs := dictsOnly(mustDict(data)["jobs"])
	keep := r.FreshOnly(slug, len(jobs),
		func(i int) string { return Str(jobs[i]["absolute_url"]) },
		func(i int) any { return Or(jobs[i]["first_published"], jobs[i]["updated_at"]) })

	rows := []Row{}
	for _, i := range keep {
		job := jobs[i]
		title := Strip(job["title"])
		if title == "" {
			continue
		}
		loc := Strip(orEmptyDict(job["location"])["name"])
		jobURL := Strip(job["absolute_url"])
		if jobURL == "" {
			continue
		}
		rows = append(rows, Row{
			"title":         title,
			"company":       slug,
			"location":      loc,
			"job_url":       jobURL,
			"date_posted":   NormalisePosted(Or(job["first_published"], job["updated_at"])),
			"description":   HTMLToText(Str(job["content"])),
			"_source_site":  "greenhouse",
			"_source_sites": []string{"greenhouse"},
			"company_name":  Str(job["company_name"]),
		})
		if len(rows) >= maxJobs {
			break
		}
	}
	return rows
}

var leverHosts = []string{"api.lever.co", "api.eu.lever.co"}

// leverPosted is _lever_posted: createdAt (epoch ms) as an isoformat() string.
func leverPosted(p map[string]any) string {
	v, ok := p["createdAt"]
	if !ok {
		return ""
	}
	var ms float64
	switch t := v.(type) {
	case bool:
		// bool is an int in Python; True is 1 ms.
		if !t {
			return ""
		}
		ms = 1
	default:
		n, ok := v.(interface{ Float64() (float64, error) })
		if !ok {
			return ""
		}
		f, err := n.Float64()
		if err != nil {
			return ""
		}
		ms = f
	}
	if ms <= 0 {
		return ""
	}
	return pyISOFromTimestamp(ms / 1000)
}

// pyISOFromTimestamp is datetime.fromtimestamp(ts, tz=utc).isoformat().
func pyISOFromTimestamp(ts float64) string {
	sec := int64(ts)
	frac := ts - float64(sec)
	if frac < 0 {
		sec--
		frac++
	}
	// Python rounds to the microsecond, half to even.
	us := int64(roundHalfEven(frac * 1e6))
	if us >= 1_000_000 {
		sec++
		us -= 1_000_000
	}
	t := time.Unix(sec, us*1000).UTC()
	if us == 0 {
		return t.Format("2006-01-02T15:04:05") + "+00:00"
	}
	return t.Format("2006-01-02T15:04:05.000000") + "+00:00"
}

func roundHalfEven(x float64) float64 {
	f := float64(int64(x))
	diff := x - f
	switch {
	case diff > 0.5:
		return f + 1
	case diff < 0.5:
		return f
	}
	if int64(f)%2 == 0 {
		return f
	}
	return f + 1
}

func scrapeLever(r *Run, slug string, maxJobs int) []Row {
	if r.Dead.IsDead(slug) {
		return nil
	}
	headers := MakeHeaders()
	var resp *Response
	url := ""
	got := false
	for _, host := range leverHosts {
		url = "https://" + host + "/v0/postings/" + slug
		validators := r.conditional(url, true)
		req := MakeHeaders()
		for k, v := range headers {
			req[k] = v
		}
		for k, v := range validators {
			req[k] = v
		}
		for attempt := 0; attempt < 3; attempt++ {
			var err error
			resp, err = r.get(url, req)
			if err != nil {
				return nil
			}
			if resp.Status == 200 {
				r.Dead.MarkAlive(slug)
				r.ETags.Record(slug, url, resp.Header.Get("ETag"), resp.Header.Get("Last-Modified"))
				break
			}
			if resp.Status == 304 && r.handleNotModified(slug, len(validators) > 0) {
				return nil
			}
			if resp.Status == 404 || resp.Status == 410 {
				break // wrong region; try the next host
			}
			if isRetryable(resp.Status) && attempt < 2 {
				r.sleep(RetryBackoff(attempt))
				req["User-Agent"] = randomUA()
				continue
			}
			return nil
		}
		if resp != nil && resp.Status == 200 {
			got = true
			break
		}
	}
	if !got {
		// Dead only once every region has 404d.
		r.Dead.MarkDead(slug)
		return nil
	}
	data, err := resp.JSON()
	if err != nil {
		r.ETags.Forget(url)
		return nil
	}
	list, ok := data.([]any)
	if !ok {
		r.ETags.Forget(url)
		return nil
	}
	postings := dictsOnly(list)
	keep := r.FreshOnly(slug, len(postings),
		func(i int) string { return Str(postings[i]["hostedUrl"]) },
		func(i int) any { return leverPosted(postings[i]) })

	rows := []Row{}
	for _, i := range keep {
		p := postings[i]
		title := Strip(p["text"])
		if title == "" {
			continue
		}
		categories := orEmptyDict(p["categories"])
		loc := Strip(categories["location"])
		jobURL := Strip(p["hostedUrl"])
		applyURL := Strip(p["applyUrl"])
		if jobURL == "" {
			continue
		}
		desc := Strip(p["descriptionPlain"])
		if desc == "" {
			desc = HTMLToText(Str(p["description"]))
		}
		row := Row{
			"title":           title,
			"company":         slug,
			"location":        loc,
			"job_url":         jobURL,
			"date_posted":     leverPosted(p),
			"description":     desc,
			"employment_type": Str(orEmptyDict(p["categories"])["commitment"]),
			"_source_site":    "lever",
			"_source_sites":   []string{"lever"},
		}
		if applyURL != "" {
			row["apply_link"] = applyURL
		}
		rows = append(rows, row)
		if len(rows) >= maxJobs {
			break
		}
	}
	return rows
}

func scrapeAshby(r *Run, slug string, maxJobs int) []Row {
	if r.Dead.IsDead(slug) {
		return nil
	}
	data := r.FetchBoardJSON(slug,
		"https://api.ashbyhq.com/posting-api/job-board/"+slug+"?includeCompensation=true",
		BoardJSONOpts{Revalidate: true, Expect: "dict"})
	board, ok := data.(map[string]any)
	if !ok {
		return nil
	}
	shape := func(job map[string]any) (Shaped, bool) {
		loc := Strip(job["location"])
		if Truthy(job["isRemote"]) && !strings.Contains(strings.ToLower(loc), "remote") {
			loc = JoinLocation(loc, "Remote")
		}
		var desc any = job["descriptionPlain"]
		if !Truthy(desc) {
			html := job["descriptionHtml"]
			desc = func() string { return HTMLToText(Str(html)) }
		}
		return Shaped{
			Title: job["title"], Loc: loc, URL: Or(job["jobUrl"], job["applyUrl"]),
			Posted: job["publishedAt"], Description: desc, HasDescription: true,
			EmploymentType: job["employmentType"], HasEmployment: true,
		}, true
	}
	var jobs []any
	list, _ := Or(board["jobs"], []any{}).([]any)
	for _, j := range list {
		m, isDict := j.(map[string]any)
		if !isDict {
			jobs = append(jobs, j)
			continue
		}
		listed, present := m["isListed"]
		if !present || Truthy(listed) {
			jobs = append(jobs, j)
		}
	}
	return r.BoardRows(slug, jobs, maxJobs, shape, "", "")
}
