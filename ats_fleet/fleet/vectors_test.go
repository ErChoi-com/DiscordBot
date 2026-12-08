package fleet

// Replays testdata/vectors.json, the outputs of the Python helpers these
// functions port, as dumped by `python scripts/ats_fleet_parity.py vectors`.

import (
	"bytes"
	"encoding/json"
	"os"
	"testing"
)

type vectorFile struct {
	HTMLToText      [][2]json.RawMessage `json:"html_to_text"`
	NormalisePosted [][2]json.RawMessage `json:"normalise_posted"`
	Identity        [][2]json.RawMessage `json:"identity"`
	RecheckDays     [][2]json.RawMessage `json:"recheck_days"`
	LeverPosted     [][2]json.RawMessage `json:"lever_posted"`
}

func loadVectors(t *testing.T) vectorFile {
	t.Helper()
	raw, err := os.ReadFile("testdata/vectors.json")
	if err != nil {
		t.Skipf("no vectors (run scripts/ats_fleet_parity.py vectors): %v", err)
	}
	var v vectorFile
	if err := json.Unmarshal(raw, &v); err != nil {
		t.Fatal(err)
	}
	return v
}

// decode reads a JSON value the way Response.JSON does, so numbers stay
// json.Number exactly as a scraper would see them.
func decode(t *testing.T, raw json.RawMessage, into any) {
	t.Helper()
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	if err := dec.Decode(into); err != nil {
		t.Fatal(err)
	}
}

// check reports at most a handful of failures per vector set, and the count.
type check struct {
	t      *testing.T
	name   string
	failed int
}

func (c *check) eq(input any, got, want any) {
	if got == want {
		return
	}
	c.failed++
	if c.failed <= 15 {
		c.t.Errorf("%s(%q)\n got  %q\n want %q", c.name, input, got, want)
	}
}

func (c *check) done(total int) {
	if c.failed > 0 {
		c.t.Errorf("%s: %d of %d vectors differ", c.name, c.failed, total)
	}
}

func TestHTMLToTextVectors(t *testing.T) {
	v := loadVectors(t)
	c := &check{t: t, name: "HTMLToText"}
	for _, pair := range v.HTMLToText {
		var in, want string
		decode(t, pair[0], &in)
		decode(t, pair[1], &want)
		c.eq(in, HTMLToText(in), want)
	}
	c.done(len(v.HTMLToText))
}

func TestNormalisePostedVectors(t *testing.T) {
	v := loadVectors(t)
	c := &check{t: t, name: "NormalisePosted"}
	for _, pair := range v.NormalisePosted {
		var in any
		var want string
		decode(t, pair[0], &in)
		decode(t, pair[1], &want)
		c.eq(in, NormalisePosted(in), want)
	}
	c.done(len(v.NormalisePosted))
}

func TestIdentityVectors(t *testing.T) {
	v := loadVectors(t)
	c := &check{t: t, name: "Identity"}
	for _, pair := range v.Identity {
		var in map[string]string
		var want [2]string
		decode(t, pair[0], &in)
		decode(t, pair[1], &want)
		base, posted := Identity(in["job_url"], in["company"], in["_source_site"], in["date_posted"])
		c.eq(in, base+"\x00"+posted, want[0]+"\x00"+want[1])
	}
	c.done(len(v.Identity))
}

func TestRecheckDaysVectors(t *testing.T) {
	v := loadVectors(t)
	c := &check{t: t, name: "recheckDays"}
	for _, pair := range v.RecheckDays {
		var in string
		var want int
		decode(t, pair[0], &in)
		decode(t, pair[1], &want)
		c.eq(in, recheckDays(in), want)
	}
	c.done(len(v.RecheckDays))
}

func TestLeverPostedVectors(t *testing.T) {
	v := loadVectors(t)
	c := &check{t: t, name: "leverPosted"}
	for _, pair := range v.LeverPosted {
		var in any
		var want string
		decode(t, pair[0], &in)
		decode(t, pair[1], &want)
		posting := map[string]any{}
		if in != nil {
			posting["createdAt"] = in
		}
		c.eq(in, leverPosted(posting), want)
	}
	c.done(len(v.LeverPosted))
}
