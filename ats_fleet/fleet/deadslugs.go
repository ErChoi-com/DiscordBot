package fleet

// Dead-slug bookkeeping, ported from ats_service (_is_dead, _mark_dead,
// _mark_alive, flush_dead_slugs) and written in the same file format at
// data/dead_slugs/<platform>.json, which the MCP server and other scripts read.
//
// One deliberate difference from Python: the save is read-merge-write. Python
// loads the file once per process and later dumps its whole cache over it, so
// any other writer's marks in between are lost. Go re-reads the file at save
// time and applies only this run's own changes on top.

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode/utf16"

	"golang.org/x/crypto/blake2b"
)

const (
	DeadSlugTTLDays          = 90
	DeadSlugRecheckDays      = 7
	DeadSlugRecheckSpreadDay = 7
	harvestLockName          = ".harvest.lock"
	harvestLockStale         = 6 * time.Hour
)

type DeadSlugs struct {
	mu       sync.Mutex
	dir      string
	platform string
	dates    map[string]string // slug -> YYYY-MM-DD, as loaded
	marked   map[string]string // marked dead this run
	alive    map[string]bool   // cleared this run
	today    func() string
	logf     func(string, ...any)
}

func localToday() string { return time.Now().Format("2006-01-02") }

func NewDeadSlugs(dataDir, platform string, logf func(string, ...any)) *DeadSlugs {
	d := &DeadSlugs{
		dir:      filepath.Join(dataDir, "dead_slugs"),
		platform: platform,
		marked:   map[string]string{},
		alive:    map[string]bool{},
		today:    localToday,
		logf:     logf,
	}
	dates, err := d.read()
	if err != nil {
		// Probes the dead slugs this run; Flush re-reads and will not save
		// over the file while it stays unreadable.
		logf("[ats] %s: dead slugs unreadable, checking every slug: %v", platform, err)
		dates = map[string]string{}
	}
	d.dates = dates
	return d
}

func (d *DeadSlugs) path() string { return filepath.Join(d.dir, d.platform+".json") }

// read accepts the three shapes Python accepts: a list (legacy; dated today),
// {slug: "date"} and {slug: {"date": ...}}. A missing file is empty. Any other
// failure is an error, never empty: Flush must not save over a file it could
// not read (another writer's replace in progress, a scanner holding it), or
// every dead slug on the platform comes back to life.
func (d *DeadSlugs) read() (map[string]string, error) {
	out := map[string]string{}
	raw, err := os.ReadFile(d.path())
	if errors.Is(err, fs.ErrNotExist) {
		return out, nil
	}
	if err != nil {
		return nil, err
	}
	var data any
	dec := json.NewDecoder(strings.NewReader(string(raw)))
	dec.UseNumber()
	if err := dec.Decode(&data); err != nil {
		return nil, fmt.Errorf("%s: %w", d.path(), err)
	}
	if _, err := dec.Token(); !errors.Is(err, io.EOF) {
		return nil, fmt.Errorf("%s: trailing data", d.path())
	}
	today := d.today()
	switch t := data.(type) {
	case []any:
		for _, s := range t {
			out[Str(s)] = today
		}
	case map[string]any:
		for slug, val := range t {
			if m, ok := val.(map[string]any); ok {
				if v, ok := m["date"]; ok {
					out[slug] = Str(v)
				} else {
					out[slug] = today
				}
				continue
			}
			if Truthy(val) {
				out[slug] = Str(val)
			} else {
				out[slug] = today
			}
		}
	default:
		return nil, fmt.Errorf("%s: neither a list nor an object", d.path())
	}
	return out, nil
}

func recheckDays(slug string) int {
	if DeadSlugRecheckSpreadDay <= 0 {
		return DeadSlugRecheckDays
	}
	h, _ := blake2b.New(4, nil)
	h.Write([]byte(slug))
	sum := h.Sum(nil)
	n := uint32(sum[0])<<24 | uint32(sum[1])<<16 | uint32(sum[2])<<8 | uint32(sum[3])
	return DeadSlugRecheckDays + int(n%uint32(DeadSlugRecheckSpreadDay))
}

func daysAgo(today string, days int) string {
	t, err := time.Parse("2006-01-02", today)
	if err != nil {
		t = time.Now()
	}
	return t.AddDate(0, 0, -days).Format("2006-01-02")
}

// IsDead is _is_dead: true while the mark is younger than the slug's recheck age.
func (d *DeadSlugs) IsDead(slug string) bool {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.alive[slug] {
		return false
	}
	marked, ok := d.marked[slug]
	if !ok {
		marked, ok = d.dates[slug]
	}
	if !ok {
		return false
	}
	if marked == "" {
		return true
	}
	return marked > daysAgo(d.today(), recheckDays(slug))
}

func (d *DeadSlugs) MarkDead(slug string) {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.marked[slug] = d.today()
	delete(d.alive, slug)
}

// MarkAlive is _mark_alive: only a slug that is marked needs clearing.
func (d *DeadSlugs) MarkAlive(slug string) {
	d.mu.Lock()
	defer d.mu.Unlock()
	_, inMarked := d.marked[slug]
	_, inDates := d.dates[slug]
	if !inMarked && !inDates {
		return
	}
	delete(d.marked, slug)
	d.alive[slug] = true
}

// Counts reports this run's changes.
func (d *DeadSlugs) Counts() (marked, cleared int) {
	d.mu.Lock()
	defer d.mu.Unlock()
	return len(d.marked), len(d.alive)
}

// Flush re-reads the file, applies this run's marks and clears, purges entries
// past the TTL, and writes atomically. Skipped while a live harvest holds the
// directory's lock.
func (d *DeadSlugs) Flush() error {
	d.mu.Lock()
	defer d.mu.Unlock()
	if locked, who := harvestLockHeld(d.dir); locked {
		d.logf("[ats] %s: dead slugs not saved: harvest %s holds %s", d.platform, who, harvestLockName)
		return nil
	}
	current, err := d.read()
	if err != nil {
		return fmt.Errorf("not saved, file unreadable: %w", err)
	}
	changed := false
	for slug := range d.alive {
		if _, ok := current[slug]; ok {
			delete(current, slug)
			changed = true
		}
	}
	for slug, date := range d.marked {
		if current[slug] != date {
			current[slug] = date
			changed = true
		}
	}
	cutoff := daysAgo(d.today(), DeadSlugTTLDays)
	for slug, marked := range current {
		if marked < cutoff {
			delete(current, slug)
			changed = true
		}
	}
	if !changed {
		return nil
	}
	if err := os.MkdirAll(d.dir, 0o755); err != nil {
		return err
	}
	return atomicWrite(d.path(), []byte(pyJSONDict(current)))
}

// harvestLockHeld reads scripts/harvest_ats.py's lock: a pid, considered stale
// after six hours or once the pid is gone.
func harvestLockHeld(dir string) (bool, string) {
	p := filepath.Join(dir, harvestLockName)
	info, err := os.Stat(p)
	if err != nil || time.Since(info.ModTime()) > harvestLockStale {
		return false, ""
	}
	raw, err := os.ReadFile(p)
	if err != nil {
		return false, ""
	}
	pid, err := strconv.Atoi(strings.TrimSpace(string(raw)))
	if err != nil || pid <= 0 {
		return false, ""
	}
	if !pidAlive(pid) {
		return false, ""
	}
	return true, strconv.Itoa(pid)
}

// atomicWrite is tmp + rename, retried: on Windows a rename onto a file another
// process has open fails with a sharing violation, and the old file must then
// survive untouched.
func atomicWrite(target string, data []byte) error {
	tmp := fmt.Sprintf("%s.%d.tmp", target, os.Getpid())
	if err := os.WriteFile(tmp, data, 0o644); err != nil {
		os.Remove(tmp)
		return err
	}
	var err error
	for attempt := 0; attempt < 8; attempt++ {
		if err = os.Rename(tmp, target); err == nil {
			return nil
		}
		time.Sleep(time.Duration(50<<attempt) * time.Millisecond)
	}
	os.Remove(tmp)
	return err
}

// pyJSONDict is json.dumps(dict, indent=2, sort_keys=True) for str -> str.
func pyJSONDict(m map[string]string) string {
	if len(m) == 0 {
		return "{}"
	}
	var b strings.Builder
	b.WriteString("{\n")
	keys := sortedKeys(m)
	for i, k := range keys {
		b.WriteString("  ")
		b.WriteString(pyJSONString(k))
		b.WriteString(": ")
		b.WriteString(pyJSONString(m[k]))
		if i < len(keys)-1 {
			b.WriteString(",")
		}
		b.WriteString("\n")
	}
	b.WriteString("}")
	return b.String()
}

// pyJSONString is Python's json string encoding with ensure_ascii=True.
func pyJSONString(s string) string {
	var b strings.Builder
	b.WriteByte('"')
	for _, r := range s {
		switch r {
		case '"':
			b.WriteString(`\"`)
		case '\\':
			b.WriteString(`\\`)
		case '\n':
			b.WriteString(`\n`)
		case '\r':
			b.WriteString(`\r`)
		case '\t':
			b.WriteString(`\t`)
		case '\b':
			b.WriteString(`\b`)
		case '\f':
			b.WriteString(`\f`)
		default:
			if r < 0x20 || r > 0x7e {
				if r > 0xffff {
					r1, r2 := utf16.EncodeRune(r)
					fmt.Fprintf(&b, `\u%04x\u%04x`, r1, r2)
				} else {
					fmt.Fprintf(&b, `\u%04x`, r)
				}
				continue
			}
			b.WriteRune(r)
		}
	}
	b.WriteByte('"')
	return b.String()
}
