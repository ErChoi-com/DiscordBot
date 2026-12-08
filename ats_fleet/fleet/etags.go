package fleet

// Conditional-fetch validators, ported from services/ats_etags.py, in a store
// the Go fleet owns alone: data/ats_fleet/etags.db. (The Python store wipes
// itself on a schema-version mismatch, so sharing it would let one side erase
// the other's validators.)
//
// The two-phase rule is the same as Python's, split across two processes:
//
//	scrape: 200 -> staged; slug collected before the deadline -> pending
//	        (written to the pending table under this run's id)
//	commit: only after Python has written the rows to the archive, a second
//	        `atsfleet commit` moves that run's pending rows into board_etags.
//
// A run whose rows never reach the archive is simply never committed; the next
// scrape of the platform deletes its leftover pending rows.

import (
	"database/sql"
	"os"
	"path/filepath"
	"sync"
	"time"
)

const (
	etagTTL       = 3 * 86400.0
	etagPruneAge  = 30 * 86400.0
	etagSchemaVer = "1"
)

type validator struct {
	etag, lastMod string
	storedAt      float64
}

type staged struct{ slug, etag, lastMod string }

type ETags struct {
	path     string
	platform string
	enabled  bool

	mu        sync.Mutex
	snapshot  map[string]validator
	staged    map[string]staged
	unchanged int
}

func etagPath(dataDir string) string { return filepath.Join(dataDir, "ats_fleet", "etags.db") }

func openETagStore(path string) (*sql.DB, error) {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return nil, err
	}
	db, err := sql.Open("sqlite", "file:"+filepath.ToSlash(path)+
		"?_pragma=busy_timeout(30000)&_pragma=journal_mode(WAL)&_pragma=synchronous(NORMAL)")
	if err != nil {
		return nil, err
	}
	db.SetMaxOpenConns(1)
	_, err = db.Exec(`
		CREATE TABLE IF NOT EXISTS board_etags (
			platform  TEXT NOT NULL,
			slug      TEXT NOT NULL,
			url       TEXT NOT NULL,
			etag      TEXT NOT NULL DEFAULT '',
			last_mod  TEXT NOT NULL DEFAULT '',
			stored_at REAL NOT NULL,
			PRIMARY KEY (platform, url)
		);
		CREATE TABLE IF NOT EXISTS pending_etags (
			run_id   TEXT NOT NULL,
			platform TEXT NOT NULL,
			slug     TEXT NOT NULL,
			url      TEXT NOT NULL,
			etag     TEXT NOT NULL DEFAULT '',
			last_mod TEXT NOT NULL DEFAULT '',
			PRIMARY KEY (run_id, url)
		);
		CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
		INSERT OR IGNORE INTO meta (key, value) VALUES ('schema_version', '` + etagSchemaVer + `');`)
	if err != nil {
		db.Close()
		return nil, err
	}
	return db, nil
}

// LoadETags is ats_etags.reset: load the platform's validators once and drop
// any pending rows an earlier, uncommitted run left behind. A store that cannot
// be opened means every board is fetched in full, never that a scrape stops.
func LoadETags(dataDir, platform string, enabled bool) *ETags {
	e := &ETags{path: etagPath(dataDir), platform: platform, enabled: enabled,
		snapshot: map[string]validator{}, staged: map[string]staged{}}
	if !enabled {
		return e
	}
	db, err := openETagStore(e.path)
	if err != nil {
		return e
	}
	defer db.Close()
	db.Exec("DELETE FROM pending_etags WHERE platform = ?", platform)
	rows, err := db.Query("SELECT url, etag, last_mod, stored_at FROM board_etags WHERE platform = ?", platform)
	if err != nil {
		return e
	}
	defer rows.Close()
	for rows.Next() {
		var url, etag, lm string
		var at float64
		if rows.Scan(&url, &etag, &lm, &at) == nil {
			e.snapshot[url] = validator{etag, lm, at}
		}
	}
	return e
}

// Conditional is ats_etags.conditional_headers.
func (e *ETags) Conditional(url string) map[string]string {
	if !e.enabled {
		return nil
	}
	e.mu.Lock()
	v, ok := e.snapshot[url]
	e.mu.Unlock()
	if !ok || nowSeconds()-v.storedAt > etagTTL {
		return nil
	}
	h := map[string]string{}
	if v.etag != "" {
		h["If-None-Match"] = v.etag
	}
	if v.lastMod != "" {
		h["If-Modified-Since"] = v.lastMod
	}
	if len(h) == 0 {
		return nil
	}
	return h
}

// Record buffers a 200's validators (an empty pair overwrites an old one).
func (e *ETags) Record(slug, url, etag, lastMod string) {
	if !e.enabled {
		return
	}
	e.mu.Lock()
	e.staged[url] = staged{slug, trimSpace(etag), trimSpace(lastMod)}
	e.mu.Unlock()
}

// Forget drops a validator whose body could not be used.
func (e *ETags) Forget(url string) {
	e.mu.Lock()
	delete(e.snapshot, url)
	delete(e.staged, url)
	e.mu.Unlock()
}

func (e *ETags) NoteUnchanged() {
	e.mu.Lock()
	e.unchanged++
	e.mu.Unlock()
}

func (e *ETags) Unchanged() int {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.unchanged
}

// Promote writes the staged validators of the boards whose rows were collected
// to the pending table under runID. Returns how many.
func (e *ETags) Promote(runID string, reached map[string]bool) int {
	if !e.enabled {
		return 0
	}
	e.mu.Lock()
	var keep []struct {
		url string
		s   staged
	}
	for url, s := range e.staged {
		if reached[s.slug] {
			keep = append(keep, struct {
				url string
				s   staged
			}{url, s})
		}
	}
	e.staged = map[string]staged{}
	e.mu.Unlock()
	if len(keep) == 0 {
		return 0
	}
	db, err := openETagStore(e.path)
	if err != nil {
		return 0
	}
	defer db.Close()
	tx, err := db.Begin()
	if err != nil {
		return 0
	}
	stmt, err := tx.Prepare("INSERT OR REPLACE INTO pending_etags (run_id, platform, slug, url, etag, last_mod) VALUES (?, ?, ?, ?, ?, ?)")
	if err != nil {
		tx.Rollback()
		return 0
	}
	for _, k := range keep {
		if _, err := stmt.Exec(runID, e.platform, k.s.slug, k.url, k.s.etag, k.s.lastMod); err != nil {
			stmt.Close()
			tx.Rollback()
			return 0
		}
	}
	stmt.Close()
	if tx.Commit() != nil {
		return 0
	}
	return len(keep)
}

// CommitRun is the second phase: move one run's pending validators into the
// board table, prune long-unasked boards, drop the run's pending rows.
func CommitRun(dataDir, platform, runID string) (int, error) {
	db, err := openETagStore(etagPath(dataDir))
	if err != nil {
		return 0, err
	}
	defer db.Close()
	now := nowSeconds()
	tx, err := db.Begin()
	if err != nil {
		return 0, err
	}
	res, err := tx.Exec(`
		INSERT INTO board_etags (platform, slug, url, etag, last_mod, stored_at)
		SELECT platform, slug, url, etag, last_mod, ? FROM pending_etags
		WHERE run_id = ? AND platform = ?
		ON CONFLICT(platform, url) DO UPDATE SET
			slug=excluded.slug, etag=excluded.etag,
			last_mod=excluded.last_mod, stored_at=excluded.stored_at`, now, runID, platform)
	if err != nil {
		tx.Rollback()
		return 0, err
	}
	n, _ := res.RowsAffected()
	if _, err := tx.Exec("DELETE FROM board_etags WHERE platform = ? AND stored_at < ?", platform, now-etagPruneAge); err != nil {
		tx.Rollback()
		return 0, err
	}
	if _, err := tx.Exec("DELETE FROM pending_etags WHERE run_id = ?", runID); err != nil {
		tx.Rollback()
		return 0, err
	}
	return int(n), tx.Commit()
}

func nowSeconds() float64 { return float64(time.Now().UnixNano()) / 1e9 }
