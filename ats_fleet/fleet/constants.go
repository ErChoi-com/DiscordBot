package fleet

import "sort"

// SharedConstants are the settings this package copies from the Python
// scraper. `atsfleet constants` prints them, and
// tests/test_ats_fleet_go.py fails when one no longer matches its Python
// source, so a change on either side cannot quietly drift.
func SharedConstants() map[string]any {
	revalidated := make([]string, 0, len(Revalidated))
	for name := range Revalidated {
		revalidated = append(revalidated, name)
	}
	sort.Strings(revalidated)
	return map[string]any{
		"USER_AGENTS":                   userAgents,
		"ACCEPT_ENCODING":               AcceptEncoding,
		"ATS_REVALIDATED_PLATFORMS":     revalidated,
		"REQUEST_TIMEOUT":               RequestTimeout.Seconds(),
		"DEAD_SLUG_TTL_DAYS":            DeadSlugTTLDays,
		"DEAD_SLUG_RECHECK_DAYS":        DeadSlugRecheckDays,
		"DEAD_SLUG_RECHECK_SPREAD_DAYS": DeadSlugRecheckSpreadDay,
		"_REFUSAL_TRIP":                 refusalTrip,
		"ats_etags.TTL_S":               etagTTL,
		"ats_etags.PRUNE_AGE_S":         etagPruneAge,
	}
}
