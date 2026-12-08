package fleet

// Ported reports which platforms this binary scrapes. Each entry is added only
// after its parity run against the Python scraper passed (see
// scripts/ats_fleet_parity.py and ats_fleet/README.md). Every other platform
// stays on the Python path.
var Ported = map[string]Scraper{
	"greenhouse": scrapeGreenhouse,
	"lever":      scrapeLever,
	"ashby":      scrapeAshby,
}

// Revalidated is ats_service.ATS_REVALIDATED_PLATFORMS: platforms where one
// request is the whole board, so a 304 may skip it.
var Revalidated = map[string]bool{
	"greenhouse": true, "lever": true, "ashby": true, "workable": true, "breezy": true,
	"recruitee": true, "teamtailor": true, "rippling": true, "jazzhr": true, "jobvite": true,
	"paylocity": true, "applicantpro": true, "personio": true, "pinpoint": true,
}
