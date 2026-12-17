"""Started as a copy of https://github.com/Feashliaa/job-board-aggregator.

That is no longer what this package is, and the description that said so was
worth correcting: it told the next reader these files are verbatim copies to be
left alone and reached only through ats_service, when six of the seven are
imported directly by the bot and have been rewritten around its needs.

ADOPTED -- owned by this repo, imported directly, edit freely:

    merge_data        the archive writer; 14 importers outside this package
    geo_db            GeoNames lookups; 8
    geolocation       location parsing; 4
    archive_index     the SQLite dedup index behind merge_data
    description_cache descriptions keyed by URL
    db_release        daily jobs.db snapshot as a GitHub release, called from
                      the ATS scrape loop next to merge_data's archive commit
    geo_priority      which boards post in which country, which decides fleet
                      order in watchers.manager._ordered_slugs
    day_index         the slim per-day index of jobs.db that the job
                      watchers' archived-ATS reads share (job_service)

VENDORED -- an upstream copy, imported by nothing:

    scraper           the aggregator's own ATS fetchers, superseded by
                      services.ats_service. One local edit: a duplicated
                      "trainee|graduate|new grad" key in
                      job_tier_classification's pattern dict was dropped (the
                      second copy silently overwrote the first anyway). Otherwise
                      upstream's text. Its "TODO - Add Workable" is
                      upstream's text, not an open item here; ats_service has
                      scraped Workable for as long as the platform list has
                      existed. Kept as the reference the adopted modules were
                      derived from, so a question about why one of them behaves
                      the way it does has an answer that is not a guess.

UNWIRED -- written here, exercised, but nothing in the bot imports it:

    semantic_dedup    cosine dedup over job text. Not adopted (the bot never
                      imports it -- its only importers are the two
                      tests/stress_test_*.py files) and not vendored (it is
                      not an upstream copy; it was written for this repo), so
                      it had no honest home until this list existed.
                      docs/semantic-models.md documents a
                      semantic_dedup_threshold of 0.92 that no running code
                      reads, and 0.92 measures near-zero recall on full job
                      text -- where an unused default drifts to. Wiring it in
                      or deleting it is an open decision, and this list is
                      here so it stays visible instead of being filed as one
                      of the other two and forgotten.

tests/test_jba_package_docs.py keeps these three lists honest, because a file
quietly moving from the second group to the first is exactly how the previous
description stopped being true.
"""
