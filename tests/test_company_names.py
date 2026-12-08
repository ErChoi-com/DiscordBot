"""Employer names for ATS tenants: the cleaner, the store, the resolvers, and
the path from a scraper's row to the "Site/Company" label in Discord.

The cleaner cases are measured values -- careers-page titles and feed names
taken from live tenants -- so each row is a string the bot has actually met.
The store is driven with an injected clock and calendar rather than sleeps,
and the integration tests run the real fan-out over a fake HTTP layer, so a
name that never reaches the row or the label fails here.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from datetime import date, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from quality import properties as P  # noqa: E402
from services import ats_service as A  # noqa: E402
from services import company_names as N  # noqa: E402
from services.company_names import (  # noqa: E402
    DEFAULT_RESOLVERS,
    CompanyNameCleaner,
    CompanyNames,
    page_title,
)
from services.company_names.affixes import Affixes, AffixLearner  # noqa: E402


# ── the cleaner ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("raw, expected", [
    # Careers-page titles: the employer survives, the page furniture does not.
    ("Eye Care Partners Careers", "Eye Care Partners"),
    ("Careers at Sage Ventures LLC", "Sage Ventures"),
    ("Jobs at Gathr Outdoors", "Gathr Outdoors"),
    ("Muchacho - Current Openings", "Muchacho"),
    ("NEO2 Consultant | Careers", "NEO2 Consultant"),
    ("WTW External Careers Site", "WTW"),
    ("Legrand Group Opportunities - Join us", "Legrand Group"),
    ("Carelink Career Page", "Carelink"),
    ("Amwaste Careers", "Amwaste"),
    ("Arise Staffing - Job Openings", "Arise Staffing"),
    ("Working at CommonSpirit Health", "CommonSpirit Health"),
    ("Jobs bei Pegador", "Pegador"),
    ("Bill Jacobs Company Job Listings", "Bill Jacobs Company"),
    # Read live from tenants (2026-10-15).
    ("NaphCare | Careers Center | Welcome", "NaphCare"),
    ("VHC Health | Careers Center | Welcome", "VHC Health"),
    ("EKFC Careers", "EKFC"),
    ("Jobs bei ZIM Aircraft Seating GmbH", "ZIM Aircraft Seating"),
    ("Jobs bei https://bethanien-karriere.de/", ""),
    ("www.acme.com", ""),
    ("Crescent Hospice - Serving South Carolina", "Crescent Hospice - Serving South Carolina"),
    ("Clear Capital | CubiCasa  | restb.ai", "Clear Capital | CubiCasa | restb.ai"),
    ("Welcome", "Welcome"),
    # Payroll entity codes (Workday hiringOrganization, Paylocity ModuleTitle).
    ("01 VITALANT", "VITALANT"),
    ("CO39 St. Lukes Hospital", "St. Lukes Hospital"),
    ("CO_210 G Adventures Inc (Barbados)", "G Adventures Inc (Barbados)"),
    ("CS153030 - River Bend Golf & Country Club", "River Bend Golf & Country Club"),
    ("84 Lumber", "84 Lumber"),
    ("3M", "3M"),
    ("A1 Garage Doors", "A1 Garage Doors"),
    ("7-Eleven", "7-Eleven"),
    ("24 Hour Fitness", "24 Hour Fitness"),
    # Legal forms come off the end, whole runs of them; a name stays a name.
    ("ESTWING MANUFACTURING CO, INC.", "ESTWING MANUFACTURING"),
    ("Standard Textile Co., Inc.", "Standard Textile"),
    ("Jobs bei Vollack Gruppe GmbH & Co. KG", "Vollack Gruppe"),
    ("First Page Sage, LLC", "First Page Sage"),
    ("The Learning Center for the Deaf Inc", "The Learning Center for the Deaf"),
    ("Smith & Co", "Smith & Co"),
    ("The Limited", "The Limited"),
    # The lead-in goes before the split, or the name's side loses to it.
    ("Jobs bei GESIS – Leibniz-Institut für Sozialwissenschaften",
     "GESIS – Leibniz-Institut für Sozialwissenschaften"),
    ("Jobs bei deeploi - This is IT", "deeploi - This is IT"),
    ("Jobs bei", ""),
    # Repeated parts are one part; furniture is never what a name is judged against.
    ("WinCo Foods - WinCo Foods", "WinCo Foods"),
    ("B&Q Careers: Home", "B&Q"),
    ("Silver Fern Farms External Careers Site - 2022", "Silver Fern Farms"),
    ("Pearson Candidate Experience Site", "Pearson"),
    # Vendor parts go first, so a careers side is never all that is left.
    ("Acme Careers | Jobvite", "Acme"),
    ("Pegador - Personio", "Pegador"),
    # Names that only look like titles stay whole.
    ("CaptiveAire - Region 114 Western PA", "CaptiveAire - Region 114 Western PA"),
    ("Front Page", "Front Page"),
    ("Career Education Corp", "Career Education"),
    ("Acme Inc.", "Acme"),
    ("Yahoo!", "Yahoo!"),
    ("Coca-Cola", "Coca-Cola"),
    ("Nokia®", "Nokia"),
    # Nobody is named.
    ("Candidate Experience site", ""),
    ("Careers", ""),
    ("Workday", ""),
    ("Jobvite", ""),
    ("", ""),
    ("  ", ""),
    ("12345", ""),
    ("x" * 81, ""),
])
def test_cleaner_keeps_the_employer_and_nothing_else(raw, expected):
    assert CompanyNameCleaner().clean(raw) == expected


# Brand words of the shapes tenants use: digits, an ampersand, an apostrophe,
# a hyphen, non-ASCII. Composed into names no rule above touches.
_BRAND_WORDS = ["Acme", "Northwind", "Straughan", "Environmental", "1NCE", "K·Coe", "Isom", "D'Addario",
                "Rolls-Royce", "84", "Lumber", "3M", "Flügel", "Gathr", "Outdoors", "Ferguson", "Moving",
                "Lake", "Doctors", "XR", "Trading", "GreenLite", "Sazerac", "Énergie", "Bros"]

# The decorations the module docstring and the cases above say come off.
_DECORATIONS = ["{n} Careers", "Careers at {n}", "Jobs at {n}", "Jobs bei {n}", "{n} - Career Page", "{n} - Careers",
                "Working at {n}", "{n} | Jobvite", "{n} Jobs", "Careers | {n}", "{n} | Careers", "{n}®",
                "  {n}  ", "{n} Inc.", "{n}, LLC - Careers", "{n} GmbH & Co. KG", "{n} | Careers | Welcome",
                "{n} Career Opportunities", "{n} Job Board", "{n} | Careers Center | Welcome", "{n} - Job Openings"]


def _plain_name(rng):
    """A name with nothing a rule cuts: no careers or legal word at either end
    and not shaped like a payroll code. (A brand that IS that shape -- "CTM360
    | Careers" -- reads as a code and is lost; no tenant in the store has hit
    it, so it is left out here rather than pinned.)"""
    from services.company_names import cleaner as C
    name = " ".join(rng.choice(_BRAND_WORDS) for _ in range(rng.randint(1, 3)))
    last = C._bare(name.split()[-1])
    if (C._ENTITY_CODE.match(name) or last in C._SUFFIX_WORDS | C._LEGAL_WORDS
            or not any(ch.isalpha() for ch in name)          # "84" alone names nobody
            or name.lower() in C.DEFAULT_VENDOR_NAMES):
        return P.SKIP
    return name


def test_any_name_in_any_careers_page_dressing_cleans_back_to_itself():
    """Checked first against 40,000 dressings of 61,522 real stored names:
    4 differed, every one a payroll-code-shaped brand."""
    cleaner = CompanyNameCleaner()
    P.for_all(lambda rng: (n := _plain_name(rng), n if n is P.SKIP else rng.choice(_DECORATIONS).format(n=n)),
              lambda case: case[0] is P.SKIP or cleaner.clean(case[1]) == case[0],
              seeds=range(1500), template="dressing")


def test_cleaner_takes_anything_and_never_raises():
    """Whatever a careers page or an API field holds, the answer is a name
    fit to show -- trimmed, within the length cap, no trademark marks -- or
    nothing."""
    cleaner = CompanyNameCleaner()
    hostile = list("aZ9 -|:,&'()®™–—") + ["Careers", "Jobs bei", "Inc.", "GmbH", "&amp;",
                                         "Workday", "https://", "🚀", "\n"]

    def value(rng):
        if rng.random() < 0.1:
            return rng.choice([None, 42, {"name": "Acme"}, ["Acme"], b"Acme", 3.5])
        return "".join(rng.choice(hostile) for _ in range(rng.randint(0, 20)))

    def holds(raw, name):
        assert isinstance(name, str)
        assert name == name.strip() and len(name) <= 80
        assert not any(mark in name for mark in "®™©")
        assert isinstance(raw, str) or name == ""
    P.postcondition(cleaner.clean, value, holds, seeds=range(3000))


def test_cleaner_vendor_list_is_its_own():
    """Oracle is not a vendor word by default: host eeho is Oracle hiring."""
    assert CompanyNameCleaner().clean("Oracle") == "Oracle"
    assert CompanyNameCleaner(vendor_names=("oracle",)).clean("Oracle") == ""


# ── the store ───────────────────────────────────────────────────────────────

class _Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class _Calendar:
    def __init__(self, day=date(2026, 10, 1)):
        self.day = day

    def __call__(self):
        return self.day


def _store(tmp_path, **kw):
    kw.setdefault("clock", _Clock())
    kw.setdefault("today", _Calendar())
    return CompanyNames(tmp_path / "names.json", **kw)


def _entries(tmp_path):
    """The stored tenants, without the _meta record."""
    stored = json.loads((tmp_path / "names.json").read_text(encoding="utf-8"))
    return {k: v for k, v in stored.items() if k != "_meta"}


def test_record_cleans_keeps_and_looks_up_by_platform_and_company(tmp_path):
    names = _store(tmp_path)
    assert names.record("greenhouse", "acme", "Acme Careers") == "Acme"
    assert names.lookup("greenhouse", "acme") == "Acme"
    # Same slug, different platform: a different tenant.
    assert names.lookup("lever", "acme") == ""
    assert names.lookup("greenhouse", "") == ""


def test_a_name_that_cleans_to_nothing_is_not_recorded(tmp_path):
    names = _store(tmp_path)
    assert names.record("greenhouse", "acme", "Careers") == ""
    names.flush()
    assert not (tmp_path / "names.json").exists()


def test_flush_writes_once_and_atomically(tmp_path):
    names = _store(tmp_path)
    names.record("greenhouse", "acme", "Acme")
    names.flush()
    path = tmp_path / "names.json"
    assert _entries(tmp_path) == {
        "greenhouse:acme": {"name": "Acme", "checked": "2026-10-01", "raw": "Acme"}}
    assert json.loads(path.read_text(encoding="utf-8"))["_meta"]["rules"] == \
        CompanyNameCleaner.RULES_VERSION
    assert [p.name for p in tmp_path.iterdir()] == ["names.json"]
    # Nothing changed: no write, so the mtime the MCP reader watches holds still.
    before = path.stat().st_mtime_ns
    time.sleep(0.02)
    names.record("greenhouse", "acme", "Acme")
    names.flush()
    assert path.stat().st_mtime_ns == before


def test_a_second_process_picks_up_writes_by_mtime(tmp_path):
    clock = _Clock()
    writer = _store(tmp_path)
    reader = _store(tmp_path, clock=clock, reload_seconds=30)
    assert reader.lookup("lever", "acme") == ""
    writer.record("lever", "acme", "Acme")
    writer.flush()
    # Throttled: the reader does not stat the file on every lookup.
    assert reader.lookup("lever", "acme") == ""
    clock.now += 31
    assert reader.lookup("lever", "acme") == "Acme"


def test_a_dirty_store_is_not_overwritten_by_a_reload(tmp_path):
    clock = _Clock()
    names = _store(tmp_path, clock=clock, reload_seconds=0)
    names.lookup("lever", "x")      # loaded, file absent
    other = _store(tmp_path)
    other.record("lever", "other", "Other")
    other.flush()
    names.record("lever", "acme", "Acme")
    clock.now += 1
    assert names.lookup("lever", "acme") == "Acme"


def test_a_corrupt_file_reads_as_empty(tmp_path):
    (tmp_path / "names.json").write_text("{not json", encoding="utf-8")
    names = _store(tmp_path)
    assert names.lookup("lever", "acme") == ""
    names.record("lever", "acme", "Acme")
    names.flush()
    assert _store(tmp_path).lookup("lever", "acme") == "Acme"


class _Resolver:
    def __init__(self, name="Acme"):
        self.name = name
        self.urls = []

    def url_for(self, company, sample_url):
        return f"https://names.test/{company}"

    def extract(self, body):
        return body


def _fetch(answers, calls=None):
    def fetch(url):
        if calls is not None:
            calls.append(url)
        return answers.get(url)
    return fetch


def test_an_empty_answer_is_kept_and_asked_again_after_recheck_days(tmp_path):
    calendar = _Calendar()
    names = _store(tmp_path, resolvers={"oracle": _Resolver()}, today=calendar,
                   recheck_days=30)
    calls = []
    fetch = _fetch({"https://names.test/h1": "Candidate Experience site"}, calls)
    assert names.resolve("oracle", "h1", "", fetch) == ""
    names.flush()
    assert _entries(tmp_path) == {"oracle:h1": {
        "name": "", "checked": "2026-10-01", "raw": "Candidate Experience site"}}

    # A fresh process: the empty answer stands for 30 days, then is asked again.
    names = _store(tmp_path, resolvers={"oracle": _Resolver()}, today=calendar,
                   recheck_days=30)
    calendar.day += timedelta(days=29)
    assert not names.needs_fetch("oracle", "h1")
    calendar.day += timedelta(days=2)
    assert names.needs_fetch("oracle", "h1")


def test_a_failed_read_waits_retry_seconds_in_memory_only(tmp_path):
    clock = _Clock()
    names = _store(tmp_path, resolvers={"oracle": _Resolver()}, clock=clock,
                   retry_seconds=3600)
    assert names.resolve("oracle", "h1", "", _fetch({})) == ""
    assert not names.needs_fetch("oracle", "h1")
    clock.now += 3601
    assert names.needs_fetch("oracle", "h1")
    names.flush()
    assert not (tmp_path / "names.json").exists()


def test_a_page_that_now_names_nobody_does_not_erase_a_known_name(tmp_path):
    calendar = _Calendar()
    names = _store(tmp_path, resolvers={"oracle": _Resolver()}, today=calendar,
                   recheck_days=0)
    names.record("oracle", "h1", "Definity")
    calendar.day += timedelta(days=400)
    assert not names.needs_fetch("oracle", "h1")    # a name is never re-asked
    names.resolve("oracle", "h1", "", _fetch({"https://names.test/h1": "Careers"}))
    assert names.lookup("oracle", "h1") == "Definity"


def test_a_platform_without_a_resolver_is_never_fetched(tmp_path):
    names = _store(tmp_path, resolvers={})
    calls = []
    assert not names.can_resolve("greenhouse")
    assert not names.needs_fetch("greenhouse", "acme")
    assert names.resolve_pending("greenhouse", {"acme": ""}, _fetch({}, calls)) == 0
    assert calls == []


def test_record_from_many_threads_loses_nothing(tmp_path):
    names = _store(tmp_path)
    barrier = threading.Barrier(16)

    def worker(i):
        barrier.wait()
        for j in range(50):
            names.record("lever", f"t{i}-{j}", f"Tenant{i}x{j}")

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    names.flush()
    stored = _entries(tmp_path)
    assert len(stored) == 16 * 50
    assert stored["lever:t7-49"]["name"] == "Tenant7x49"


# ── resolve_pending: bounded, because it runs inside a fan-out ─────────────

def test_resolve_pending_reads_only_due_tenants_up_to_max_tenants(tmp_path):
    names = _store(tmp_path, resolvers={"lever": _Resolver()})
    names.record("lever", "known", "Known")
    calls = []
    pending = {"known": "", **{f"t{i}": "" for i in range(10)}}
    answers = {f"https://names.test/t{i}": f"Tenant {i}" for i in range(10)}
    found = names.resolve_pending("lever", pending, _fetch(answers, calls), max_tenants=4)
    assert found == 4
    assert len(calls) == 4
    assert "https://names.test/known" not in calls


def test_resolve_pending_gives_up_at_max_seconds(tmp_path):
    names = _store(tmp_path, resolvers={"lever": _Resolver()})
    release = threading.Event()

    def fetch(url):
        if url.endswith("/slow"):
            release.wait(10)
        return "Fast Co" if url.endswith("/fast") else "Slow Co"

    started = time.monotonic()
    try:
        found = names.resolve_pending("lever", {"fast": "", "slow": ""}, fetch,
                                      max_seconds=0.3, workers=2)
        elapsed = time.monotonic() - started
    finally:
        release.set()
    assert elapsed < 3
    assert found == 1
    assert names.lookup("lever", "fast") == "Fast Co"


def test_a_resolver_that_raises_costs_only_its_own_tenant(tmp_path):
    names = _store(tmp_path, resolvers={"lever": _Resolver()})

    def fetch(url):
        if url.endswith("/bad"):
            raise RuntimeError("boom")
        return "Good Co"

    assert names.resolve_pending("lever", {"bad": "", "good": ""}, fetch) == 1
    assert names.lookup("lever", "good") == "Good Co"


# ── learned affixes, on 1,695 names read from live tenants (2026-10-15) ────

_LIVE = json.loads((Path(__file__).parent / "fixtures" / "company_names" /
                    "live_raw_names.json").read_text(encoding="utf-8"))


def _learned(platform):
    learner = AffixLearner(ignore=CompanyNameCleaner().fixed_words)
    affixes = learner.learn(_LIVE[platform])
    return {" ".join(a) for a in affixes.prefixes}, {" ".join(a) for a in affixes.suffixes}


def test_each_platform_learns_its_own_template():
    assert _learned("jazzhr")[1] >= {"- career page"}
    assert _learned("applicantpro") == ({"job listings -", "job listings", "job"}, {"jobs"})
    assert _learned("personio")[0] >= {"jobs bei"}
    assert _learned("icims")[1] >= {"careers center | welcome"}
    # Boards whose names carry no template learn none.
    for platform in ("ashby", "bamboohr", "greenhouse", "lever", "paylocity"):
        assert _learned(platform) == (set(), set()), platform


def test_no_platform_learns_a_word_of_real_names():
    """The commonest real name words reach 6% of a platform; the line is 15%."""
    name_words = {"the", "city", "of", "first", "credit", "union", "group", "health",
                  "services", "company"}
    for platform in _LIVE:
        prefixes, suffixes = _learned(platform)
        for affix in prefixes | suffixes:
            assert not set(affix.split()) & name_words, (platform, affix)


def test_jobvite_keeps_the_group_in_its_names():
    """Jobvite: "<name> Careers" on all 62, "<name> Group Careers" on 6."""
    assert _learned("jobvite") == (set(), {"careers"})
    assert CompanyNameCleaner().clean("CSM Group Careers", AffixLearner().learn(
        _LIVE["jobvite"])) == "CSM Group"


def test_an_extension_of_a_template_is_not_the_template():
    """A run over the share line is still not learned when it covers under
    half of the run it extends: 20 of 100 "<name> Careers" boards are
    "<name> Group Careers", and "Group" is part of those twenty names. At a
    10% line the live sample has the same shape: "jobs at" inside "jobs"
    (Personio), "inc jobs" inside "jobs" (ApplicantPro)."""
    names = ([f"Firm{i} Careers" for i in range(80)]
             + [f"Firm{i} Group Careers" for i in range(80, 100)])
    learned = AffixLearner().learn(names)
    assert learned.suffixes == (("careers",),)
    assert ("group", "careers") in AffixLearner(min_parent=0).learn(names).suffixes
    loose = AffixLearner(min_share=0.10).learn(_LIVE["personio"])
    assert ("jobs", "at") not in loose.prefixes and ("jobs", "bei") in loose.prefixes


def test_legal_forms_are_left_to_the_fixed_rule():
    """A learned "inc" would cut "Co., Inc." to "Co."; the fixed rule cuts it whole."""
    cleaner = CompanyNameCleaner()
    affixes = AffixLearner(ignore=cleaner.fixed_words).learn(_LIVE["workday"])
    assert not affixes
    assert cleaner.clean("Standard Textile Co., Inc.", affixes) == "Standard Textile"


def test_a_small_fleet_learns_only_what_nearly_all_of_it_carries():
    learner = AffixLearner()
    assert learner.learn(["A - Career Page", "B - Career Page", "C Inc"] * 1) == Affixes()
    twelve = [f"Tenant{i} - Career Page" for i in range(11)] + ["Acme Bakery"]
    assert ("career", "page") in learner.learn(twelve).suffixes


def test_an_affix_near_the_line_holds_once_learned():
    """13% is under 15% but over 0.75 x 15%: learned last time, kept this time."""
    names = [f"Shop{i} Hub" for i in range(13)] + [f"Firm{i} Works" for i in range(87)]
    learner = AffixLearner()
    fresh = learner.learn(names)
    assert ("hub",) not in fresh.suffixes
    assert ("hub",) in learner.learn(names, keep=Affixes(suffixes=[("hub",)])).suffixes


def test_affixes_never_cut_the_last_word():
    affixes = Affixes(prefixes=[("jobs", "bei")], suffixes=[("careers",)])
    assert affixes.strip("Jobs bei Careers") == "Careers"
    assert affixes.strip("Careers") == "Careers"
    assert affixes.covers("Jobs bei") and not affixes.covers("Jobs bei Pegador")


def test_the_store_learns_and_cleans_its_names_again(tmp_path):
    """iCIMS rows recorded before anything is learned read "Mythics - Careers
    Center"; the flush learns the platform's template and fixes them on disk."""
    names = _store(tmp_path)
    for i, raw in enumerate(_LIVE["icims"]):
        names.record("icims", f"t{i}", raw)
    key = f"t{_LIVE['icims'].index('Mythics Careers – Mythics, LLC | Careers Center | Welcome')}"
    winco = f"t{_LIVE['icims'].index('Careers, Jobs and Online Applications | WinCo Foods | WinCo Foods | Careers Center | Welcome')}"
    assert names.lookup("icims", key) == "Mythics - Careers Center"
    names.flush()
    assert names.lookup("icims", key) == "Mythics"
    assert names.lookup("icims", winco) == "WinCo Foods"
    # Another process reads the names as the writer cleaned them.
    reader = _store(tmp_path)
    assert reader.lookup("icims", key) == "Mythics"
    # A second flush with nothing new writes nothing.
    mtime = (tmp_path / "names.json").stat().st_mtime_ns
    names.flush()
    assert (tmp_path / "names.json").stat().st_mtime_ns == mtime


def test_template_leftovers_name_nobody(tmp_path):
    """Personio tenants that never filled in a name read just "Jobs bei"."""
    names = _store(tmp_path)
    for i, raw in enumerate(_LIVE["personio"]):
        names.record("personio", f"t{i}", raw)
    names.flush()
    blanks = [i for i, raw in enumerate(_LIVE["personio"]) if raw == "Jobs bei"]
    assert blanks
    assert all(names.lookup("personio", f"t{i}") == "" for i in blanks)


def test_new_cleaner_rules_reach_names_already_stored(tmp_path):
    (tmp_path / "names.json").write_text(json.dumps({
        "_meta": {"rules": 1, "affixes": {}},
        "workday": {"not": "an entry"},
        "workday:acme": {"name": "Acme Inc.", "checked": "2026-09-01", "raw": "Acme Inc."},
        "workday:old": {"name": "Old Name LLC", "checked": "2026-09-01"},
    }), encoding="utf-8")
    names = _store(tmp_path)
    assert names.lookup("workday", "acme") == "Acme Inc."
    names.flush()
    assert names.lookup("workday", "acme") == "Acme"
    # Without a raw there is nothing to clean again: it waits for the next row.
    assert names.lookup("workday", "old") == "Old Name LLC"
    stored = json.loads((tmp_path / "names.json").read_text(encoding="utf-8"))
    assert stored["_meta"]["rules"] == CompanyNameCleaner.RULES_VERSION
    assert "workday" not in stored


# ── resolvers, on page shapes saved from live tenants ──────────────────────

def _name(platform, body):
    return CompanyNameCleaner().clean(DEFAULT_RESOLVERS[platform].extract(body))


def test_ashby_reads_the_organization_name_with_its_json_escapes():
    body = ('<script>window.__appData = {"organization":{"id":"x","name":'
            '"Ben \\u0026 Jerry\\u0027s","publicWebsite":"https://b.test"}};</script>'
            '<title>Jobs</title>')
    assert _name("ashby", body) == "Ben & Jerry's"
    assert DEFAULT_RESOLVERS["ashby"].url_for("benjerry", "") == "https://jobs.ashbyhq.com/benjerry"


def test_ashby_falls_back_to_og_title():
    body = '<meta property="og:title" content="Jobs at Ramp">'
    assert _name("ashby", body) == "Ramp"


def test_rippling_reads_company_name_from_the_page_data():
    body = '<script id="__NEXT_DATA__">{"props":{"companyName":"Gathr Outdoors"}}</script>'
    assert _name("rippling", body) == "Gathr Outdoors"


def test_bamboohr_reads_the_company_info_json():
    body = json.dumps({"result": {"name": "Sage Ventures LLC", "logoUrl": None}})
    assert _name("bamboohr", body) == "Sage Ventures"
    assert _name("bamboohr", "<html>not json</html>") == ""
    assert (DEFAULT_RESOLVERS["bamboohr"].url_for("sage", "")
            == "https://sage.bamboohr.com/careers/company-info")


def test_personio_meta_reads_in_either_attribute_order():
    reversed_order = '<meta content="Pegador - Jobs" property="og:title">'
    assert _name("personio", reversed_order) == "Pegador"
    assert _name("personio", '<meta property="og:title" content="Pegador Jobs">') == "Pegador"


def test_icims_url_comes_from_a_posting_the_tenant_served():
    resolver = DEFAULT_RESOLVERS["icims"]
    sample = "https://careers-commonspirit.icims.com/jobs/12345/rn/job"
    assert resolver.url_for("commonspirit", sample) == (
        "https://careers-commonspirit.icims.com/jobs/intro")
    assert resolver.url_for("commonspirit", "") == ""
    assert _name("icims", "<title>Working at CommonSpirit Health</title>") == "CommonSpirit Health"


# A UKG board page as served (2026-10-19), cut to what the resolver reads: the
# brand anchor, the browser-support images that follow it (whose alts are no
# name) and the board model the page's script binds its heading to, after the
# feature settings whose "Name"s come first on every page saved.
_UKG_POSTING = ("https://recruiting2.ultipro.com/AAG1000AAGD/JobBoard/"
                "3547e0e8-d71c-428b-82bc-92095b904467/OpportunityDetail?opportunityId=x1")


def _ukg_page(brand: str | None, board: str = "Career Opportunities") -> str:
    logo = ('<img class="small-logo logo" src="/AAG1000AAGD/JobBoard/3547e0e8/Styles/'
            f'GetSmallHeaderLogo?brandId=5a4d" alt="{brand}" />') if brand is not None else " "
    return ('<html><head><title></title></head><body><header role="banner"><nav class="navbar">'
            '<div class="navbar-header"><a target="_blank" href="https://www.aagard.com/" '
            f'class="navbar-brand">\n    {logo}</a></div></nav></header>'
            '<img src="firefox.png" alt="Firefox logo" /><img src="chrome.png" alt="Chrome logo" />'
            '<script>var vm = new Opportunities({ featureSettings: [{"Name":"Recruitment.Interviews"},'
            ' {"Name":"Recruitment.Offers"}], jobBoard: {"Id":"3547e0e8-d71c-428b-82bc-'
            '92095b904467","BrandId":"5a4dde32","Name":"' + board + '","AllowInternal":false} });'
            '</script></body></html>')


def test_ukg_url_is_the_board_a_posting_came_from():
    resolver = DEFAULT_RESOLVERS["ukg"]
    assert resolver.url_for("AAG1000AAGD", _UKG_POSTING) == (
        "https://recruiting2.ultipro.com/AAG1000AAGD/JobBoard/3547e0e8-d71c-428b-82bc-92095b904467/")
    assert resolver.url_for("AAG1000AAGD", "") == ""
    assert resolver.url_for("AAG1000AAGD", "https://evil.test/AAG1000AAGD/JobBoard/"
                                           "3547e0e8-d71c-428b-82bc-92095b904467/") == ""


@pytest.mark.parametrize("brand, board, expected", [
    ("The Aagard Group", "Career Opportunities", "The Aagard Group"),
    ("Germaine&#x27;s Luau", "Career Opportunities", "Germaine's Luau"),
    # The brand record's own name, measured on live boards.
    ("CorVel Brand", "Career Opportunities", "CorVel"),
    ("Sight &amp; Sound Brand", "Career Opportunities", "Sight & Sound"),
    ("The Landings Golf &amp; Athletic Club Logo", "Careers", "The Landings Golf & Athletic Club"),
    ("Vancity (2.0)", "Career Opportunities", "Vancity"),
    ("Employbridge ", "Career Opportunities", "Employbridge"),
    # A record naming nothing falls through to the board's name...
    ("Main Template", "ms consultants Job Board", "ms consultants"),
    # ...which is usually careers talk, and then there is no name at all.
    ("Default Brand", "Career Opportunities", ""),
    ("Default Brand", "External Opportunities", ""),
])
def test_ukg_name_is_the_brand_logo_less_its_record_furniture(brand, board, expected):
    assert _name("ukg", _ukg_page(brand, board)) == expected


def test_a_ukg_board_without_a_logo_is_named_by_its_board_not_a_browser_icon():
    assert _name("ukg", _ukg_page(None, "ms consultants Job Board")) == "ms consultants"
    assert _name("ukg", _ukg_page(None)) == ""


def test_ukg_is_named_at_runtime_only_since_its_rows_are_keyed_by_tenant(tmp_path):
    from services.company_names.resolvers import SLUG_RESOLVERS
    assert "ukg" not in SLUG_RESOLVERS
    names = _store(tmp_path)
    calls: list[str] = []
    page = {DEFAULT_RESOLVERS["ukg"].url_for("", _UKG_POSTING): _ukg_page("CorVel Brand")}
    assert names.resolve_pending("ukg", {"AAG1000AAGD": _UKG_POSTING}, _fetch(page, calls)) == 1
    assert names.lookup("ukg", "AAG1000AAGD") == "CorVel"


# Head of actica.pinpointhq.com as served 2026-10-19, and of a tenant that left
# Pinpoint's default in place.
@pytest.mark.parametrize(("head", "expected"), [
    ('<title>Jobs at Actica Consulting | Actica Consulting Careers</title>'
     '<meta property="og:title" content="Careers at Actica Consulting">', "Actica Consulting"),
    ("<title>Jobs at Actica Consulting | Actica Consulting Careers</title>", "Actica Consulting"),
    ('<title>Careers at Pinpoint</title><meta property="og:title" content="Careers at Pinpoint">', ""),
])
def test_pinpoint_board_page_names_the_employer_not_the_vendor(head, expected):
    resolver = DEFAULT_RESOLVERS["pinpoint"]
    assert resolver.url_for("actica", "") == "https://actica.pinpointhq.com/"
    assert CompanyNameCleaner().clean(resolver.extract(head)) == expected


def test_pinpoint_is_named_from_its_slug_alone():
    from services.company_names.resolvers import SLUG_RESOLVERS, same_board
    assert SLUG_RESOLVERS["pinpoint"] is DEFAULT_RESOLVERS["pinpoint"]
    assert not same_board("https://actica.pinpointhq.com/", "https://www.pinpointhq.com/")


def test_page_title_decodes_entities():
    assert page_title("<title>AT&amp;T Careers</title>") == "AT&T Careers"
    assert page_title("<html></html>") == ""


# ── through the fan-out and onto the label ─────────────────────────────────

class _Resp:
    def __init__(self, status, body=""):
        self.status_code = status
        self.text = body
        self.content = body.encode()
        self.headers = {}
        self.url = ""

    def json(self):
        return json.loads(self.text)


@pytest.fixture
def fanout(tmp_path, monkeypatch):
    """The real scrape_ats_platform over a URL -> body map."""
    from services import ats_etags
    monkeypatch.setattr(ats_etags, "_DB_PATH", tmp_path / "etags.db")
    monkeypatch.setattr(A, "ATS_ARCHIVE_DEDUP_ENABLED", False)
    monkeypatch.setattr(A, "_enrich_rows", lambda rows, fetch: None)
    monkeypatch.setattr(A, "_is_dead", lambda platform, slug: False)
    monkeypatch.setattr(A, "_mark_dead", lambda platform, slug: None)
    monkeypatch.setattr(A, "_mark_alive", lambda platform, slug: None)
    requests = []

    def run(platform, slug, bodies):
        def get(url, headers=None, timeout=None, **kw):
            requests.append(url)
            return _Resp(200, bodies[url]) if url in bodies else _Resp(404)
        monkeypatch.setattr(A, "_http_get", get)
        A.reset_refusal_breaker(platform)
        return A.scrape_ats_platform(platform, "", "", 0, company_slugs=[slug],
                                     max_seconds=30)

    run.requests = requests
    return run


def _greenhouse_board(company_name):
    return json.dumps({"jobs": [{
        "id": 1, "title": "Field Clinical Engineer", "company_name": company_name,
        "absolute_url": "https://boards.greenhouse.io/inspiremedicalsystems/jobs/1",
        "content": "Support implants", "location": {"name": "Toronto, ON"},
        "first_published": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }]})


_GH_URL = "https://boards-api.greenhouse.io/v1/boards/inspiremedicalsystems/jobs?content=true"


def test_a_feed_that_names_the_employer_labels_the_row_with_no_extra_request(fanout):
    rows = fanout("greenhouse", "inspiremedicalsystems",
                  {_GH_URL: _greenhouse_board("Inspire Medical Systems Inc.")})
    assert [r["company"] for r in rows] == ["inspiremedicalsystems"]
    assert rows[0]["company_name"] == "Inspire Medical Systems"
    assert fanout.requests == [_GH_URL]

    from services import job_service as J
    item = J.shape_job_item(rows[0], "greenhouse")
    assert item["site_label"] == "Greenhouse/Inspire Medical Systems"
    assert item["company_name"] == "Inspire Medical Systems"


def test_an_archived_row_without_the_name_takes_the_recorded_one(fanout):
    """Rows archived before this change, or streamed before the name was
    known, carry only the slug; the label looks the tenant up instead."""
    fanout("greenhouse", "inspiremedicalsystems",
           {_GH_URL: _greenhouse_board("Inspire Medical Systems Inc.")})
    from services import job_service as J
    old_row = {"title": "Field Clinical Engineer", "company": "inspiremedicalsystems",
               "_source_site": "greenhouse", "location": "Toronto, ON",
               "job_url": "https://boards.greenhouse.io/inspiremedicalsystems/jobs/1"}
    assert J.shape_job_item(old_row, "greenhouse")["site_label"] == (
        "Greenhouse/Inspire Medical Systems")


def test_the_names_survive_a_restart(fanout, tmp_path):
    fanout("greenhouse", "inspiremedicalsystems",
           {_GH_URL: _greenhouse_board("Inspire Medical Systems Inc.")})
    path = tmp_path / "company_names.json"
    assert json.loads(path.read_text(encoding="utf-8"))[
        "greenhouse:inspiremedicalsystems"]["name"] == "Inspire Medical Systems"
    N.use_company_names(CompanyNames(path))
    assert N.company_names().lookup("greenhouse", "inspiremedicalsystems") == (
        "Inspire Medical Systems")


def test_a_lever_board_is_named_from_its_page_once(fanout):
    api = "https://api.lever.co/v0/postings/acme"
    page = "https://jobs.lever.co/acme"
    posting = [{"id": "1", "text": "Analyst", "hostedUrl": "https://jobs.lever.co/acme/1",
                "categories": {"location": "Toronto"},
                "createdAt": int(time.time() * 1000), "descriptionPlain": "x"}]
    bodies = {api: json.dumps(posting), page: "<title>Acme Robotics</title>"}
    rows = fanout("lever", "acme", bodies)
    assert len(rows) == 1
    assert fanout.requests.count(page) == 1
    rows = fanout("lever", "acme", bodies)
    assert fanout.requests.count(page) == 1
    assert rows[0]["company_name"] == "Acme Robotics"


def test_a_name_page_that_redirected_to_the_vendor_names_nobody(monkeypatch):
    """Requests follows the redirect, so the 200 is the vendor's own page."""
    page = "https://jobs.jobvite.com/nexcess"
    vendor = _Resp(200, "<title>Job Seeker FAQs and Support | Jobvite</title>")
    vendor.url = "https://www.jobvite.com/support/job-seeker-support/?invalid=1"
    monkeypatch.setattr(A, "_http_get", lambda url, **kw: vendor)
    assert A._fetch_name_page(page) is None

    vendor.url = page
    assert A._fetch_name_page(page) == vendor.text


def test_an_eu_lever_tenant_is_named_from_its_own_region():
    resolver = DEFAULT_RESOLVERS["lever"]
    assert resolver.url_for("amo", "https://jobs.eu.lever.co/amo/123") == (
        "https://jobs.eu.lever.co/amo")
    assert resolver.url_for("amo", "") == "https://jobs.lever.co/amo"
    assert resolver.url_for("amo", "https://amo.example/careers/1") == (
        "https://jobs.lever.co/amo")


def test_workday_detail_names_the_hiring_organization(monkeypatch):
    body = {"jobPostingInfo": {"startDate": "2026-10-01", "jobDescription": "<p>Care</p>"},
            "hiringOrganization": {"name": "Riverside Health System", "url": ""}}
    monkeypatch.setattr(A, "_http_get", lambda url, **kw: _Resp(200, json.dumps(body)))
    detail = A._fetch_workday_detail("https://rivhs.wd5.myworkdayjobs.com/x", {})
    assert detail["company_name"] == "Riverside Health System"

    monkeypatch.setattr(A, "_http_get", lambda url, **kw: _Resp(200, json.dumps(
        {"jobPostingInfo": body["jobPostingInfo"]})))
    assert A._fetch_workday_detail("https://rivhs.wd5.myworkdayjobs.com/x", {})[
        "company_name"] == ""


def test_name_rows_never_costs_the_rows(monkeypatch):
    class _Broken:
        def record(self, *a):
            raise OSError("disk gone")
        lookup = can_resolve = record

    monkeypatch.setattr(A, "company_names", lambda: _Broken())
    rows = [{"company": "acme", "company_name": "Acme", "title": "T"}]
    A._name_rows("greenhouse", rows, {})
    assert rows[0]["title"] == "T"


# ── the display ────────────────────────────────────────────────────────────

def test_an_old_paylocity_row_shows_its_cleaned_page_title():
    """Paylocity rows have always carried ModuleTitle as the company."""
    from services import job_service as J
    row = {"title": "Caregiver", "company": "Carelink Career Page",
           "_source_site": "paylocity", "location": "Austin, TX",
           "job_url": "https://recruiting.paylocity.com/recruiting/jobs/Details/1"}
    assert J.shape_job_item(row, "paylocity")["site_label"] == "Paylocity/Carelink"


def test_a_camel_case_slug_is_not_taken_for_a_name():
    from services import job_service as J
    assert J._ats_employer("greenhouse", "BoschGroup") == ""
    assert J._ats_employer("paylocity", "Amwaste Careers") == "Amwaste"


def test_a_non_ats_row_never_reads_the_store():
    from services import job_service as J
    N.company_names().record("linkedin", "Acme", "Something Else")
    assert J._ats_employer("linkedin", "Acme", "Something Else") == ""


def test_the_match_report_shows_the_employer_too():
    from services.job_match import _normalize_record
    record = {"title": "Field Clinical Engineer", "company": "inspiremedicalsystems",
              "_source_site": "greenhouse", "company_name": "Inspire Medical Systems Inc.",
              "job_url": "https://boards.greenhouse.io/inspiremedicalsystems/jobs/1"}
    assert _normalize_record(record).company == "Inspire Medical Systems"
