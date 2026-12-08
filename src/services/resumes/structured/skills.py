"""The Skills section against a posting: skill families, JD-tool injection,
semantic relevance, the deterministic rewrite, and the reconcile pass that
keeps skills and bullets consistent.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from .catalog import MIN_ENTRY_DEPTH
from .jd_tools import _CURATED_LOWER, names_a_skill
from .bullet_text import _matches_skill_anchor, _whole_token_search


#: An acronym carrying no case information — the shape a real tool (SCADA, PLC)
#: and a country (USA, NSW) share, which is why shape alone cannot separate them.
#: Digits and the punctuation real names use are allowed so CI/CD, TCP/IP, AD&D
#: and ISO9001 are all tested as single tokens.
_BARE_ACRONYM = re.compile(r"[A-Z][A-Z0-9./&+-]{1,7}")


# Skill-line category of a known term; anything unlisted is a generic tool.
_SKILL_CATEGORY_MAP = {
    "tools": {"servicenow", "jira", "zendesk", "salesforce", "splunk", "datadog",
              "grafana", "prometheus", "nagios", "sccm", "intune", "jamf", "autopilot",
              "exchange", "sharepoint", "active directory", "group policy", "wsus",
              "new relic", "pagerduty", "confluence", "notion", "asana", "trello",
              "figma", "sketch", "photoshop", "illustrator", "blender", "maya",
              "autocad", "solidworks", "matlab", "labview", "jmeter", "postman",
              "swagger", "storybook", "microsoft suite", "google suite", "google workspace",
              "office 365", "microsoft 365", "microsoft teams"},
    "frameworks": {"spring", "spring boot", ".net", "asp.net", "django", "rails",
                   "laravel", "express", "nest.js", "next.js", "nuxt", "vue", "angular",
                   "svelte", "flutter", "react native", "xamarin", "ionic",
                   "pytorch", "keras", "opencv", "nltk", "spacy"},
    "platforms": {"aws", "azure", "gcp", "google cloud", "heroku", "digitalocean",
                  "kubernetes", "docker compose", "vmware", "hyper-v", "proxmox",
                  "supabase", "firebase", "vercel", "netlify", "github", "gitlab",
                  "bitbucket"},
    "languages": {"kotlin", "swift", "go", "golang", "rust", "scala", "r", "julia",
                  "perl", "ruby", "php", "lua", "elixir", "haskell", "powershell",
                  "bash"},
}


_SKILL_CATEGORY_FOR = {term: cat for cat, terms in _SKILL_CATEGORY_MAP.items() for term in terms}


# Functional families, for deciding whether a skill the LISTING asks for is
# adjacent to something the CANDIDATE already has. Separate from
# _SKILL_CATEGORY_MAP above, which answers a different question (which Skills
# LINE an item belongs on, e.g. "Languages" vs "Tools").
#
# The rule this serves: aggressive mode may add a skill only when the candidate
# already owns something in the same family — PostgreSQL/SQLite owner offered
# MySQL is a defensible substitution; a candidate with no quality-audit or
# regulated-manufacturing history anywhere is not "adjacent" to IATF 16949.
# Measured 2026-09-16 on freshly harvested Discord listings: aggressive builds
# put "IATF 16949, ISO 9001, FMEA, SPC" and "GMP, GxP, CAPAs" on a computer
# engineering student's resume — three or four acronyms asserting an entire
# licensed discipline at once.
#
# Deliberately spans non-software fields: this bot tailors nursing, legal,
# mechanical and teaching resumes too, and a software-only taxonomy would fail
# closed on all of them and block every legitimate addition.
_SKILL_FAMILIES = {
    "languages": {
        "python", "java", "javascript", "typescript", "c", "c++", "c#", "go",
        "golang", "rust", "kotlin", "swift", "scala", "ruby", "php", "perl",
        "r", "julia", "matlab", "bash", "powershell", "sql", "fortran",
        "cobol", "lua",
    },

    "databases": {
        "postgresql", "postgres", "mysql", "sqlite", "oracle", "sql server",
        "mssql", "mongodb", "redis", "cassandra", "dynamodb", "snowflake",
        "bigquery", "redshift", "mariadb", "neo4j", "elasticsearch", "supabase",
    },
    "cloud": {
        "aws", "azure", "gcp", "google cloud", "heroku", "digitalocean",
        "cloudformation", "terraform", "lambda", "ec2", "s3", "vnet",
    },
    "containers_ci": {
        "docker", "kubernetes", "jenkins", "ci/cd", "github actions", "gitlab ci",
        "circleci", "travis", "ansible", "puppet", "helm", "argo", "devops",
    },
    "testing": {
        "pytest", "playwright", "selenium", "cypress", "junit", "jest", "mocha",
        "testng", "jmeter", "loadrunner", "postman", "soapui", "cucumber",
        "unit testing", "integration testing", "test automation",
        "end-to-end testing", "api testing", "regression testing", "rest assured",
        "bdd", "tdd",
    },
    "ml": {
        "tensorflow", "pytorch", "keras", "scikit-learn", "sklearn", "pandas",
        "numpy", "scipy", "opencv", "nltk", "spacy", "hugging face",
        "machine learning", "deep learning", "llm", "llms", "nlp",
    },
    "frontend": {
        "react", "angular", "vue", "svelte", "next.js", "nuxt", "html", "css",
        "sass", "tailwind", "bootstrap", "jquery", "webpack", "vite",
    },
    "backend_web": {
        "node.js", "express", "django", "flask", "fastapi", "spring",
        "spring boot", "rails", "laravel", ".net", "asp.net", "graphql",
        "rest", "restful", "restful apis", "grpc",
    },
    "cad": {
        "solidworks", "autocad", "fusion360", "onshape", "catia", "siemens nx",
        "creo", "inventor", "revit", "sketchup", "freecad", "cad",
    },
    "eda_hardware": {
        "altium", "kicad", "eagle", "quartus", "quartus ii", "vivado",
        "multisim", "ltspice", "cadence", "synopsys", "modelsim", "pspice",
        "fpga", "pcb", "stm32", "arduino", "raspberry pi", "mplab", "esp32",
        "hcs12", "uart", "spi", "i2c", "can bus", "rtos", "freertos",
        "embedded c",
        # Hardware description languages and assembly describe circuits and
        # processors, not software: Verilog on a Java QA posting is a
        # discipline switch, not a neighbour of Java.
        "vhdl", "verilog", "systemverilog", "assembly",
    },
    "lab_instruments": {
        "oscilloscope", "logic analyzer", "multimeter", "spectrum analyzer",
        "function generator", "power supply", "soldering", "labview",
        "thermal desktop", "abaqus", "ls-dyna", "star-ccm+", "ansys", "comsol",
        "simulink", "cfd", "fea", "finite element analysis",
    },
    "manufacturing_quality": {
        "iso 9001", "iso9001", "iatf 16949", "iatf16949", "fmea", "spc",
        "apqp", "ppap", "msa", "six sigma", "lean manufacturing", "lean",
        "kaizen", "qms", "8d", "root cause analysis", "gd&t", "as9100",
        "quality management", "iso 13485",
        # The methods a continuous-improvement posting asks for are its tools
        # (GE Vernova: "5S, Analyses des flux, Projets Kaizen", KPI follow-up).
        # Names, not process language: "continuous improvement" bolded on a
        # live ABB trial read as prose (it stays a role cue below).
        "5s", "value stream mapping", "poka-yoke",
    },
    "pharma_regulatory": {
        "gmp", "cgmp", "gxp", "glp", "capa", "capas", "21 cfr part 11",
        "fda", "iso 14971", "validation protocols", "deviation management",
        "pharmacovigilance",
    },
    "clinical": {
        "epic", "cerner", "meditech", "pacs", "emr", "ehr", "phlebotomy",
        "bls", "acls", "patient care", "triage", "medication administration",
    },
    "accounting_finance": {
        "quickbooks", "xero", "sap", "netsuite", "oracle financials",
        "gaap", "ifrs", "sox", "accounts payable", "accounts receivable",
        "financial modelling", "financial modeling",
    },
    "legal": {
        "westlaw", "lexisnexis", "clio", "contract review", "due diligence",
        "litigation support", "legal research",
    },
    "education": {
        "lesson planning", "curriculum development", "classroom management",
        "differentiated instruction", "iep", "assessment design", "tutoring",
    },
    "office_collab": {
        "microsoft office", "ms office", "microsoft suite",
        "powerpoint", "word", "outlook", "google workspace", "sharepoint",
        "jira", "confluence", "asana", "trello", "notion", "slack",
        "microsoft teams",
    },
    # Analysis and reporting tools: what "comfort with data and spreadsheets"
    # or "follow the performance indicators" asks for, unlike Outlook or Slack.
    "analytics_bi": {
        "excel", "power bi", "tableau", "looker", "google sheets",
        "kpi", "kpis",
    },
    "version_control": {
        "git", "github", "gitlab", "bitbucket", "svn", "mercurial",
    },
}


_SKILL_FAMILY_FOR = {
    term: family for family, terms in _SKILL_FAMILIES.items() for term in terms
}


# Families a posting asks for without naming a tool: a "data scientist"
# posting whose text is only benefits still wants the ML stack, and a QA
# posting wants test tooling. Matched whole-token, case-insensitive, against
# the title and description; each cue implies every family it lists, and the
# single terms after it. See _DATA_WORK_BULLET for the data-work cue.
_DATA_WORK_CUES = ("spreadsheets", "spreadsheet", "performance data", "data analysis",
                   "analyzing data", "analyse data", "analyze data", "working with data")
#
# single terms after it (a data scientist wants Python and SQL, not every
# language: C++ on a data-scientist posting is not what it asks for).
_FAMILY_ROLE_CUES: tuple[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]], ...] = (
    (("data scientist", "data science", "machine learning", "ml engineer",
      "artificial intelligence", "deep learning", "data analyst", "data analytics"),
     ("ml", "databases", "analytics_bi"),
     ("python", "r", "sql", "julia", "matlab", "scala")),
    (("software engineer", "software developer", "software engineering",
      "software development", "programmer", "full stack", "full-stack"),
     ("languages", "backend_web", "frontend", "databases", "version_control"), ()),
    (("backend", "back-end", "back end"), ("languages", "backend_web", "databases"), ()),
    (("frontend", "front-end", "front end", "web developer"), ("languages", "frontend"), ()),
    (("qa", "quality assurance", "test automation", "automation testing",
      "automated testing", "test developer", "sdet", "software testing"),
     ("testing", "languages"), ()),
    (("devops", "site reliability", "sre", "cloud engineer", "platform engineer",
      "infrastructure engineer", "infrastructure engineering", "saas"),
     ("cloud", "containers_ci", "version_control"),
     ("python", "go", "golang", "bash", "powershell")),
    # Not bare "embedded" or "digital design": "embedded within the business
    # teams" and a graphic designer's "digital design" ask for no hardware.
    (("embedded systems", "embedded software", "embedded engineer", "embedded developer",
      "embedded firmware", "embedded linux", "firmware", "fpga", "hardware engineer",
      "electrical engineer", "electronics", "asic", "digital logic", "rtl"),
     ("eda_hardware", "lab_instruments"), ()),
    (("mechanical engineer", "mechanical design", "design engineer", "mechanical engineering",
      "conception mécanique", "génie mécanique", "3d modelling", "3d modeling",
      "modélisation 3d"),
     ("cad", "lab_instruments"), ()),
    # Continuous improvement and production engineering: the methods, and the
    # reporting tools that track their indicators.
    (("continuous improvement", "amélioration continue", "process improvement",
      "production engineering", "industrial engineer", "industrial engineering"),
     ("manufacturing_quality", "analytics_bi"), ()),
    (("indicateurs de performance", "indicateurs de performances"), ("analytics_bi",), ()),
    # A non-software role that wants someone comfortable with data
    # ("spreadsheets", "performance data"): the reporting tools always, and
    # the data languages only on a bullet about data work (_DATA_WORK_*).
    (_DATA_WORK_CUES, ("analytics_bi",), ()),
    (("teacher", "tutor", "tutoring", "instructor", "educator", "teaching"), ("education",), ()),
    (("nurse", "nursing", "clinical", "patient"), ("clinical",), ()),
    (("accountant", "accounting", "bookkeeper", "financial analyst"),
     ("accounting_finance", "analytics_bi"), ()),
    (("paralegal", "legal assistant", "law clerk"), ("legal",), ()),
)


# Skill names that are also ordinary words or letters ("the rest of", "go
# live", "grade C", "excel at"). A posting names one of these only when it is
# written as the name (Go, REST, C) and not merely capitalised by a sentence.
_WORDLIKE_SKILLS = frozenset({
    "c", "r", "go", "rest", "spring", "express", "word", "lean", "epic",
    "lambda", "excel", "argo", "helm", "puppet", "slack", "notion", "triage",
    "eagle", "inventor", "creo", "cad", "msa", "spc", "power supply",
})
_CURRENCY_CODES = frozenset({"cad"})
# Names whose ordinary sense is written in lower case mid-sentence ("real-time
# angular measurement" bolded as \textbf{Angular} on a .NET posting,
# wa_live 007; "react to", "a glass flask"). Any capitalised form is the name,
# a sentence start included, since "React, Vue" often opens a requirement line.
_LOWERCASE_WORD_SKILLS = frozenset({
    "angular", "react", "swift", "rust", "ruby", "jest", "mocha", "flask",
})


def posting_names_skill(text: str, term: str) -> bool:
    """Whether `text` names the skill `term` (whole token; word-like names
    only in their written-as-a-name form, not at a sentence start)."""
    if term in _LOWERCASE_WORD_SKILLS:
        return any(
            re.search(rf"(?<![^\W_]){re.escape(form)}(?![^\W_])", text or "")
            for form in (term.title(), term.upper())
        )
    if term not in _WORDLIKE_SKILLS:
        return _whole_token_search(text or "", term) is not None
    forms = {term.upper(), term.title(), term[:1].upper() + term[1:]} - {term}
    for form in forms:
        # Accented letters and U+FFFD (a mis-decoded one) are letters too:
        # French "Résolution" read as "R\ufffdsolution" named R, and with it
        # every programming language (GE Vernova, 2026-11-19). "R&D" is not R.
        for match in re.finditer(
            rf"(?<![^\W_]|[.+#\ufffd]){re.escape(form)}(?![^\W_]|[+#&'\ufffd])", text or ""
        ):
            before = (text or "")[: match.start()].rstrip()
            after = (text or "")[match.end():].lstrip()
            if term in _CURRENCY_CODES and (before[-1:].isdigit() or after[:1].isdigit()):
                continue  # "100000 CAD Gross per year" is money, not CAD software
            if len(term) > 1 and form == term.upper():
                return True  # REST, CAD, SPC: capitals are the name, wherever they sit
            if before and before[-1] not in ".!?:\n*•-":
                return True
    return False


def posting_skill_families(jd_text: str, keywords=()) -> set[str]:
    """Families the posting names a skill in, or asks for by role."""
    families: set[str] = set()
    sources = [jd_text or "", *(str(k) for k in keywords or ())]
    for term, family in _SKILL_FAMILY_FOR.items():
        if family not in families and any(posting_names_skill(src, term) for src in sources):
            families.add(family)
    for cues, cued, _terms in _FAMILY_ROLE_CUES:
        if any(_whole_token_search(jd_text or "", cue) for cue in cues):
            families.update(cued)
    return families


_DATA_WORK_TERMS = ("sql", "python", "pandas", "numpy", "matlab", "r")
# A bullet about data work: Python "for site and market data analysis" on a
# renewable-energy posting, not Python "and Flask microservices".
_DATA_WORK_BULLET = re.compile(
    r"\b(analy[sz]\w*|records|metrics|quer(?:y|ies)|dashboards?|spreadsheets?|"
    r"statistic\w*|datasets?|forecast\w*|estimates?)\b", re.IGNORECASE)


def posting_cued_terms(jd_text: str, bullet: str = "") -> set[str]:
    """Single skills the posting asks for by role, outside its cued families
    ("data scientist" -> Python, SQL; not C++). A role that only wants comfort
    with data adds the data languages when `bullet` is about data work."""
    terms: set[str] = set()
    for cues, _families, cued in _FAMILY_ROLE_CUES:
        if cued and any(_whole_token_search(jd_text or "", cue) for cue in cues):
            terms.update(cued)
    if _DATA_WORK_BULLET.search(bullet or "") and any(
            _whole_token_search(jd_text or "", cue) for cue in _DATA_WORK_CUES):
        terms.update(_DATA_WORK_TERMS)
    return terms


def skill_family(term: str) -> str | None:
    """Functional family of a skill name, or None when it is not recognised."""
    core = re.sub(r"\(.*?\)", " ", str(term or "")).strip().strip(".,;:()[]{}'\"").lower()
    core = re.sub(r"\s+", " ", core)
    if not core:
        return None
    if core in _SKILL_FAMILY_FOR:
        return _SKILL_FAMILY_FOR[core]
    # "ISO 9001:2015", "Python 3", "C / C++": judge on the recognisable head.
    # The colon split runs FIRST — stripping trailing digits from
    # "iso 9001:2015" eats the 9001 too and leaves a bare "iso".
    for candidate in (
        core.split(":")[0].strip(),
        core.rstrip("0123456789.: ").strip(),
        core.split("/")[0].strip(),
    ):
        if candidate and candidate in _SKILL_FAMILY_FOR:
            return _SKILL_FAMILY_FOR[candidate]
    return None


def skill_is_adjacent(term: str, owned_terms) -> bool:
    """Whether `term` sits in a family the candidate already has something in.

    Fails CLOSED: a term whose family is unrecognised is NOT adjacent. A
    guardrail that waves through everything it does not recognise is not a
    guardrail, and the cost of failing closed is a missed keyword rather than
    a claim the candidate cannot defend in an interview.
    """
    family = skill_family(term)
    if family is None:
        return False
    return any(skill_family(owned) == family for owned in owned_terms)


MAX_INJECTED_SKILLS = 4


# A tagger term at or above this confidence passes the bare-acronym gate
# without being curated: 86% of such uncurated acronyms were real terms on 304
# held-out postings, against 77% at any confidence (scripts/posting_terms_e2e.py).
TAGGED_ACRONYM_CONFIDENCE = 0.8


def _skills_line_admits(term: str) -> bool:
    """Whether a JD term may be asserted flat on the Skills line (see _inject_jd_tools_into_skills).

    Tagger METHOD terms ("root cause analysis", "PCB design") stay in bullets:
    adding them to the Skills candidates took their precision from 85% to 76%.
    """
    kind = getattr(term, "kind", None)
    if kind == "METHOD":
        return False
    if not _BARE_ACRONYM.fullmatch(term) or term.lower() in _CURATED_LOWER:
        return True
    return kind is not None and getattr(term, "confidence", 0.0) >= TAGGED_ACRONYM_CONFIDENCE


def _latex_skill_term(term: str) -> str:
    """A JD term is posting plain text; on the Skills line it is LaTeX. The
    tagger reads names the curated list never held, and an unescaped "C#"
    failed the build on every engine (2026-10-14). Escaped ones stay as they are."""
    return re.sub(r"(?<!\\)([#%&$_])", r"\\\1", str(term))


def _label_takes_category(label_text: str, category: str) -> bool:
    """Whether a Skills line labelled `label_text` is the home for a category.
    "Design Tools" is a specialist line, not the generic tools bucket: school
    subjects and QA tools were filed under it (2026-09-15)."""
    return label_text.startswith(category) or label_text in category


def _is_generic_skill_line(line: str) -> bool:
    """Only a generic line takes uncategorised leftovers."""
    label = re.match(r"^\s*\\textbf\{([^}]*)\}", line)
    return label is not None and label.group(1).lower().startswith(("tools", "technolog", "other", "additional"))


def _inject_jd_tools_into_skills(
    tail: str, jd_tools: tuple[str, ...], skill_anchors: tuple[str, ...],
) -> str:
    """Add JD-extracted tools to the Skills section for ATS keyword coverage.

    Held to a STRICTER admission test than bullet injection, because the two
    ask different questions. A bullet says the candidate did something with a
    term, in a sentence a reader can weigh. A Skills line asserts the term flat,
    with no context, and it is the first thing an ATS parses — so a token that
    is not a tool reads as nonsense rather than as a stretch.

    `_extract_jd_tools` has two passes: curated names, then SHAPE. Pass 2 is
    what made the function field-neutral (nursing, legal, mechanical and
    teaching postings went from zero extracted terms to 5-10), and it is also
    what cannot tell SCADA from a country: a bare all-caps token has the same
    shape either way. Measured on a 74-listing aggressive run, 184 ungrounded
    acronyms reached the Skills lines against HEAD's 8 — **133 of them inserted
    here, not written by the model** — including `USA`, `LATAM`, `NSW`, `AUD`,
    `BAY` and `ET27` presented as tools.

    So bare ALL-CAPS acronyms are admitted here only when curated. Mixed-case
    shape names ("QuickBooks", "PowerSchool", "LexisNexis") still pass on shape,
    because their spelling genuinely is evidence. On that run the rule blocks
    164 of the 184 while keeping AWS, SOX, GDPR, CI/CD, TCP/IP, CNC, PLC, HFSS,
    CPR and PIPEDA.

    Pass 2 is untouched everywhere else: the prompt may still offer these terms
    for a bullet, where the model has to find them a plausible home.

    When the trained tagger produced the list, a bare acronym it is confident
    in passes too, since it read the sentence rather than the spelling; its
    METHOD terms stay out (_skills_line_admits).
    """
    if not jd_tools:
        return tail
    anchor_lower = {a.lower() for a in skill_anchors}
    tail_lower = tail.lower()
    listed = tuple(item.lower() for item in _collect_skills_items(tail))
    new_tools: list[str] = []
    for t in jd_tools:
        if (
            t.lower() not in anchor_lower
            and t.lower() not in tail_lower
            and not _skill_already_listed(t, listed + tuple(n.lower() for n in new_tools))
            and _skills_line_admits(t)
        ):
            new_tools.append(t)
    # Uncapped, one QA posting appended 16 terms to "Design Tools" (2026-09-15);
    # jd_tools lists its strongest terms first (the tagger: tools, then
    # standards, most-repeated first; the rules: curated names first), so the
    # cap keeps the strongest.
    new_tools = new_tools[:MAX_INJECTED_SKILLS]
    if not new_tools:
        return tail

    category_for = _SKILL_CATEGORY_FOR

    buckets: dict[str, list[str]] = {}
    for tool in new_tools:
        cat = category_for.get(tool.lower(), "tools")
        buckets.setdefault(cat, []).append(_latex_skill_term(tool))

    out_lines: list[str] = []
    in_skills = False
    for line in tail.splitlines():
        if line.strip().startswith("\\section*"):
            in_skills = "skills" in line.lower()
        if in_skills:
            label_match = re.match(r"^(\\textbf\{([^}]*)\})\s*(.+)$", line.rstrip().rstrip("\\").rstrip())
            if label_match:
                label_text = label_match.group(2).lower().rstrip(":")
                for cat, tools in list(buckets.items()):
                    if _label_takes_category(label_text, cat):
                        has_break = line.rstrip().endswith("\\\\")
                        core = line.rstrip()
                        if has_break:
                            core = core[:-2].rstrip()
                        core += ", " + ", ".join(tools)
                        if has_break:
                            core += " \\\\"
                        line = core
                        del buckets[cat]
                        break
        out_lines.append(line)

    if buckets:
        remaining = []
        for tools in buckets.values():
            remaining.extend(tools)
        in_skills_fb = False
        last_skills_idx = -1
        for i, ln in enumerate(out_lines):
            if ln.strip().startswith("\\section*"):
                in_skills_fb = "skills" in ln.lower()
            if in_skills_fb and ln.rstrip().endswith("\\\\") and _is_generic_skill_line(ln):
                last_skills_idx = i
        if last_skills_idx >= 0:
            stripped = out_lines[last_skills_idx].rstrip()
            core = stripped[:-2].rstrip()
            out_lines[last_skills_idx] = core + ", " + ", ".join(remaining) + " \\\\"

    return "\n".join(out_lines)


def skills_line_cap(item_count: int, max_items: int, generosity: int = 100) -> int:
    """Effective item cap for ONE Skills line, or 0 for "no cap".

    The single place the two skills limits are combined, shared by every path
    that trims a skills line (deterministic reorder, strong-aggressive
    rewrite, LLM-rewrite overlay) so they cannot drift apart and strip
    differently for the same profile.

    `max_items` is the absolute per-line cap (0 = unlimited, legacy default);
    `generosity` is the percentage of the line's OWN length to keep. Both are
    honoured when both are set and the stricter one wins. The percentage
    floors at one item so no line can be emptied outright, and 100 with no
    absolute cap reproduces the pre-existing reorder-only behaviour exactly.
    """
    caps = [cap for cap in (max_items,) if cap > 0]
    if generosity < 100 and item_count > 0:
        caps.append(max(1, (item_count * generosity) // 100))
    return min(caps) if caps else 0


# Ranking tiers 0-2 are the ones backed by real evidence: the listing names
# the course's subject, the course shares a resume entry with something the
# listing named, or the posting's own prose matches it. Tier 3 is the loose
# shared-significant-word tier the ranking comments already call "the last
# resort before canonical filler" — it is what put circuits coursework on
# backend postings via the word "systems", so it does not count as relevant
# for sizing even though it still orders the survivors.
_COURSE_RELEVANT_TIER = 2


def _course_line_length(
    items: list[str],
    rank: Callable[[str], tuple[int, int]],
    bounds: tuple[int, int],
) -> int:
    """How many courses to keep: as many as genuinely fit THIS listing.

    A coursework line is prose, not an ATS keyword surface, so a fixed count
    is the wrong instrument — it shows eight courses whether the posting has
    eight worth showing or two. This sizes the line off the ranking that
    already ordered it: every course at `_COURSE_RELEVANT_TIER` or better is
    kept, and the count therefore moves with the listing.

    `bounds` are a floor and ceiling, not a target. The floor keeps a
    near-miss posting from rendering a one-course line (the section still has
    to look like a resume); the ceiling stops a broad software listing, where
    most of a CE course list legitimately matches, from spending half the page
    on coursework. A line shorter than the floor is returned whole rather than
    padded with items it does not have.
    """
    low, high = bounds
    relevant = sum(1 for item in items if rank(item)[0] <= _COURSE_RELEVANT_TIER)
    return max(1, min(len(items), high, max(low, relevant)))


# Matryoshka dimension used to rank Skills-line items against the job
# description. Skill strings are short (1-3 tokens), so this is a coarse
# "is this even in the neighborhood" signal, not fine-grained retrieval --
# 128-d loses negligible ranking quality over 384-d for that use (checked
# empirically on the same nomic-embed-text-v1.5 model: pairwise orderings
# over a sample of owned-skill lists against several job descriptions were
# identical between 128-d and 384-d in every case tried) while embedding
# roughly 3x faster, and the whole pass has to stay cheap enough to run on
# every build in every mode, not just strong-aggressive.
_SKILLS_SEMANTIC_DIM = 128


# A skill's semantic score below this (cosine similarity, roughly [0,1] after
# the +1/2 shift -- see _semantic_skill_scores) is treated as "no signal",
# not "irrelevant": nomic-embed-text similarity for genuinely unrelated short
# strings rarely goes near 0, so treating low-but-nonzero scores as strong
# signal would rank noise. Items below this floor keep their lexical-only
# relevance instead of being promoted by a weak semantic score.
_SKILLS_SEMANTIC_FLOOR = 0.15


# Minimum coefficient of variation (stdev/mean) before the semantic tier is
# allowed to reorder anything. Measured on this host with nomic-embed-text-v1.5
# over real skill lists and JDs:
#
#   service-design JD, 3 items ........ 0.061   must not reorder
#   irrelevant JD, 8 items ............ 0.061   must not reorder
#   generic-admin JD, 8 items ......... 0.066   must not reorder
#   power-distribution JD, 3 items .... 0.087   must not reorder
#   web JD, 8 items ................... 0.154   must reorder
#   hardware JD, 8 items .............. 0.161   must reorder
#   web JD, 3 items ................... 0.196   must reorder
#
# The gap between 0.087 and 0.154 is the whole separation, so 0.12 sits in it.
# Item count does NOT drive this: eight items against an irrelevant posting
# score as flat (0.061) as three do.
_SKILLS_SEMANTIC_MIN_SPREAD = 0.12


# Default per-line keep fraction applied by render_structured_resume's own
# call into reorder_skills_for_keywords when a profile has not configured its
# own cap (max_skill_items_per_line=0, skills_generosity=100 -- the
# RenderConfig defaults). reorder_skills_for_keywords itself keeps its
# documented "cap 0 == no cap, reorder-only" contract for direct callers
# (tests rely on this); this constant only changes what the RENDER PIPELINE
# passes in when a profile hasn't opted into a cap of its own. Without some
# default cap here, a Skills line was reordered but never actually
# FILTERED -- everything still rendered, just reshuffled -- which is the root
# of the "Skills is byte-identical across every job" defect this exists to
# fix. 75 keeps three quarters of each line (drops at most a quarter by
# default); the floor inside reorder_skills_for_keywords (min 4 items / 60%
# of the line, whichever is smaller drop) still applies on top, so a short or
# generic JD can't collapse a category to 0-1 items.
_SKILLS_DEFAULT_FILTER_GENEROSITY = 75


def _semantic_relevance_threshold(scores: dict[str, float]) -> float:
    """Adaptive cutoff for "this owned skill is semantically relevant".

    A fixed absolute cosine cutoff does not work for short skill strings:
    measured over real profile skill lists against real job descriptions,
    nomic-embed-text similarity for two UNRELATED short tech terms (e.g.
    "React" against a hardware-only JD) still lands around 0.40-0.55, in the
    same range as genuinely related terms -- there is no single global score
    that cleanly separates them. What DOES separate them is each item's score
    relative to the rest of that candidate's own skill list against THIS job
    description, so the cutoff is computed per call: mean + 0.5 standard
    deviations of the scores actually produced, floored at
    _SKILLS_SEMANTIC_FLOOR so a near-uniform score distribution (e.g. a very
    short/generic JD) does not mark everything "relevant".
    """
    import statistics

    values = list(scores.values())
    if len(values) < 3:
        return _SKILLS_SEMANTIC_FLOOR
    mean = statistics.fmean(values)
    stdev = statistics.pstdev(values)
    if mean <= 0 or (stdev / mean) < _SKILLS_SEMANTIC_MIN_SPREAD:
        # No signal: the JD does not distinguish these items, so promoting
        # anything is noise. mean + 0.5*stdev is a RELATIVE cutoff and always
        # selects roughly the top third, however irrelevant the posting --
        # _SKILLS_SEMANTIC_FLOOR was meant to prevent that but at 0.15 never
        # binds, because unrelated short tech terms still score 0.40-0.55.
        # Refusing outright is the only thing that does.
        return max(values) + 1.0
    return max(_SKILLS_SEMANTIC_FLOOR, mean + 0.5 * stdev)


# Above this many candidate items, skip the semantic pass entirely (lexical
# tiers still run). Bounds the worst-case per-build cost: measured on this
# host, the engine's batch encode path runs ~800ms/item and never caches
# (see _semantic_skill_scores), so an unbounded item count could make a
# single build take tens of seconds. A Skills section this large is already
# past what any of the four category lines render meaningfully anyway.
_SKILLS_SEMANTIC_MAX_ITEMS = 40


def _semantic_skill_scores(items: list[str], jd_text: str) -> dict[str, float] | None:
    """Cosine-similarity score of each owned skill string against the JD text.

    Returns None (never raises) when the semantic engine, its weights, or
    numpy are unavailable, when jd_text is empty, or when there are more than
    _SKILLS_SEMANTIC_MAX_ITEMS candidates -- callers must fall back to pure
    lexical relevance in that case. This runs on hosts without the nomic
    model downloaded, and a resume build must never fail because this
    optional ranking pass could not run.

    Items are embedded ONE AT A TIME rather than as a single batch. Measured
    on this host (nomic-embed-text-v1.5 via the sentence-transformers
    fallback backend, no GPU): a batch call amortizes per-call overhead
    better on a COLD cache (~800ms/item vs ~2.4s/item sequential), but the
    engine's LRU only caches single-text calls, never batch ones. A
    candidate's owned skill strings are the same across every build for that
    profile, so encoding them one at a time means every build after the
    first (in this process's lifetime) hits the cache and pays ~0ms for
    those items -- only a never-before-seen item or the JD query itself
    (always a fresh single string, and also cached) costs real inference
    time. For a long-running bot process this wins heavily on steady-state
    latency at the cost of a slower first build per profile.
    """
    if not items or not jd_text.strip() or len(items) > _SKILLS_SEMANTIC_MAX_ITEMS:
        return None
    try:
        from services.semantic.engine import get_semantic_engine
        from services.semantic.prompts import TASK_SEARCH_DOC, TASK_SEARCH_QUERY

        engine = get_semantic_engine()
        query_vec = engine.encode(
            jd_text[:4000], dim=_SKILLS_SEMANTIC_DIM, task_type=TASK_SEARCH_QUERY
        )
        if query_vec is None:
            return None
        vecs = engine.encode(items, dim=_SKILLS_SEMANTIC_DIM, task_type=TASK_SEARCH_DOC)
        if vecs is None or len(vecs) != len(items):
            return None
        sims = vecs @ query_vec
        return {item: float(sim) for item, sim in zip(items, sims)}
    except Exception:
        # Missing weights, missing optional deps, OOM, whatever -- the
        # deterministic lexical path below still runs on its own.
        return None


def _rewrite_skills_for_jd(
    tail: str,
    jd_tools: tuple[str, ...],
    keywords: list[str],
    skill_anchors: tuple[str, ...],
    max_items: int = 0,
    generosity: int = 100,
    jd_text: str = "",
    min_item_fraction: float = 0.0,
    min_items_floor: int = 0,
) -> str:
    """Rewrite skills section to match JD keywords, reordering and (when a
    cap/generosity is set) filtering each line down to what is actually
    relevant to THIS listing.

    JD-relevant canonical items lead, JD tools are inserted into their
    categorical lines, and the remaining canonical items follow (previously
    they were silently dropped, leaving gutted lines like "Languages: C,
    SQL"). `max_items` caps each line with the normal-mode reorder's
    semantics: only unmatched trailing items are cut, matched/JD items always
    survive the cap. Relevance is lexical (whole-token matching, so a
    single-letter item like "C" can't ride substring noise) OR-ed with
    semantic similarity against `jd_text` when the local semantic engine is
    available (see _semantic_skill_scores) -- this is what lets an owned
    skill the JD never names verbatim (e.g. "Altium" against a posting that
    says "PCB layout") surface anyway. Every emitted item is still drawn only
    from what `tail` already lists (owned) plus the sanctioned jd_tools
    injection -- this function only reorders/filters, it never invents.

    `min_item_fraction`/`min_items_floor` set a stable minimum per line: at
    least `min_items_floor` items (or the whole line if it has fewer) are
    always kept, and at most `1 - min_item_fraction` of a line is ever
    dropped -- chosen so a short/generic JD can't collapse a category to 0-1
    items, which would read as a rendering bug rather than tailoring.
    """
    if not jd_tools and not keywords and not jd_text.strip():
        return tail

    semantic_scores = _semantic_skill_scores(_collect_skills_items(tail), jd_text)
    semantic_threshold = (
        _semantic_relevance_threshold(semantic_scores) if semantic_scores else _SKILLS_SEMANTIC_FLOOR
    )

    all_kw = {k.lower().strip() for k in keywords if k.strip()}
    all_kw.update(t.lower().strip() for t in jd_tools if t.strip())

    category_for = _SKILL_CATEGORY_FOR

    jd_by_cat: dict[str, list[str]] = {}
    for tool in jd_tools:
        cat = category_for.get(tool.lower(), "tools")
        jd_by_cat.setdefault(cat, []).append(_latex_skill_term(tool))

    # Seeded with every item the section ALREADY carries, on any line, so a JD
    # tool the profile lists under a different label is never injected a second
    # time. Per-line dedup alone could not see this: "pytest" is categorised
    # here as a tool but sits on the profile's Frameworks line, and a
    # strong-aggressive build rendered it in both places (found 2026-09-03).
    # Seeding `placed` also keeps such a tool out of the end-of-section
    # fallback append below, which is the other way a duplicate got in.
    placed: set[str] = {item.lower() for item in _collect_skills_items(tail)}
    # Listing tools added across the whole section; uncapped, strong mode put 15
    # of them in front of a "Design Tools" line (2026-09-15).
    placed_new: list[str] = []
    out_lines: list[str] = []
    in_skills = False
    for line in tail.splitlines():
        if line.strip().startswith("\\section*"):
            in_skills = "skills" in line.lower()
            out_lines.append(line)
            continue

        stripped = line.rstrip()
        has_break = stripped.endswith("\\\\")
        core = stripped[:-2].rstrip() if has_break else stripped
        label_match = re.match(r"^(\\textbf\{([^}]*)\})\s*(.+)$", core) if in_skills else None

        if label_match:
            label_full = label_match.group(1)
            label_text = label_match.group(2).lower().rstrip(":")
            items = _split_skill_items(label_match.group(3))

            line_cat = None
            for cat in _SKILL_CATEGORY_MAP:
                if _label_takes_category(label_text, cat):
                    line_cat = cat
                    break

            relevant: list[str] = []
            rest: list[str] = []
            seen_lower: set[str] = set()
            for item in items:
                il = item.lower()
                if il in seen_lower:
                    continue
                seen_lower.add(il)
                lexically_relevant = il in all_kw or any(
                    _whole_token_search(il, kw) or _whole_token_search(kw, il)
                    for kw in all_kw
                )
                semantic_score = semantic_scores.get(item) if semantic_scores else None
                if lexically_relevant or (
                    semantic_score is not None and semantic_score >= semantic_threshold
                ):
                    relevant.append(item)
                else:
                    rest.append(item)

            # Within each bucket, items with a stronger semantic score lead --
            # sort is stable, so items with no score (engine unavailable, or
            # this item scored below the floor) keep their original relative
            # order rather than being shuffled by a missing signal.
            if semantic_scores:
                relevant.sort(key=lambda i: -(semantic_scores.get(i) or 0.0))
                rest.sort(key=lambda i: -(semantic_scores.get(i) or 0.0))

            jd_added: list[str] = []
            if line_cat and line_cat in jd_by_cat:
                for tool in jd_by_cat[line_cat]:
                    tl = tool.lower()
                    if tl not in seen_lower and tl not in placed and len(placed_new) < MAX_INJECTED_SKILLS:
                        jd_added.append(tool)
                        placed_new.append(tool)
                        seen_lower.add(tl)
                    placed.add(tl)

            kept = relevant + jd_added
            # A coursework line has already been sized by relevance upstream
            # (`_course_line_length`, against the profile's own
            # `course_item_bounds`), so the generic item cap must not size it a
            # second time. Applying both trimmed a 3-course line the profile's
            # floor had just set to 2 -- the floor exists because a section
            # still has to look like a resume, and two courses under a
            # "Relevant Courses" heading does not.
            cap = 0 if "course" in label_text else skills_line_cap(
                len(items), max_items, generosity
            )
            if cap:
                # Opt-in stable minimum -- off by default (min_items_floor=0,
                # min_item_fraction=0.0), so a caller that asks for an exact
                # cap still gets exactly that. Floor is the larger of
                # min_items_floor and (1 - min_item_fraction) of the line,
                # capped at the line's own length -- a 3-item line is never
                # padded past what it actually has.
                if min_items_floor > 0 or min_item_fraction > 0:
                    floor = min(
                        len(items),
                        max(min_items_floor, round(len(items) * (1 - min_item_fraction))),
                    )
                    cap = max(cap, floor)
                kept += rest[: max(0, cap - len(kept))]
            else:
                kept += rest

            out_lines.append(f"{label_full} {', '.join(kept)}" + (" \\\\" if has_break else ""))
        else:
            out_lines.append(line)

    remaining = [
        t for cat_tools in jd_by_cat.values() for t in cat_tools
        if t.lower() not in placed
    ][: max(0, MAX_INJECTED_SKILLS - len(placed_new))]
    if remaining:
        in_skills_fb = False
        last_skills_idx = -1
        for i, ln in enumerate(out_lines):
            if ln.strip().startswith("\\section*"):
                in_skills_fb = "skills" in ln.lower()
            if in_skills_fb and ln.rstrip().endswith("\\\\") and _is_generic_skill_line(ln):
                last_skills_idx = i
        if last_skills_idx >= 0:
            s = out_lines[last_skills_idx].rstrip()
            out_lines[last_skills_idx] = s[:-2].rstrip() + ", " + ", ".join(remaining) + " \\\\"

    return "\n".join(out_lines)


def _filter_keywordless_bullets(
    ordered_keys: list[tuple[str, int]],
    resolved: dict[tuple[str, int], str],
    kept_indices: dict[str, list[int]],
    keywords: list[str],
    jd_tools: tuple[str, ...],
    tailored_flags: dict[tuple[str, int], bool] | None = None,
    min_visible: int = 0,
) -> list[str]:
    """Drop TAILORED bullets that contain zero JD keyword bolds.

    The "no keywords → scrapped" contract in the strong-aggressive prompt
    applies to the model's fabricated bullets only. Canonical fallbacks
    (validation rejects, audit blanks, missing slots) are exempt — truthful
    filler beats a bare page — and scrapping stops before the page would
    drop below `min_visible` bullets.

    Scrapping also stops at MIN_ENTRY_DEPTH per entry rather than at one. The
    page-level `min_visible` guard is not enough on its own: profiles set their
    own min_visible_bullets, and one that ships `min_visible_bullets: 1` gave
    this filter licence to strip every entry to a single bullet. That is how
    strong-aggressive bottomed out — 51% of its bullets carry no bold at all,
    so nearly every tailored bullet was scrappable, and builds landed at five
    entries with one bullet each (measured 2026-09-16: 19% of strong builds
    stubbed 2+ entries; plain and aggressive stubbed none). An entry below
    MIN_ENTRY_DEPTH reads as a stub whatever the contract says, so the same
    structural floor the page-fit trim honours applies here.
    """
    all_kw = {k.lower().strip() for k in keywords if k.strip()}
    all_kw.update(t.lower().strip() for t in jd_tools if t.strip())

    reasons: list[str] = []
    to_remove: list[tuple[str, int]] = []
    for key in ordered_keys:
        if tailored_flags is not None and not tailored_flags.get(key, False):
            continue
        bolds = re.findall(r"\\textbf\{([^}]+)\}", resolved[key])
        has_kw = any(
            b.lower().strip() in all_kw
            or any(kw in b.lower() or b.lower() in kw for kw in all_kw)
            for b in bolds
        )
        if not has_kw:
            to_remove.append(key)

    total = sum(len(v) for v in kept_indices.values())
    for entry_id, index in to_remove:
        if min_visible and total <= min_visible:
            break
        if (
            len(kept_indices.get(entry_id, [])) > MIN_ENTRY_DEPTH
            and index in kept_indices[entry_id]
        ):
            kept_indices[entry_id].remove(index)
            ordered_keys.remove((entry_id, index))
            if tailored_flags is not None:
                tailored_flags.pop((entry_id, index), None)
            reasons.append(f"{entry_id}[{index}]: no JD keywords bolded")
            total -= 1

    return reasons


def _skill_key(item: str) -> str:
    """Identity of a Skills item for equality comparisons.

    Punctuation and spacing are noise between two spellings of the SAME tool
    ("Node.js" / "node js" / "NodeJS"), so they are stripped, and a trailing
    "js" is dropped so the framework suffix cannot make one spelling look
    like a different skill. Deliberately does NOT collapse containment:
    "React" and "React Native" are different skills, and "Java" is not
    "JavaScript" — the containment cases that ARE legitimate go through
    _skill_item_backed instead.
    """
    key = re.sub(r"[^a-z0-9+#]", "", item.lower())
    if key.endswith("js") and len(key) > 4:
        key = key[:-2]
    return key


def _skill_item_backed(item: str, candidates: tuple[str, ...]) -> bool:
    """True when a Skills item is the same tool as one of `candidates`.

    Equality is on _skill_key, plus containment in EITHER direction at
    non-alphanumeric boundaries only — "PyTorch" backs the item "PyTorch
    Lightning" and vice versa, but "JavaScript" does not back "Java" and
    "SQL" does not back "MySQL". That boundary rule is the whole point of
    not reusing _matches_skill_anchor here: its bare `normalized in anchor`
    substring test both KEEPS unbacked items (a bullet bolding "JavaScript"
    silently justified a "Java" skills claim) and SUPPRESSES real additions
    (a bolded "JavaScript" counted as already present because the line said
    "Java").
    """
    item_key = _skill_key(item)
    if not item_key:
        return False
    item_l = item.strip().lower()
    for candidate in candidates:
        cand_l = candidate.strip().lower()
        if not cand_l:
            continue
        if _skill_key(candidate) == item_key:
            return True
        if len(item_l) >= 3 and _boundary_contains(cand_l, item_l):
            return True
        if len(cand_l) >= 3 and _boundary_contains(item_l, cand_l):
            return True
    return False


def _boundary_contains(haystack: str, needle: str) -> bool:
    """`needle` occurs in `haystack` delimited by non-alphanumerics.

    Unlike _whole_token_search, a "." counts as a boundary on both sides:
    "react" must be found inside "react.js" (same skill, two spellings)
    while staying out of "javascript" (different skill).
    """
    return bool(
        re.search(
            rf"(?<![a-z0-9+#]){re.escape(needle)}(?![a-z0-9+#])",
            haystack,
            re.IGNORECASE,
        )
    )


def _skill_already_listed(term: str, existing: tuple[str, ...]) -> bool:
    """True when a bolded bullet term is already covered by the Skills line.

    Deliberately one-directional where _skill_item_backed is symmetric: an
    existing "PyTorch Lightning" already covers a bolded "PyTorch", but an
    existing "React" does NOT cover a bolded "React Native" — that is a
    second, real skill, and suppressing it was the add direction's own
    version of the substring bug.
    """
    term_key = _skill_key(term)
    if not term_key:
        return False
    term_l = term.strip().lower()
    for item in existing:
        item_l = item.strip().lower()
        if not item_l:
            continue
        if _skill_key(item) == term_key:
            return True
        if len(term_l) >= 3 and _boundary_contains(item_l, term_l):
            return True
    return False


def _is_jd_relevant_skill(item: str, jd_terms: tuple[str, ...]) -> bool:
    """True when a Skills item is one the listing itself asked for.

    Same whole-token, both-directions test _rewrite_skills_for_jd uses to
    decide which owned items lead the line — reused here so the prune cannot
    delete the very item that pass just promoted.
    """
    il = item.strip().lower()
    if not il:
        return False
    return any(
        il == term
        or _whole_token_search(il, term) is not None
        or _whole_token_search(term, il) is not None
        for term in jd_terms
    )


def _reconcile_skills_and_bullets(
    tail: str,
    rendered_sections: str,
    jd_tools: tuple[str, ...],
    skill_anchors: tuple[str, ...] = (),
    keywords: list[str] | None = None,
    min_items_per_line: int = 0,
    allow_unowned: bool = False,
    own_skills: tuple[str, ...] = (),
    home_lines: dict[str, str] | None = None,
) -> str:
    """Ensure bidirectional consistency between bolded bullet terms and skills:
    a term bolded in a bullet but missing from Skills gets added, AND a
    Skills item that is never bolded anywhere in the actual bullets gets
    dropped — an isolated skill claim the resume text never backs up is
    exactly the kind of thin, unsupported line-item this pass exists to
    prevent. A line whose PRE-reconciliation content was itself empty is
    removed entirely rather than left as a bare `\\textbf{Label:} \\\\`.

    Floor: if pruning would empty a line that DID have content going in, the
    line falls back to that pre-prune (already relevance-ranked) content
    instead of vanishing — found live: the skills-rewrite LLM and the
    bullet-bolding pass can pick slightly different terms on the same run,
    and losing an entire category to that mismatch is a coverage gap, not a
    fabrication.

    The ADD direction is gated to skill_anchors + jd_tools when either is
    given — same universe the LLM skills rewrite is validated against (see
    normalize_skills_rewrite_payload). Without this, a bullet could bold a
    phrase that only LOOKS tool-shaped (title-case words passing
    _is_boldworthy's style heuristic, e.g. a JD phrase like "Agentic
    Harness" sourced from the model's open-ended `keywords` field) and this
    pass would add it straight into Skills with no ownership check at all —
    found live via a real strong-aggressive trial (2026-08-20). PRUNE has no
    such gate: it only ever removes, so it can't introduce a new claim.

    Every comparison here (already-present, owned/jd-tool, bolded-backing)
    uses _matches_skill_anchor's whole-token/fragment matching, not byte
    equality — a bullet bolding "React.js" must be recognized as backing a
    "React" skills-line item (and vice versa), or a real skill silently
    falls out of Skills just because the bullet and the skills line phrased
    it differently.

    `keywords` (the listing's own hard-skill terms) exempts an item from the
    prune: an owned skill the LISTING explicitly asks for is the single most
    important thing the section can say, and dropping it because no bullet
    happened to bold it undoes the promotion _rewrite_skills_for_jd just
    made — the two passes were contradicting each other.

    Harvests \\textbf spans from BULLET lines only — entry headers also bold
    their titles (job titles, project names), and harvesting those used to
    dump "frontend development intern," into the Tools line. Original casing
    is preserved and trailing punctuation stripped.
    """
    item_text = "\n".join(
        m.group(0)
        for m in re.finditer(
            r"^\s*\\(?:item\b|resumeItem\b).*$", rendered_sections, re.MULTILINE
        )
    )
    original_for: dict[str, str] = {}
    for span in re.findall(r"\\textbf\{([^}]+)\}", item_text):
        cleaned = span.strip().strip(",;:. ")
        if not cleaned or len(cleaned) > 40:
            continue
        original_for.setdefault(cleaned.lower(), cleaned)
    if not original_for:
        return tail

    category_for = _SKILL_CATEGORY_FOR

    existing_tail_items: list[str] = []
    in_skills_scan = False
    for line in tail.splitlines():
        if line.strip().startswith("\\section*"):
            in_skills_scan = "skills" in line.lower()
            continue
        if not in_skills_scan:
            continue
        core = line.rstrip()
        core = core[:-2].rstrip() if core.endswith("\\\\") else core
        m = re.match(r"^\\textbf\{([^}]*)\}\s*(.+)$", core)
        if m:
            existing_tail_items.extend(i.lower() for i in _split_skill_items(m.group(2)))
    existing_tail_items_t = tuple(existing_tail_items)

    jd_terms = tuple(t.lower().strip() for t in jd_tools if t.strip()) + tuple(
        k.lower().strip() for k in (keywords or []) if k.strip()
    )

    add_allowed = tuple(a.lower() for a in skill_anchors) + tuple(t.lower() for t in jd_tools)
    if allow_unowned:
        # Strong-aggressive: the bullets are written from the listing, so a term
        # they bold is a listing term. Blocking it from Skills would leave the
        # page bolding vocabulary the Skills section never claims -- the exact
        # mismatch this pass exists to close.
        add_allowed = ()
    missing: dict[str, list[str]] = {}
    for term, original in original_for.items():
        already_present = _skill_already_listed(term, existing_tail_items_t)
        owned_or_jd = not add_allowed or _matches_skill_anchor(term, add_allowed)
        # A bolded plain word ("healthcare") is a domain, not a skill-line item.
        plain_word = (re.fullmatch(r"[a-z][a-z ]*", original) is not None
                      and not _matches_skill_anchor(term, skill_anchors)
                      and term not in {t.lower() for t in jd_tools})
        # Applies even under allow_unowned. That flag answers "may this
        # candidate claim a skill they do not own", which strong-aggressive
        # answers yes by design; it does NOT answer "is this string a skill at
        # all". Conflating the two let a bolded "iCIMS" become the Skills
        # section's only item — leeway over claims is not licence to list
        # posting furniture.
        if not names_a_skill(original):
            continue
        if not already_present and owned_or_jd and not plain_word:
            # The profile's own line for a term it lists beats the category
            # table, whose default parked Pandas, NumPy and FastAPI on Tools
            # (strong trial wide_s5 build 16, 2026-11-14).
            home = (home_lines or {}).get(term)
            if home:
                missing.setdefault("line:" + home, []).append(original)
                continue
            cat = category_for.get(term, "tools")
            missing.setdefault(cat, []).append(original)

    out_lines: list[str] = []
    in_skills = False
    for line in tail.splitlines():
        if line.strip().startswith("\\section*"):
            in_skills = "skills" in line.lower()
            out_lines.append(line)
            continue
        if not in_skills:
            out_lines.append(line)
            continue
        stripped = line.rstrip()
        has_break = stripped.endswith("\\\\")
        core = stripped[:-2].rstrip() if has_break else stripped
        label_match = re.match(r"^(\\textbf\{([^}]*)\})\s*(.+)$", core)
        if not label_match:
            out_lines.append(line)
            continue

        label_full = label_match.group(1)
        label_text = label_match.group(2).lower().rstrip(":")
        items = _split_skill_items(label_match.group(3))
        own_items = [i for i in items if _skill_already_listed(i, own_skills)] if own_skills else list(items)

        # Add: any bolded bullet term whose category matches this line and
        # isn't already present (fuzzy — two different bullets can bold
        # "React" and "React.js" as separate original_for entries; without
        # this they'd both get appended as near-duplicates of each other).
        for cat, terms in list(missing.items()):
            if (cat == "line:" + label_text) if cat.startswith("line:") else _label_takes_category(label_text, cat):
                existing_lower: list[str] = [i.lower() for i in items]
                for term_original in terms:
                    if not _skill_already_listed(term_original, tuple(existing_lower)):
                        items.append(term_original)
                        existing_lower.append(term_original.lower())
                del missing[cat]
                break

        # Prune: a skill with nothing bolded for it anywhere in the actual
        # bullets is an isolated claim the resume text never backs up —
        # UNLESS the listing itself asked for it, in which case keeping it is
        # the entire job of this section. Matched against the bolded spans at
        # token boundaries (see _skill_item_backed) so a "React" skills item
        # survives a bullet that bolded "React.js", while a "Java" item is
        # not rescued by an unrelated "JavaScript" bold.
        pre_prune_items = items
        bolded_terms = tuple(original_for.keys())
        items = [
            i for i in items
            if _skill_item_backed(i, bolded_terms) or _is_jd_relevant_skill(i, jd_terms)
        ]
        if not items:
            # Floor: this line's bolding just didn't line up with this
            # particular bullet rewrite (common when the skills-rewrite LLM
            # and the bullet-bolding pass pick slightly different terms on a
            # given run) — that's a coverage gap, not a fabrication. Losing
            # the whole category is worse than keeping its already
            # relevance-ranked pre-reconciliation content, so fall back to
            # it instead of deleting the line outright.
            items = pre_prune_items
        elif min_items_per_line > 0 and (
            len(items) < min_items_per_line or sum(item in own_items for item in items) < min_items_per_line
        ):
            # Same floor, raised from "not empty" to a real minimum, and only
            # in strong-aggressive (the caller passes 0 everywhere else, so
            # normal and --aggressive keep the strict prune).
            #
            # Why the strict prune is wrong for THIS mode: a Skills section is
            # a summary of competencies, not an index of the bullets. Real
            # resumes list an owned skill whether or not a bullet happens to
            # bold it, and requiring bullet backing produced lines reading
            # "Tools: Git" — measured 2026-08-28 across two slices, build 006
            # (Power Platform Developer Intern) rendered Frameworks, Tools and
            # Platforms at one item each from a profile owning 14, 9 and 5.
            # Every item refilled here is the candidate's own, already
            # relevance-ranked by _rewrite_skills_for_jd, so this adds no
            # claim the profile did not already make.
            #
            # The prune still decides ORDER: backed and JD-relevant items were
            # filtered into `items` first and keep the lead position, which is
            # what a skimming recruiter and an ATS both read first. The cap
            # still decides the ceiling. This only stops the floor falling to
            # one.
            #
            # Counted in the line's OWN items: added listing terms meeting the
            # quota replaced "Design Tools: Fusion360, Multisim, Vivado" with
            # "biology, physics, chemistry" (2026-09-15).
            for candidate in own_items:
                if sum(item in own_items for item in items) >= min_items_per_line:
                    break
                if candidate not in items:
                    items.append(candidate)
            for candidate in pre_prune_items:
                if len(items) >= min_items_per_line:
                    break
                if candidate not in items:
                    items.append(candidate)
        if not items:
            continue  # pre-reconciliation content was itself empty — nothing to show

        out_lines.append(f"{label_full} {', '.join(items)}" + (" \\\\" if has_break else ""))

    if missing:
        remaining = [t for terms in missing.values() for t in terms]
        in_skills_fb = False
        candidates: list[int] = []
        for i, ln in enumerate(out_lines):
            if ln.strip().startswith("\\section*"):
                in_skills_fb = "skills" in ln.lower()
            if in_skills_fb and ln.rstrip().endswith("\\\\") and "\\textbf{" in ln:
                candidates.append(i)
        # Leftovers go to a generic line, or to the only line there is -- never
        # to one of several specialist lines ("Design Tools" took "biology").
        generic = [i for i in candidates if _is_generic_skill_line(out_lines[i])]
        target = generic or (candidates if len(candidates) == 1 else [])
        if target:
            s = out_lines[target[-1]].rstrip()
            out_lines[target[-1]] = s[:-2].rstrip() + ", " + ", ".join(remaining) + " \\\\"

    return "\n".join(out_lines)


def _collect_skills_items(tail: str) -> list[str]:
    """Every comma-separated item on the Skills section's labelled lines."""
    items: list[str] = []
    in_skills = False
    for line in tail.splitlines():
        if line.strip().startswith("\\section*"):
            in_skills = "skills" in line.lower()
            continue
        if not in_skills:
            continue
        core = line.rstrip()
        core = core[:-2].rstrip() if core.endswith("\\\\") else core
        match = re.match(r"^\\textbf\{[^}]*\}\s*(.+)$", core)
        if match:
            items.extend(_split_skill_items(match.group(1)))
    return items


def _split_skill_items(text: str) -> list[str]:
    """Comma-separated skill items, keeping "Python (NumPy, Matplotlib)" whole."""
    items, depth, start = [], 0, 0
    for index, char in enumerate(text):
        depth += (char in "([{") - (char in ")]}")
        if char == "," and depth <= 0:
            items.append(text[start:index])
            start = index + 1
    items.append(text[start:])
    return [item.strip() for item in items if item.strip()]
