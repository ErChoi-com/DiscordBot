"""Which words in a posting name a tool or technology: the curated term
lists, the tagger-backed extractor and the rules fallback.
"""

from __future__ import annotations

import re

from .jd_text import URL_IN_TEXT_PATTERN, _EEO_EMPLOYER, _LISTING_CALENDAR_WORDS, _LISTING_STOPWORDS, _listing_lines, _scrub_listing_plumbing, strip_listing_plumbing


_KNOWN_TECH_TERMS = frozenset({
    "active directory", "jira", "servicenow", "zendesk", "salesforce",
    "windows server", "windows", "linux", "macos", "ios", "android",
    "aws", "azure", "gcp", "google cloud", "heroku", "digitalocean",
    "kubernetes", "k8s", "terraform", "ansible", "puppet", "chef",
    "jenkins", "circleci", "travis", "github actions", "gitlab ci",
    "ci/cd", "devops", "sre", "agile", "scrum", "kanban", "waterfall",
    "itil", "cobit", "prince2", "pmp", "six sigma", "lean",
    "powershell", "bash", "shell", "zsh",
    "tcp/ip", "dns", "dhcp", "vpn", "ssl", "tls", "ssh", "http",
    "ldap", "snmp", "smtp", "ftp", "sftp", "nfs", "samba",
    "cisco", "juniper", "fortinet", "palo alto",
    "vmware", "hyper-v", "virtualbox", "proxmox", "esxi",
    "splunk", "datadog", "grafana", "prometheus", "nagios", "elk",
    "mongodb", "redis", "mysql", "mariadb", "oracle", "cassandra",
    "dynamodb", "elasticsearch", "neo4j",
    "hadoop", "spark", "airflow", "databricks", "snowflake",
    "sap", "oracle erp", "netsuite", "workday",
    "figma", "sketch", "adobe xd", "invision",
    "photoshop", "illustrator", "after effects", "premiere",
    "unity", "unreal", "blender", "maya", "autocad", "solidworks",
    "matlab", "simulink", "labview", "spice", "ltspice",
    "jmeter", "selenium", "cypress", "playwright", "postman",
    "swagger", "openapi", "graphql", "grpc", "rest", "soap",
    "rabbitmq", "activemq", "celery", "sidekiq",
    "nginx", "apache", "iis", "caddy", "traefik",
    "spring", "spring boot", ".net", "asp.net", "django", "rails",
    "laravel", "express", "nest.js", "next.js", "nuxt",
    "vue", "angular", "svelte", "ember", "backbone",
    "flutter", "react native", "xamarin", "ionic", "cordova",
    "kotlin", "swift", "objective-c", "go", "golang", "rust", "scala",
    "r", "julia", "perl", "ruby", "php", "lua", "elixir", "erlang",
    "haskell", "clojure", "f#", "ocaml", "zig", "nim",
    "pytorch", "keras", "hugging face", "opencv", "nltk", "spacy",
    "tableau", "power bi", "looker", "qlik", "domo",
    "confluence", "notion", "asana", "trello", "monday.com",
    "slack", "microsoft teams", "zoom", "webex",
    "git", "svn", "mercurial", "perforce",
    "sccm", "intune", "jamf", "bigfix", "autopilot",
    "group policy", "gpo", "wsus", "wds",
    "exchange", "office 365", "microsoft 365", "sharepoint",
    "google workspace", "google suite", "gmail", "google docs",
    "comptia", "comptia a+", "ccna", "ccnp", "ccie",
    "okta", "auth0", "saml", "oauth", "sso",
    "bitbucket", "pagerduty", "opsgenie", "victorops",
    "new relic", "appdynamics", "dynatrace",
    "docker compose", "helm", "istio", "envoy",
    "supabase", "firebase", "amplify", "vercel", "netlify",
    "webpack", "vite", "rollup", "esbuild", "parcel",
    "jest", "mocha", "pytest", "junit", "nunit", "rspec",
    "storybook", "chromatic",
})


# The counterpart to _KNOWN_TECH_TERMS for every field that is not software.
# Same job, same matching rules, same reason it has to exist: a single
# capitalised word ("Epic", "Westlaw", "Creo", "Xero", "Cerner") carries no
# shape signal, so the extractor can only know it by name. Kept as a separate
# set rather than merged into _KNOWN_TECH_TERMS so the existing set keeps
# meaning "software/IT" for the emphasis paths that reference it, and so a
# test asserting on either one stays readable.
_KNOWN_DOMAIN_TERMS = frozenset({
    # healthcare / nursing / allied health
    "epic systems", "cerner", "meditech", "allscripts", "athenahealth",
    "nextgen healthcare", "pointclickcare", "emr", "ehr", "pacs", "his",
    "cpoe", "icd-10", "cpt", "snomed", "hl7", "fhir", "hipaa", "phipa",
    "acls", "bls", "pals", "nrp", "cpr", "phlebotomy",
    # accounting / finance / insurance
    "quickbooks", "xero", "sage", "freshbooks", "myob", "great plains",
    "yardi", "appfolio", "bloomberg terminal", "capital iq", "factset",
    "morningstar direct", "gaap", "ifrs", "asc 606", "sox", "us gaap",
    "cpa", "cfa", "cma", "cia", "series 7", "series 63", "frm",
    # legal / compliance / policy
    "westlaw", "lexisnexis", "relativity", "clio", "practicepanther", "ironclad", "docusign",
    "gdpr", "ccpa", "pipeda", "foia",
    # mechanical / civil / manufacturing / trades
    "creo", "catia", "nx", "inventor", "fusion 360", "onshape", "abaqus",
    "ansys", "comsol", "star-ccm+", "ls-dyna", "hypermesh", "nastran",
    "revit", "civil 3d", "staad", "sap2000", "etabs", "bluebeam",
    "primavera", "procore", "bim 360", "mastercam", "gd&t", "asme y14.5",
    "iso 9001", "as9100", "iatf 16949", "nfpa", "asme", "astm", "cwb",
    "gmp", "haccp", "osha", "whmis", "fmea", "spc",
    "cnc", "plc", "scada", "hmi", "allen-bradley", "siemens tia",
    # electrical / computer engineering
    #
    # The widest block on purpose: ECE is this profile's own field, and it is
    # the one where the shape pass helps least. Half of ECE tooling is a plain
    # capitalised word with no interior capital, no digit and no dot —
    # Altium, Vivado, Quartus, Keil, Xilinx, Arduino — so shape alone returns
    # nothing for a whole posting. Names that DO carry shape (STM32, KiCad,
    # LTspice, ModelSim, IPC-A-610, I2C, FPGA) are deliberately left out; the
    # shape pass already takes them and a duplicate entry earns nothing.
    #
    # "verilog" and "vhdl" also appear in _BOLDWORTHY_LOWERCASE_TOOLS. That is
    # intentional, not a duplicate to clean up: the two sets answer different
    # questions (may this be BOLDED vs may this be INJECTED), and the comment
    # on that set says it must only ever decide emphasis.
    "verilog", "vhdl", "systemverilog", "altium", "vivado", "quartus",
    "multisim", "proteus", "allegro", "easyeda", "orcad", "xilinx",
    "altera", "zynq", "synopsys", "questasim", "pspice", "hfss",
    "keil", "segger", "platformio", "mbed", "arduino", "beaglebone",
    "freertos", "zephyr", "threadx", "vxworks", "autosar", "yocto",
    "buildroot", "codesys", "rockwell", "profibus", "ethercat", "modbus",
    "zigbee", "lora", "etap", "pscad", "powerworld", "digsilent",
    "can bus", "misra c", "iec 61508", "iso 26262", "do-178c", "ul 508a",
    "ipc-a-610", "ipc-2221", "rohs", "fe exam",
    "cst", "iar", "jetson", "mipi", "nucleo", "virtuoso",
    # education / social services
    "powerschool", "blackboard", "d2l", "brightspace", "moodle", "schoology",
    "google classroom", "clever", "iep", "ipp",
    # marketing / sales / creative
    "hubspot", "marketo", "pardot", "mailchimp", "klaviyo", "hootsuite",
    "sprout social", "google analytics", "ga4", "google ads", "meta ads",
    "semrush", "ahrefs", "screaming frog", "shopify", "woocommerce",
    "magento", "contentful", "wordpress", "webflow", "indesign",
    "premiere pro", "final cut", "davinci resolve", "canva",
    # HR / recruiting / operations
    "greenhouse ats", "lever ats", "icims", "taleo", "successfactors",
    "bamboo hr", "ceridian", "dayforce", "adp", "ukg", "kronos",
    "shrm-cp", "shrm-scp", "cphr", "phr", "sphr", "cpp",
    # supply chain / logistics / retail / hospitality
    "wms", "tms", "erp", "mrp", "epicor", "infor", "jd edwards",
    "manhattan associates", "blue yonder", "coupa", "ariba",
    "opera pms", "micros", "toast pos", "square pos", "lightspeed",
    "incoterms", "cdl", "iso 28000",
    # science / lab / environmental
    "lims", "elisa", "pcr", "qpcr", "hplc", "gc-ms", "lc-ms", "sem",
    "xrd", "ftir", "glp", "iso 17025",
    "spss", "stata", "sas", "prism", "graphpad",
    # public sector / real estate / general credentials
    "wcag", "aoda", "ada compliance", "pmp", "capm", "prince2 practitioner",
    "p.eng", "eit", "leed", "rics", "mls", "cmhc",
})


_CURATED_LOWER = frozenset(t.lower() for t in _KNOWN_TECH_TERMS | _KNOWN_DOMAIN_TERMS)


# Entries above that are also ordinary English in posting prose, so a bare
# match is not evidence the listing names the product. Same failure the
# "Spring 2027" -> Spring-the-framework and "engineering backbone" ->
# Backbone.js injections came from.
#
# Applied ONLY to JD injection, deliberately NOT merged into _SKIP_JD_INJECT:
# that set is also consulted by `_named_in_jd`, which ranks the candidate's OWN
# skills against the posting, and the two ask different questions. Injection
# asks "may I claim this tool?" — ambiguity should block it. Skills ranking
# asks "the candidate HAS this; does the posting want it?" — the item is
# already known to be real, so ambiguity is far less dangerous. Merging the
# two silently demoted NX, Inventor, Canva and ERP out of the top skills tier
# for profiles that genuinely list them, which is a regression against HEAD
# for every mechanical, design and operations profile.
_CONCEPT_NOT_TOOL = frozenset({
    # Architecture concepts, not tools anyone "has". The original author had
    # already put "rest" in _SKIP_JD_INJECT for exactly this reason; these are
    # the same class and the shape pass reaches them because they are short
    # all-caps tokens.
    #
    # Measured cost of leaving them in: an Electrical Engineering listing that
    # names NO tools at all ("circuit design, firmware, audio capture, Wi-Fi
    # connectivity, integration with a live backend API") yielded exactly one
    # term — API — and injecting it pushed the Skills line to "API, FastAPI"
    # in place of the candidate's real Altium and KiCad. HEAD extracted
    # nothing there and was BETTER for it: on a listing with no tools, adding
    # none is the correct answer.
    "api", "apis", "sdk", "ide", "gui", "cli", "crud", "mvc", "oop",
    "saas", "paas", "iaas", "b2b", "b2c", "kpi", "kpis", "roi", "sla",
    "sop", "sops", "ux", "ui", "http", "https", "url",
})


# The word collisions, plus the concepts. The trained term tagger reads the
# sentence, so only the concepts gate its output (structured._tagged_jd_tools).
_DOMAIN_AMBIGUOUS = frozenset({
    "nx", "sem", "his", "sage", "prism", "clever", "inventor", "triage",
    "asme", "square pos", "canva", "erp", "cpt",
}) | _CONCEPT_NOT_TOOL


# The concepts the tagger's output is gated on. REST joins them here rather
# than in _CONCEPT_NOT_TOOL: it already sits in _SKIP_JD_INJECT, and
# _DOMAIN_AMBIGUOUS must stay disjoint from that table (it also ranks the
# candidate's own skills).
_TAGGED_CONCEPTS = _CONCEPT_NOT_TOOL | {"rest"}


_SKIP_JD_INJECT = frozenset({
    "lean", "six sigma", "waterfall",
    "itil", "cobit", "prince2", "pmp",
    "comptia", "comptia a+", "ccna", "ccnp", "ccie",
    "teams", "rest",
    # Common-English-word / tech-term collisions (2026-07-17, found live: a
    # "Fall 2026 and Spring 2027" hiring-season sentence got "Spring" injected
    # as the Java framework into unrelated financial/robotics bullets AND the
    # Skills section). Each of these is overwhelmingly plain English in
    # ordinary JD prose, not the tool — unlike "windows"/"shell"/"oracle"/
    # "sap", whose tech sense dominates real postings and are left matchable.
    "spring", "go", "workday", "spark", "express", "helm", "celery",
    "airflow", "chef", "vite", "postman",
    # 2026-08-20, found live via a real strong-aggressive trial: a Greenhouse
    # posting's "build the engineering backbone that scales AI-assisted
    # development" injected "Backbone.js" into the Skills section — the
    # framework is legacy/rare in real postings, so the plain-English sense
    # dominates ("the backbone of X").
    "backbone",
})


# Things a posting names that are shaped exactly like tools and are not skills
# at all. Kept SEPARATE from _SKIP_JD_INJECT, which lists specific word/tool
# collisions ("spring", "go"): these are whole CATEGORIES of posting furniture,
# so the test below is structural and keeps working on postings nobody has seen
# yet. Measured over 1,281 freshly harvested Discord listings (2026-09-16),
# today's extractor offers every one of these to the Skills injector and to the
# bullet bolder: "Nice-to-Have" from 30 postings, R&D 75, PhD 46, LinkedIn 39,
# YouTube 38, P&WC 30, BLDG 29.
#
# This gate is about whether a term NAMES A SKILL, not about whether the
# candidate has it — so it applies in every mode, strong-aggressive included.
# That mode may claim skills the candidate does not own; a section heading is
# not a claim it could ever have meant to make.
_NON_SKILL_TERMS = frozenset({
    # Where the job was posted, or how you apply — never a tool the role uses.
    # Blocking these costs a genuine ATS administrator nothing: this gate only
    # filters what the POSTING may offer for injection, never what a candidate
    # already lists, so an owned "Taleo" is untouched.
    "linkedin", "youtube", "facebook", "twitter", "instagram", "glassdoor",
    "indeed", "ziprecruiter", "monster", "jazzhr", "greenhouse", "lever",
    "workable", "icims", "taleo", "myworkdayjobs", "smartrecruiters",
    "candidateexperience", "tae",
    # Departments and org units, not technologies.
    "r&d", "hr", "hq", "bldg", "ehs", "csr",
})


# Job-description section labels. "Nice-to-Have" is the clearest case: it is a
# HEADING introducing a list of tools, and the extractor was reading the
# heading itself as one of them.
_JD_SECTION_LABEL = re.compile(
    # The whole MoSCoW vocabulary, not just the three forms seen in one sample:
    # "Should-Have" is the same heading doing the same job.
    r"^(?:nice|must|should|could|good|won'?t)[- ]to[- ]haves?$"
    r"|^(?:nice|must|should|could|won'?t)[- ]haves?$"
    r"|^(?:key |core |main )?(?:requirement|qualification|responsibilit|"
    r"duti|accountabilit|competenc|deliverable)\w*$"
    r"|^(?:preferred|required|desired|essential|additional|bonus|asset)s?$"
    r"|^what (?:you|we)\b|^about (?:us|the|you)\b|^who you are$|^the role$",
    re.IGNORECASE,
)


# Location metadata written inline rather than as a "Location:" field, which the
# extractor's header handling already suppresses. A Bayshore HealthCare posting
# ended "Primary Location ON-Markham" and "ON-Markham" was rendered on a resume
# as a technical tool, next to Docker (2026-09-16). The shape is a province or
# state code joined to a place name. The PREFIX is checked against real
# province/state codes rather than "any two capitals": a shape rule alone also
# blocked "PS-Vita", and the file's own CD-ROM/MS-DOS principle says a
# product must not be collateral damage.
_PROVINCE_STATE_CODES = frozenset("""
AB BC MB NB NL NS NT NU ON PE QC SK YT
AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO
MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC
""".split())


_LOCATION_TAG = re.compile(r"^([A-Z]{2})-([A-Z][a-z][A-Za-z.'-]*)$")


def _is_location_tag(core: str) -> bool:
    match = _LOCATION_TAG.match(core)
    return match is not None and match.group(1) in _PROVINCE_STATE_CODES


def names_a_skill(term: str) -> bool:
    """Whether `term` is the kind of thing that can sit on a Skills line.

    A truth test about the TERM, not about the candidate and not about the
    posting: ownership is decided separately (and differently per mode). Used
    to keep posting furniture out of both the Skills section and the bullet
    bolder in every mode.
    """
    core = term.strip().strip(".,;:()[]{}'\"/-").strip()
    if not core:
        return False
    # _JD_CREDENTIALS is the existing home for "real, but not a tool"; it was
    # only ever consulted on the curated pass, which is how "PhD" reached
    # Skills through the shape pass.
    if core.lower() in _NON_SKILL_TERMS or core.lower() in _JD_CREDENTIALS:
        return False
    if _JD_SECTION_LABEL.match(core):
        return False
    if _is_location_tag(core):
        return False
    return True


def _courses_from_tail(tail: str) -> list[str]:
    """Coursework items from the Skills section's courses line, if it has one.

    Reads the template rather than a new profile file: the course list already
    lives there as a labelled Skills line ("Relevant Courses: ..."), so a
    profile that lists its coursework gets this for free and one that does not
    simply returns nothing. Matched on the LABEL only — the items themselves
    are course names and must not be pattern-guessed.
    """
    in_skills = False
    for line in tail.splitlines():
        if line.strip().startswith("\\section*"):
            in_skills = "skills" in line.lower()
            continue
        if not in_skills:
            continue
        core = line.rstrip()
        core = core[:-2].rstrip() if core.endswith("\\\\") else core
        match = re.match(r"^\\textbf\{([^}]*)\}\s*(.+)$", core)
        if not match or "course" not in match.group(1).lower():
            continue
        return [item.strip() for item in match.group(2).split(",") if item.strip()]
    return []


# Tokens shaped like a product/standard/credential name rather than prose.
# Deliberately STRICTER than _word_names_a_tool, which ends on "any capitalised
# word": that is right when judging a phrase the model already chose to bold
# inside a bullet, and catastrophic when sweeping a whole job posting, where
# "Toronto", "Responsibilities" and "Bachelor" are all capitalised. Only the
# four shapes below survive, and each one is field-neutral by construction:
#   all-caps acronym  PACS, GAAP, ERP, CAD, IEP, ACLS, DFM
#   digits/&/+/#      ISO 9001, GD&T, Y14.5, AS9100, C++
#   interior dot      Node.js, .NET
#   interior capital  QuickBooks, LexisNexis, PowerSchool, LabVIEW, CATIA
_JD_NAME_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9.+&#/-]*")


# Latin abbreviations and academic degrees are dot-shaped, so the dotted-name
# branch below used to take them. Observed in a real build: "e.g" bolded into
# a sentence ("uncovering critical \textbf{e.g.} patterns") and both "e.g" and
# "Ph.D" listed in the Skills section as tools the candidate has.
_JD_ABBREVIATIONS = frozenset({
    "i.e", "e.g", "etc", "vs", "approx", "no.", "dept", "inc", "ltd", "llc", "llp", "ulc", "gmbh",
    "ph.d", "m.sc", "b.sc", "m.eng", "b.eng", "m.a", "b.a", "u.s", "u.k",
})


# Compensation and benefits acronyms. Every posting has a perks section, none
# of it is a skill, and the shape pass cannot tell "RRSP" from "PACS" — both
# are bare all-caps. Read off a rendered PDF: an IT listing's benefits block
# put "RRSP", "EFAP", "Work-Life" and "Well-Being" on the candidate's Skills
# line as tools they claim to have. Canadian-heavy because this bot's channels
# are, with the common US equivalents alongside.
_JD_BENEFITS_TERMS = frozenset({
    "rrsp", "tfsa", "dpsp", "resp", "efap", "eap", "espp", "pto", "ltd",
    "std", "rsp", "401k", "hsa", "fsa", "cpp", "ei", "wsib", "lti", "rsu",
    "pension", "benefits", "perks", "vacation", "wellness",
    "hoopp", "hmo", "ppo", "roth", "omers", "healthcare spending account",
    # Equal-opportunity and accommodation boilerplate. Every posting carries a
    # paragraph of it, none of it is a skill, and it is all bare all-caps.
    "eeo", "vevraa", "ofccp", "adaaa", "lgbtq", "bipoc",
    # Corporate/financial boilerplate that reads as an acronym but names no
    # capability: "reporting to the CEO", "USD 60,000", "3.5 GPA".
    "ceo", "cfo", "coo", "cto", "usd", "cad$", "gpa", "arr", "mrr", "ebitda",
})


# Credentials are never INJECTED, only ever recognised.
#
# A tool can be claimed plausibly — a deployment bullet naming Docker is
# unremarkable. A credential cannot: you either hold it or you do not, and
# writing one onto a resume that lacks it is a lie rather than a stretch. The
# recruiter review found RPN, IEN, CNO and EIT injected onto a computer
# engineering student's bullets from a nursing and an engineering posting,
# which is claiming a nursing licence and a professional designation.
#
# These stay in _KNOWN_DOMAIN_TERMS on purpose: recognising "CPA" in a listing
# still matters for ranking a candidate who genuinely HAS it. Only the
# injection path is blocked.
_JD_CREDENTIALS = frozenset({
    "rn", "rpn", "lpn", "ien", "cno", "npn", "bls", "acls", "pals", "nrp",
    "cpa", "cfa", "cma", "cia", "frm", "series 7", "series 63", "mba",
    "p.eng", "eit", "peo", "pmp", "capm", "prince2 practitioner", "itil",
    "shrm-cp", "shrm-scp", "cphr", "phr", "sphr", "cdl", "fe exam",
    "comptia", "ccna", "ccnp", "ccie", "leed", "rics", "six sigma",
    # Degrees. Real credentials, but they belong to Education — a Skills line
    # reading "PhD, Python" is a category error, and pass 2's shape rules read
    # "PhD" as a product name (46 of 1,281 harvested postings, 2026-09-16).
    "phd", "ph.d", "msc", "m.sc", "bsc", "b.sc", "beng", "b.eng", "masc",
    "bs", "ba", "ms", "meng", "m.eng",
})


# "NLP-based", "Detail-Oriented", "Purpose-Driven", "Performance-Based": the
# posting describing the work or the candidate, never naming a product. Any
# lowercase participle tail too ("AI-powered" was bolded six times as a tool).
_JD_ADJECTIVE_TAIL = re.compile(
    r"-(?:based|oriented|driven|focused|facing|related|level|scale|friendly|"
    r"ready|centric|minded|savvy|specific|wide|first|paced|solving|making|"
    r"class|grade|style|type|like|capable|enabled|agnostic|(?-i:[a-z]+(?:ed|ing)))$",
    re.IGNORECASE,
)


# Title-Case-Hyphenated prose compounds. A posting capitalises these because
# they sit in a heading or a bullet, not because they name a product:
# "End-User", "Work-Life", "Well-Being", "Multi-Factor", "Cross-Functional".
# Found by reading a rendered PDF, not by any metric — an IT listing's BENEFITS
# section put "Work-Life", "Well-Being", "RRSP" and "EFAP" on the candidate's
# Skills line as tools they claim to have, and the extra items pushed the
# resume onto a second page.
#
# Real hyphenated product names survive because pass 1 runs first and the
# curated lists hold them ("Allen-Bradley", "IPC-A-610", "GC-MS"); shape alone
# was never a safe way to tell "Allen-Bradley" from "Work-Life".
_JD_TITLECASE_COMPOUND = re.compile(r"^[A-Z][a-z]+(?:-[A-Z][a-z]+)+$")


def _jd_token_names_a_tool(token: str) -> str | None:
    """The cleaned token when its SHAPE names something, else None."""
    core = token.strip(".,;:()[]{}'\"/-")
    if len(core) < 2:
        return None
    lowered = core.lower()
    if (
        lowered in _LISTING_STOPWORDS
        or lowered in _LISTING_CALENDAR_WORDS
        or lowered in _GENERIC_BOLD_WORDS
    ):
        return None
    if (
        lowered in _JD_ABBREVIATIONS
        or lowered in _JD_BENEFITS_TERMS
        or lowered in _JD_CREDENTIALS
    ):
        return None
    if _JD_ADJECTIVE_TAIL.search(core):
        return None
    if _JD_TITLECASE_COMPOUND.match(core):
        return None
    # Posting plumbing: job-key hex ids, "Ref#" labels and bare domains. A
    # bare "#" also broke the PDF compile once it reached Skills (2026-09-15).
    if "#" in core or re.fullmatch(r"[0-9a-f]{8,}", lowered):
        return None
    if re.search(r"\.(?:com|ca|org|net|io|dev|ai)$", lowered):
        return None
    # Slash compounds are handled by the caller, which splits them and asks
    # about each half. Rejecting them here would lose both halves whenever a
    # posting only ever writes the pair — "EMC/EMI considerations" and
    # "SCADA/HMI" name four real things between them and mention none of them
    # alone. The compounds that are genuinely one term (CI/CD, GC-MS) are
    # curated list entries, so pass 1 has already taken them.
    if "/" in core:
        return None
    # Roman numerals are seniority tags, not acronyms: "Engineer III",
    # "Analyst IV" and "Level II" are all over real postings, and "IV" reaching
    # a nursing bullet as a claimed skill is the same class of error as
    # "Spring" reaching one as a framework.
    if re.fullmatch(r"[IVXLC]{1,5}", core):
        return None
    # Three letters minimum. Two-letter all-caps tokens in a posting are
    # overwhelmingly the field or the department rather than a tool — EE, CS,
    # IT, HR, PM, QA — and "EE Co-op" offering \textbf{EE} back as a claimable
    # skill is noise in the injection budget. Everything worth having is
    # three or more: PCB, RTL, FEA, EMC, PLC, HMI, CAD, SQL, API.
    #
    # This rejects rather than falling through, because the interior-capital
    # test below would otherwise take them anyway: "EE"[1:] is "E", which is
    # not equal to "e", so every two-letter all-caps token reads as a name
    # there. A length gate alone was silently doing nothing.
    if core.isalpha() and core.isupper():
        return core if 3 <= len(core) <= 6 else None
    if re.search(r"[0-9#+&]", core) and re.search(r"[A-Za-z]{2}", core):
        return core
    if re.search(r"\.[A-Za-z0-9]", core):
        return core
    if core[1:] != core[1:].lower():
        # An interior capital says "product name" only when the token also
        # STARTS with one: LexisNexis, PowerSchool, QuickBooks, KiCad, PyTorch,
        # LTspice, ModelSim. A lowercase-initial interior capital is almost
        # always two words fused by a scrape. Real example from a live posting:
        # "pursuing a long-term" + "Interest in testing" arrived as
        # "long‑terInterest", and "terInterest" was rendered into the Skills
        # line as a tool. The rare genuine lowercase-initial names (iOS, macOS,
        # eBay) are curated, so pass 1 still takes them.
        return core if core[0].isupper() else None
    return None


def _extract_jd_tools(description: str, skill_anchors: tuple[str, ...]) -> list[str]:
    """Named tools/systems/standards/methods this listing asks for, in ANY field.

    The trained term tagger (posting_terms) decides when it is deployed and
    the encoder runs; otherwise the curated-and-shape rules below. On 304
    postings from employers the tagger never saw, against Opus labels, the
    rules found 32% of the terms at 54% exact precision and the tagger 75% at
    63% (scripts/posting_terms_e2e.py, 2026-10-07).
    """
    from services.resumes import posting_terms

    tagged = posting_terms.posting_terms(_scrub_listing_plumbing(description))
    if tagged is not None:
        return _tagged_jd_tools(description, tagged, skill_anchors)
    return _rules_jd_tools(description, skill_anchors)


def _listing_metadata_words(description: str) -> tuple[set[str], set[str], str]:
    """(employer and location words, title words, body text lowercased) of a listing."""
    # The employer names itself in its EEO line ("LDC is an equal opportunity
    # employer") even when the scrape has no Company field.
    fixed = {word.lower() for match in _EEO_EMPLOYER.finditer(description) for word in match.group(1).split()}
    title: set[str] = set()
    body: list[str] = []
    for line, header in _listing_lines(description):
        field = header.group(1).lower() if header else ""
        if field in {"company", "location"}:
            fixed.update(re.findall(r"[A-Za-z][A-Za-z0-9.+#-]*", header.group(2).lower()))
        elif field == "title":
            title.update(re.findall(r"[A-Za-z][A-Za-z0-9.+#-]*", header.group(2).lower()))
        else:
            body.append(line.lower())
    return fixed, title, "\n".join(body)


def _tagged_jd_tools(
    description: str, tagged, skill_anchors: tuple[str, ...], drops: list[tuple[str, str]] | None = None,
) -> list[str]:
    """The tagger's terms through the gates that still mean something for it.

    Order is the tagger's (TOOL, STANDARD, METHOD; then most-repeated), and
    each term is a posting_terms.JDTerm carrying its type and confidence for
    the Skills gate. `drops`, when given, collects (term, reason) for what a
    gate removed. Measured on 304 held-out postings (scripts/posting_terms_e2e.py):

    - CREDENTIAL terms are left out, as the rules leave out _JD_CREDENTIALS:
      a licence is a fact about the candidate, not a tool to inject.
    - Employer and location words are dropped. Title words only when the body
      never uses the term: suppressing every title word, as the rules do,
      threw away "Java" for a "Java Developer" posting, and two thirds of what
      that gate dropped were real terms.
    - _SKIP_JD_INJECT and the word-collision half of _DOMAIN_AMBIGUOUS are NOT
      applied. They exist because a list match cannot tell "Spring 2027" from
      the framework; the tagger reads the sentence, and 96% of what those
      lists dropped from its output were real terms (Postman, Spring, Airflow,
      Go). The concept words (_TAGGED_CONCEPTS: API, REST, UI, KPI) still
      are: they name no tool anyone has.
    """
    from services.resumes.posting_terms import JDTerm

    anchor_lower = {a.lower() for a in skill_anchors}
    suppressed, title_words, body = _listing_metadata_words(description)
    seen: set[str] = set()
    tools: list[str] = []

    def drop(term: str, reason: str) -> None:
        if drops is not None:
            drops.append((term, reason))

    for term in tagged:
        text = term.text.strip().strip(".,;:()[]{}'\"/-").strip()
        low = " ".join(text.lower().split())
        if len(low) < 2 or low in seen:
            continue
        if term.kind == "CREDENTIAL":
            drop(text, "credential")
            continue
        if low in anchor_lower:
            drop(text, "anchor")
            continue
        words = re.findall(r"[a-z0-9][a-z0-9.+#-]*", low)
        if words and all(w in suppressed for w in words):
            drop(text, "metadata")
            continue
        if (
            words and all(w in title_words or w in suppressed for w in words)
            and not re.search(rf"(?<![a-z0-9]){re.escape(low)}(?![a-z0-9])", body)
        ):
            drop(text, "title-only")
            continue
        if low in _TAGGED_CONCEPTS:
            drop(text, "concept")
            continue
        if not names_a_skill(text):
            drop(text, "not-a-skill")
            continue
        # A METHOD is a practice ("software testing", "analysis", "engineering"),
        # and this list feeds the off-domain gate, bullet bolding and the
        # prompt's borrow allowance, all built for named things. Uncurated
        # methods were 174 of 293 terms over 30 trial builds and took the share
        # of rewrites kept from 86% to 74% (3 builds up, 17 down), almost all
        # through "listing tool on an off-domain entry". Named methods the
        # rules also emit (Agile, Scrum, CI/CD, DevOps) still pass; the rules'
        # own refusals (Lean, Six Sigma, ITIL, PMP) hold for them too.
        if term.kind == "METHOD" and (
            (low not in _KNOWN_TECH_TERMS and low not in _KNOWN_DOMAIN_TERMS)
            or low in _SKIP_JD_INJECT or low in _DOMAIN_AMBIGUOUS or low in _JD_CREDENTIALS
        ):
            drop(text, "method")
            continue
        seen.add(low)
        tools.append(JDTerm(text, term.kind, term.confidence))
    return tools


def _rules_jd_tools(description: str, skill_anchors: tuple[str, ...]) -> list[str]:
    """Named tools/systems/standards this listing asks for, in ANY field.

    Two passes, in this order on purpose:

    1. Curated exact terms. `_KNOWN_TECH_TERMS` is precise but software-only,
       and `_KNOWN_DOMAIN_TERMS` is its counterpart for every other field —
       both are needed because a single capitalised word ("Epic", "Westlaw",
       "Creo", "Xero") carries no shape signal at all and can only be known
       by name.
    2. Shape. This is what makes the function field-neutral without a list
       long enough to cover every profession: "QuickBooks", "LexisNexis",
       "PACS", "GD&T", "ISO 9001" and "PowerSchool" are all recognisable as
       names from their spelling alone.

    Measured before this change (2026-09-07), on one representative posting
    per field, `_extract_jd_tools` returned: software 5 terms, accounting 2,
    and nursing / legal / mechanical / teaching ZERO — so aggressive and
    strong-aggressive mode lost their entire keyword-injection mechanism
    outside software, silently. After: 8, 8, 6, 10, 5 and 6 respectively.

    Pass 1 runs first and is unchanged, so every term a software posting
    already produced is still produced, still ahead of anything new; pass 2
    only ever appends (that same software posting gains "PostgreSQL", which
    no list happened to contain).
    """
    # The employer names itself in its EEO line ("LDC is an equal opportunity
    # employer") even when the scrape has no Company field; read it first.
    employer_words = {word.lower() for match in _EEO_EMPLOYER.finditer(description) for word in match.group(1).split()}
    description = strip_listing_plumbing(description)
    anchor_lower = {a.lower() for a in skill_anchors}
    seen: set[str] = set()
    tools: list[str] = []
    # Ties broken alphabetically: set order changes with the hash seed, which
    # made the injected tools differ between two runs on the same posting.
    for term in sorted(_KNOWN_TECH_TERMS | _KNOWN_DOMAIN_TERMS, key=lambda t: (-len(t), t)):
        if term in anchor_lower or len(term) < 3:
            continue
        if (
            term in _SKIP_JD_INJECT
            or term in _DOMAIN_AMBIGUOUS
            or term in _JD_CREDENTIALS
        ):
            continue
        # Pass 1 is the CURATED pass, which made it look like it could not
        # produce furniture — but _KNOWN_DOMAIN_TERMS carries real ATS products
        # ("iCIMS", "Taleo") for the recruiting-ops field, so a posting saying
        # "apply through iCIMS" offered iCIMS as a tool to every candidate.
        # Gating only pass 2 left this open, and pass 1 runs FIRST and feeds
        # every downstream consumer (Skills injection, bullet bolding, and the
        # LLM prompt's sanctioned-injection list).
        if not names_a_skill(term):
            continue
        pat = re.compile(r"(?<![a-zA-Z])" + re.escape(term) + r"(?![a-zA-Z])", re.IGNORECASE)
        m = pat.search(description)
        if not m:
            continue
        if term in seen:
            continue
        seen.add(term)
        original = m.group(0)
        tools.append(original)

    # Company, location and TITLE are posting metadata, not tools. The title
    # is employer + role ("2027 Winter - ECCO, Data Scientist Intern"), and any
    # tool it names also appears in the body — without suppressing it the
    # employer's own name comes back as a skill to claim, and did: bullets
    # rendered "supporting ECCO initiatives" and "Elk drilling logs".
    suppressed: set[str] = set(employer_words)
    body_lines: list[str] = []
    for line, header in _listing_lines(description):
        if header:
            field, value = header.group(1).lower(), header.group(2)
            if field in {"company", "location", "title"}:
                suppressed.update(re.findall(r"[A-Za-z][A-Za-z0-9.+#-]*", value.lower()))
            else:
                body_lines.append(value)
            continue
        body_lines.append(URL_IN_TEXT_PATTERN.sub(" ", line))

    text = "\n".join(body_lines)
    # An all-caps token whose lowercase form is also used as an ordinary word
    # elsewhere in the same posting is that word, shouted ("NOTICE", "RISK").
    prose_words = set(re.findall(r"(?<![A-Za-z])[a-z][a-z]{2,}(?![A-Za-z])", text))
    matches = list(_JD_NAME_TOKEN.finditer(text))
    # Test the CLEANED token: _JD_NAME_TOKEN swallows trailing punctuation, so
    # a sentence-final "PLAZA." failed the all-caps test and broke the run it
    # belonged to — leaving "ROYAL BANK" as a harmless-looking pair of two.
    is_upper = [
        # "CO-OP" is shouted too; rejecting it split "YOUR NEXT CO-OP
        # PLACEMENT" into runs too short to read as a heading, and NEXT
        # reached Skills as a tool (2026-09-15).
        bool(re.fullmatch(r"[A-Z]{2,}(?:[-&][A-Z]+)*", m.group(0).strip(".,;:()[]{}'\"/-")))
        for m in matches
    ]

    def _space_joined(a: int, b: int) -> bool:
        # A bare ampersand keeps a heading running ("CHIEF LEGAL & ADMIN
        # OFFICE GRP" is five words, not two then three) — headings use "&",
        # tool lists use commas and slashes. "R&D" and "AT&T" are unaffected:
        # _JD_NAME_TOKEN includes "&", so they are single tokens, never a gap.
        gap = text[matches[a].end():matches[b].start()].strip()
        return is_upper[a] and is_upper[b] and gap in ("", "&")

    def _in_shouted_heading(i: int) -> bool:
        """A run of 3+ space-joined all-caps words is a heading, not tools.

        The GAP is what separates a heading from a list: "HTML, CSS" and
        "RDS / SQS" are comma- and slash-joined lists of real tools, while
        "CHIEF LEGAL ADMIN OFFICE GRP" and "ROYAL BANK PLAZA" are shouted
        headings. Keying on adjacency alone ate HTML, CSS, LAN, WAN, RDS,
        SQS, GIS, ESRI and RFIC; requiring a run of 3 rather than 2 keeps
        two-word tool names like "ESRI GIS".
        """
        if not is_upper[i]:
            return False
        low = high = i
        while low > 0 and _space_joined(low - 1, low):
            low -= 1
        while high + 1 < len(matches) and _space_joined(high, high + 1):
            high += 1
        return (high - low + 1) >= 3

    for i, match in enumerate(matches):
        raw_token = match.group(0)
        # "EMC/EMI", "SCADA/HMI", "BLS/ACLS": ask about each half, so a pair
        # the posting never writes out separately still yields both names.
        for token in (raw_token.split("/") if "/" in raw_token else [raw_token]):
            core = _jd_token_names_a_tool(token)
            if core is None:
                continue
            lowered = core.lower()
            if lowered in seen or f".{lowered}" in seen or lowered in anchor_lower or lowered in suppressed:
                continue
            if lowered in _SKIP_JD_INJECT or lowered in _DOMAIN_AMBIGUOUS:
                continue
            if not names_a_skill(core):
                continue
            if _in_shouted_heading(i) or (is_upper[i] and lowered in prose_words):
                continue
            # A shaped token already carried by a multi-word term pass 1
            # matched is the same claim twice: "ASME Y14.5" after "ASME Y14.5"
            # spends two of the model's injection slots on one standard.
            if any(
                re.search(rf"(?<![a-z0-9]){re.escape(lowered)}(?![a-z0-9])", prior)
                for prior in seen
                if " " in prior
            ):
                continue
            seen.add(lowered)
            tools.append(core)
    return tools


# Emphasis is a scanning aid: a recruiter's eye should land on a \textbf and
# hit a NAME every time. The grounding checks in validate_tailored_bullet prove
# the candidate really did the work — they never prove the bolded span names
# anything, so any ordinary word the entry happens to contain can carry bold.
# Found live (2026-08-11, City of Winnipeg "Technical Assistant" listing):
# \textbf{technical} twice and \textbf{CITY}, all three grounded in the entry's
# own canonical text, all three plain English. Words like these are demoted to
# plain text — the word stays, the emphasis goes — so what survives is only
# what is worth stopping on. Listed lowercase; matching is case-insensitive, so
# "Technical" and "CITY" are covered by the same entry.
_GENERIC_BOLD_WORDS = frozenset({
    "ability", "accuracy", "ai", "algorithm", "algorithms", "analysis",
    "analytics", "application", "applications", "architecture", "automation",
    "backend", "best practices", "board", "boards", "circuit", "circuits",
    "city", "collaboration", "communication", "company", "compliance",
    "customer", "customers", "data", "database", "databases", "debugging",
    "deployment", "deployments", "design", "development", "documentation",
    "documents", "efficiency", "electrical", "electronics", "engineer",
    "engineering", "equipment", "experience", "frontend", "fullstack",
    "hardware", "important", "infrastructure", "innovation", "integration",
    "integrations", "knowledge", "leadership", "maintenance", "management",
    "manufacturing", "method", "methods", "ml", "mobile", "model", "models",
    "network", "networking", "operations", "optimization", "performance",
    "pipeline", "pipelines", "platform", "platforms", "procedures",
    "process", "processes", "production", "productivity", "programming",
    "project", "projects", "quality", "reliability", "reporting", "reports",
    "requirements", "research", "safety", "scalability", "scripting",
    "security", "service", "services", "simulation", "skills", "software",
    "solution", "solutions", "specifications", "standards", "strategy",
    "support", "system", "systems", "team", "teams", "teamwork", "technical",
    "technologies", "technology", "test", "testing", "tests", "tooling",
    "tools", "training", "troubleshooting", "validation", "verification",
    "web", "workflow", "workflows",
})
