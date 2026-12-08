"""Posting text before it reaches a prompt: how much usable description a
scrape returned, boilerplate and ATS plumbing removal, and the excerpt the
writer sees.
"""

from __future__ import annotations

import re

from services.resumes.posting_classifier import (
    retain_resume_relevant_text,
)


# Character budget for the job-description excerpt inside prompts. Kept at
# 4500 because the whole prompt must fit Groq's 24k ceiling and
# _truncate_prompt_for_provider cuts from the END — where the output-format
# rules live — so inflating the excerpt risks losing the JSON contract.
JOB_DESCRIPTION_EXCERPT_CHARS = 4500


# Below this much real posting body, "tailoring" is guesswork off the job
# title. Observed on a Glassdoor listing whose scrape returned nothing but the
# metadata header, where the build still reported "14 bullets, 10 tailored" —
# ten bullets rewritten toward a posting the model had never seen.
THIN_JOB_DESCRIPTION_CHARS = 400


def usable_job_description_chars(description: str) -> int:
    """Length of the real posting body, ignoring the scraper's metadata header.

    A description that is only "Source site: …/Posting URL: …/Title: …" is
    ~200 characters of plumbing and zero characters of job, so raw ``len()``
    cannot tell a thin scrape from a short posting.
    """
    body: list[str] = []
    for line, header in _listing_lines(description or ""):
        if not line.strip():
            continue
        if header:
            # Only the description label carries body text worth counting;
            # the title is what the thin-scrape case already has.
            if header.group(1).lower() == "description":
                body.append(header.group(2))
            continue
        body.append(line)
    return len(URL_IN_TEXT_PATTERN.sub(" ", " ".join(body)).strip())


_REQUIREMENT_SEGMENT_PATTERN = re.compile(
    r"requir|qualif|skill|proficien|experience (?:with|in)|must[- ]have"
    r"|nice[- ]to[- ]have|familiar|degree|years of|knowledge of|competenc",
    re.IGNORECASE,
)


_EEO_EMPLOYER = re.compile(
    r"\b([A-Z][\w&.-]*(?: [A-Z][\w&.-]*){0,3}) is (?:an? |proud to be an? )?equal (?:employment )?opportunity"
)


#: "Powered by JazzHR 474VKBnjZW" -- the ATS vendor's footer and its tracking
#: id. Anchored on the vendor NAME, never on "powered by" alone: 25 of 1,302
#: harvested descriptions match the bare phrase and they include real job text
#: like "powered by our electricity", which must survive (2026-09-16).
#: The vendor list is the scraper's own, not one hand-copied from the postings
#: that happened to be looked at: data/dead_slugs/<vendor>.json is the
#: authoritative set this bot already tracks. Hardcoding the handful of names
#: seen during one investigation let "Powered by Oracle <trackingid>" through
#: while JazzHR was caught, even though oracle.json sits in that directory.
ATS_VENDOR_NAMES = (
    "applicantpro", "ashby", "bamboohr", "breezy", "greenhouse", "icims",
    "jazzhr", "jobvite", "lever", "oracle", "paylocity", "personio",
    "recruitee", "rippling", "smartrecruiters", "teamtailor", "workable",
    "workday", "taleo", "myworkdayjobs", "ukg", "ultipro", "adp", "eightfold",
    "gem", "manatal", "pinpoint",
)


_ATS_FOOTER = re.compile(
    r"(?i)powered by\s+(?:" + "|".join(ATS_VENDOR_NAMES) + r")\b\S*(?:\s+[A-Za-z0-9]{5,})?"
)


#: The job board's own metadata block, which the scrape flattens into the end of
#: the description: "Seniority level Not Applicable Employment type Full-time
#: Job function Quality Assurance Industries Appliances, Electrical, and
#: Electronics Manufacturing". Present in 4.7% of 1,302 harvested descriptions.
#: The Industries VALUE was bolded into a rendered bullet as a domain the
#: candidate claimed expertise in ("...quality control metrics for
#: \textbf{Appliances,} Electrical, and Electronics Manufacturing", 2026-09-16).
#: Anchored to the trailing block so a posting that uses the words in real prose
#: ("this is a senior level role") is untouched.
_BOARD_META_FOOTER = re.compile(
    r"(?i)\s*Seniority level\b.{0,500}$"
)


# Boilerplate families identified empirically (2026-09-16) by counting how
# many DISTINCT COMPANIES repeat each sentence across 1,281 harvested Discord
# postings. Counting companies rather than postings matters: one employer
# posting 40 near-identical roles would otherwise look like boilerplate.
#
# These run BEFORE the MiniLM classifier, not instead of it. Scored against
# the deployed posting_encoder, only the EEO family clears the 0.70
# threshold (p=0.888); accommodation lands at 0.578, apply-anyway at 0.46-0.50,
# "only those selected" is called COMPANY_CONTEXT at 0.380 and the AI-screening
# disclosure SKILL_DUTY at 0.437. Dropping the rules for the model alone
# therefore let four of the five families straight back into the prompt the
# LLM reads and into _extract_jd_tools. The model still earns its keep on the
# long tail no rule enumerates; the rules pin down the fixed-phrasing families
# the model is soft on.
#
# Each cue must identify the family by wording no real requirement sentence
# uses -- "do not meet all", "replace human judgment", "only those selected"
# -- because a whole sentence is dropped on a match.
_BOILERPLATE_FAMILY_CUES = tuple(re.compile(pattern, re.I) for pattern in (
    # Perks and benefits runs. Scrapers flatten these into one long line with
    # no sentence punctuation, so a company name inside one ("GEI University
    # (GEIU) with Continuing Education Assistance") reads to the tool
    # extractor exactly like a capitalised product name.
    r"\b(?:cell\s+phone|clothing|wellness|fitness|commuter|tuition)\s+(?:stipend|allowance|reimbursement|subsid)",
    r"\bcontinuing\s+education\s+assistance\b",
    r"\b(?:tuition|education)\s+reimbursement\b",
    r"\bhybrid\s+work\s+schedule",
    r"\bpaid\s+(?:time\s+off|parental\s+leave|vacation|holidays)\b",
    r"\b401\s?\(?k\)?|\brrsp\b|\bresp\b",
    r"\b(?:health|medical|dental|vision)\s*(?:,|and|&|/)?\s*(?:dental|vision|medical|insurance|benefits)\b",
    r"\bemployee\s+assistance\s+program\b",
    # Export-control and statute recitals. These name laws, not tools, but
    # "(EAR)" and "8 U.S.C." are shaped exactly like the acronyms the tool
    # extractor is looking for.
    r"\bexport\s+(?:control|administration\s+regulations)\b",
    r"\b(?:itar|ear)\s+(?:regulations|controlled|restrictions)\b",
    r"\b\d+\s*u\.?\s?s\.?\s?c\.?(?:\s|$)",
    r"\bprotected\s+individuals?\b",
    # Equal-opportunity / non-discrimination statements.
    r"equal\s+(?:employment\s+)?opportunit(?:y|ies)\s+(?:employer|workplace|provider)",
    r"without\s+regard\s+to\s+(?:age|race|gender|sex|ancestry|citizenship|colou?r|religion|national)",
    r"\bcommitted\s+to\s+(?:building\s+|fostering\s+|creating\s+)?(?:an?\s+)?(?:diverse|inclusive|equitable)\b",
    # The standalone diversity statement. Named as a noun phrase it is always
    # a values blurb, never a duty, and "Diversity & Inclusion is part of our
    # DNA." is what put DNA on a rendered resume as a claimed tool.
    r"\bdiversity\s*(?:,\s*equity\s*)?(?:,|&|and)\s*inclusion\b",
    r"\bwe\s+(?:celebrate|embrace|value|champion)\s+diversity\b",
    # Accommodation notices.
    r"accommodat\w*\b[^.!?]{0,140}\b(?:request|selection\s+process|recruitment\s+process|application\s+process|disabilit)",
    r"\b(?:request|require|need)\w*\s+(?:an?\s+)?accommodation",
    # "Apply even if you do not tick every box" encouragement.
    r"\bdo\s*n[o’\']?t\s+meet\s+(?:all|every|100)",
    r"\b\d{2,3}\s?%\s+of\s+the\s+(?:criteria|qualifications|requirements)",
    r"\bstudies\s+have\s+shown\s+that\s+(?:many\s+)?(?:applicants|candidates|women|people)",
    r"\bencourage\s+you\s+to\s+apply\s+(?:even\s+)?if\b",
    # "Only those selected will be contacted" / thank-you closers.
    r"\bonly\s+those\s+(?:candidates\s+|applicants\s+)?(?:selected|shortlisted|chosen)\b",
    r"\bthank\s+all\s+(?:applicants|candidates)\s+for\b",
    # AI-screening disclosures (new family, spreading since mid-2026).
    r"\breplace\s+human\s+judg",
    r"\bhiring\s+decisions\s+(?:are|remain)\b[^.!?]{0,60}\bhumans?\b",
    r"\b(?:ai|artificial\s+intelligence)\b[^.!?]{0,80}\b(?:screen|assess|evaluat|review)\w*\s+(?:your\s+)?applicat",
))


# The negative lookbehind keeps a dotted acronym in one piece: without it
# "Protected individuals under 8 U.S.C. apply." split after "U.S.C.", and
# scrubbing the statute clause left a bare "apply." behind.
#
# A line break ends a sentence too. Bullet lists rarely carry full stops, so
# without it a whole list read as ONE sentence, and a single "paid time off"
# bullet deleted every requirement above it: Robinhood's "Swift ... UIKit ...
# Core Animation" list went whole. On 304 held-out postings this scrub was
# removing 6.5% of the content characters before any model saw them
# (scripts/posting_terms_e2e.py, 2026-10-07).
_SENTENCE_BREAK = re.compile(r"(?<![A-Z]\.[A-Z]\.)(?<=[.!?])\s+|[ \t]*\n\s*")


# Clause openers a boilerplate tail can hide behind inside a flattened run:
# "... Open source projects Applicants : Qualcomm is an equal opportunity
# employer."  Cutting from the colon keeps the requirements in front of it.
_CLAUSE_BREAKS = ".;:\u2022"


def _scrub_boilerplate_families(text: str) -> str:
    """Cut known boilerplate families out, keeping the posting's own text.

    Deletes a whole sentence when the cue is the sentence, and only the tail
    when the cue sits behind a clause boundary -- the case scrapers create by
    flattening a requirements list and its closing EEO line into one
    sentence. A sentence no cue matches is never touched, so a description
    carrying no boilerplate comes back byte-identical.
    """
    cuts: list[tuple[int, int]] = []
    position = 0
    breaks = [*_SENTENCE_BREAK.finditer(text), None]
    for separator in breaks:
        end = separator.start() if separator is not None else len(text)
        sentence = text[position:end]
        found = [
            match.start()
            for match in (cue.search(sentence) for cue in _BOILERPLATE_FAMILY_CUES)
            if match
        ]
        if found:
            first = min(found)
            boundary = max(sentence.rfind(character, 0, first) for character in _CLAUSE_BREAKS)
            if boundary < 0:
                cuts.append((position, end))
            else:
                # Take the opener with the tail. A colon or bullet only
                # introduced the boilerplate ("Applicants :"), so leaving it
                # behind hangs punctuation off the end of real text; a full
                # stop ends the clause in front and stays.
                cut_from = boundary + 1 if sentence[boundary] == "." else boundary
                while cut_from > 0 and sentence[cut_from - 1].isspace():
                    cut_from -= 1
                cuts.append((position + cut_from, end))
        if separator is None:
            break
        position = separator.end()
    if not cuts:
        return text
    kept: list[str] = []
    cursor = 0
    for cut_start, cut_end in cuts:
        kept.append(text[cursor:cut_start])
        cursor = cut_end
    kept.append(text[cursor:])
    # Only reached when something was removed: the separators on both sides
    # of a deleted sentence would otherwise leave a double space behind.
    return re.sub(r"[ \t]{2,}", " ", "".join(kept)).strip()


def strip_listing_plumbing(text: str, *, drop_company_context: bool = False) -> str:
    """Remove scrape artifacts, then let the posting head judge content."""
    from services.resumes import posting_terms

    scrubbed = _scrub_listing_plumbing(text)
    # With the term tagger deployed, a posting's encoder pass is the tagger's:
    # it leaves the pooled vectors the posting head reads below in the engine
    # cache, and the JD tool picks later in the build read its spans back. In
    # the other order a build encoded the posting three times (~2 s each on
    # the bot's CPU). Without a tagger this returns at once.
    posting_terms.posting_terms(scrubbed)
    return retain_resume_relevant_text(scrubbed, drop_company_context=drop_company_context)


def _scrub_listing_plumbing(text: str) -> str:
    """Scrape artifacts out (URLs, ATS and board footers, postcodes, boilerplate families); no model."""
    text = URL_IN_TEXT_PATTERN.sub(" ", "\n".join(
        line for line in text.splitlines()
        if not re.match(r"\s*(?:Source site|Posting URL|Apply URL)\s*:", line, re.I)
    ))
    text = _ATS_FOOTER.sub(" ", text)
    text = _BOARD_META_FOOTER.sub(" ", text)
    # Boilerplate removal used to live only in _extract_jd_tools, so it
    # protected the TOOL LIST and nothing else: the prompt the model reads to
    # write bullets still carried every EEO, perks and accommodation sentence.
    # Doing it here covers both callers.
    #
    # It does NOT buy the excerpt more requirement text, which is the obvious
    # thing to assume: measured over 200 postings, excerpts went 3457 -> 3405
    # chars and requirement segments 4.92 -> 4.91, with 7 postings gaining and
    # 7 losing. Most descriptions already fit under the excerpt budget, so
    # freeing space adds nothing. The benefit is less noise in the prompt, not
    # more signal (2026-09-16).
    # Boilerplate removal used to live only in _extract_jd_tools, so it
    # protected the TOOL LIST and nothing else: the prompt the model reads to
    # write bullets still carried every EEO, perks and accommodation sentence,
    # and those sentences also competed for the description excerpt's character
    # budget against the requirement text the tailoring actually needs. Doing it
    # here covers both callers.
    # Contact footers: "ON L5L 0B9" put "L5L" on a resume as a tool.
    text = re.sub(r"\b[A-Z]\d[A-Z] ?\d[A-Z]\d\b|\S+@\S+\.\w+", " ", text).strip()
    return _scrub_boilerplate_families(text)


def excerpt_job_description(
    description: str, limit: int = JOB_DESCRIPTION_EXCERPT_CHARS, *, drop_company_context: bool = False
) -> str:
    """Budgeted excerpt that keeps requirement text from beyond the head cut.

    Descriptions arrive whitespace-flattened and head-truncated upstream
    (compact_job_description caps at 7000 chars); a plain head slice at 4500
    then drops the tail — which is where postings usually put the
    requirements/qualifications lists the tailoring most needs. Under the
    same budget, spend ~55% on the head and the rest on requirement-shaped
    sentences salvaged from the truncated portion.
    """
    description = strip_listing_plumbing(description, drop_company_context=drop_company_context)
    if len(description) <= limit:
        return description

    head_budget = (limit * 11) // 20
    boundary = description.rfind(". ", 0, head_budget)
    cut = boundary + 1 if boundary > head_budget // 2 else head_budget
    head = description[:cut].rstrip()

    marker = " [...] "
    remaining = limit - len(head) - len(marker)
    tail_segments: list[str] = []
    used = 0
    if remaining > 80:
        for segment in re.split(r"(?<=[.!?])\s+", description[cut:]):
            segment = segment.strip()
            if not segment or not _REQUIREMENT_SEGMENT_PATTERN.search(segment):
                continue
            cost = len(segment) + 1
            if used + cost > remaining:
                continue
            tail_segments.append(segment)
            used += cost

    if not tail_segments:
        return description[:limit].rstrip()
    return head + marker + " ".join(tail_segments)


_LISTING_STOPWORDS = frozenset(
    """the and for with you your our are will this that from have has been being to of in on at by as or an a is it we
    they them their its be can may must should would could who what when where how why not no yes all any each more
    most other some such than then work working job role position candidate candidates team teams company companies
    apply application applicants experience experiences years responsibilities requirements qualifications preferred
    required skills skill ability able strong excellent good great new about into within across per including include
    includes also both while during under over between please status equal employment opportunity opportunities
    employer veteran disability gender race religion orientation accommodation accommodations intern internship co-op
    coop student students summer fall winter spring join environment benefits salary location remote hybrid onsite
    full-time part-time hours week weeks month months day days looking seeking ideal successful support supporting
    provide providing ensure ensuring develop developing development related relevant various through using level
    degree bachelor master university college program field area areas duties tasks
    posting postings read reading please carefully submit submitted submitting note notes
    everyone everybody people together talent growth community trust firm culture inclusive
    diverse diversity belonging mission values vision passion passionate excited exciting
    opportunity awaits welcome welcoming committed commitment thrive succeed success
    information email emails full max maximum minimum considered consideration resumes
    resume cover letter letters deadline deadlines interview interviews transcript
    transcripts eligible eligibility deemed selected candidates
    avec pour dans notre votre vous nous sont être etre cette celles ceux aux par plus tout tous toute toutes comme
    ainsi afin chez sous entre aussi leur leurs elle elles vos ils mais fait faire sans autres autre bien très tres
    sera seront doit devra devrez poste emploi équipe equipe stagiaire stage candidat candidats candidate candidature
    exigences compétences competences expérience expériences connaissances milieu travail journée langue français
    francais anglais veuillez développement developpement déveloper travailler titre lieu heures semaine semaines
    salaire avantages télétravail teletravail""".split()
)


# The scraper prefixes every description with these metadata lines.
LISTING_METADATA_LINE_PATTERN = re.compile(
    r"^\s*(Source site|Posting URL|Apply URL|Title|Company|Location|Description)\s*:\s*(.*)$",
    re.IGNORECASE,
)


def _listing_lines(text: str):
    """(line, metadata-header match) pairs. Headers end at "Description:" -- a
    flattened body opening "Location: Calgary HQ ..." is body, not a header."""
    in_body = False
    for line in text.splitlines():
        header = None if in_body else LISTING_METADATA_LINE_PATTERN.match(line)
        in_body = in_body or bool(header and header.group(1).lower() == "description")
        yield line, header


URL_IN_TEXT_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)


# Dates and postings' season words are never resume vocabulary, but they are
# frequent and title-weighted enough to crowd out the real terms.
_LISTING_CALENDAR_WORDS = frozenset(
    """january february march april june july august september october november december
    jan feb mar apr jun jul aug sept sep oct nov dec monday tuesday wednesday thursday
    friday saturday sunday janvier fevrier février mars avril juin juillet aout août
    septembre octobre novembre decembre décembre""".split()
)
