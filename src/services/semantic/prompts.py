"""Model identity, task prefixes and anchor texts for the nomic semantic engine."""
from __future__ import annotations

# ============================================================================
# Model IDs & Defaults
# ============================================================================
MODEL_ID = "nomic-embed-text-v1.5"
HF_MODEL_ID = "nomic-ai/nomic-embed-text-v1.5"
# Pinned: the trained heads in models/*/master_matryoshka_weights.pt were fit
# on embeddings from exactly this snapshot (live encode reproduces the
# training cache at cosine 1.0). An unpinned load follows the hub's main
# branch, and a silent upstream change would move every head's inputs.
# Checked 2026-09-22: this is still the head of main on the hub.
HF_MODEL_REVISION = "e9b6763023c676ca8431644204f50c2b100d9aab"

# Matryoshka dimension scaling (Nomic natively supports 768 down to 64)
MATRYOSHKA_DIMS: tuple[int, ...] = (768, 512, 384, 256, 128, 64)
MASTER_EMBEDDING_DIM: int = 768
DEFAULT_EMBEDDING_DIM = 384

# ============================================================================
# Nomic Native Task Types
# ============================================================================
TASK_SEARCH_DOC = "search_document"
TASK_SEARCH_QUERY = "search_query"
TASK_CLASSIFICATION = "classification"
TASK_CLUSTERING = "clustering"

# nomic-embed-text-v1.5 is trained with these prefixes; an unprefixed text
# is out of distribution. search_query/search_document are the asymmetric
# retrieval pair, classification feeds the trained heads, clustering is
# nomic's recommended task for grouping and semantic de-duplication.
PREFIX_SEARCH_DOC = "search_document: "
PREFIX_SEARCH_QUERY = "search_query: "
PREFIX_CLASSIFY = "classification: "
PREFIX_CLUSTER = "clustering: "

# ============================================================================
# Seniority Classification Anchors
# ============================================================================
SENIORITY_LABELS: tuple[str, ...] = ("intern", "newgrad", "junior", "mid", "senior", "staff")

SENIORITY_ANCHORS: dict[str, str] = {
    "intern": "Internship, co-op, student trainee, or apprentice position",
    "newgrad": "Entry-level software engineer, university graduate, or new grad role",
    "junior": "Junior developer or early career engineer with 1-2 years experience",
    "mid": "Mid-level software engineer, developer, or standard professional individual contributor",
    "senior": "Senior software engineer, technical lead, or experienced developer with 5+ years experience",
    "staff": "Staff engineer, principal architect, engineering director, VP, or executive leadership",
}

# ============================================================================
# Boilerplate & Noise Filtering Anchors
# ============================================================================
BOILERPLATE_ANCHOR = (
    "Equal opportunity employer, diversity statement, 401k retirement plans, "
    "health dental insurance, legal disclaimers, salary ranges, benefits blurb"
)
DUTY_ANCHOR = (
    "Core technical software development duties, coding responsibilities, "
    "system architecture, database maintenance, framework design"
)

# ============================================================================
# Technical Skill Extraction Concept Anchors
# ============================================================================
# Scored as a CONTRAST, never alone: measured on 100 held-out terms the skill
# anchor by itself separates skills from generic posting words at AUC ~0.6,
# while (skill - generic) reaches 0.77. The skill side names every discipline
# the channels watch, not only software -- the old software-only anchor
# ranked "Altium" and "GD&T" below "opportunity".
SKILL_ANCHOR = (
    "Technical skill, tool, or technology named in an engineering job posting: programming language, "
    "software framework, database, cloud platform, CAD or simulation software, lab instrument, "
    "hardware platform, circuit or PCB design tool, protocol, or engineering standard"
)
GENERIC_TERM_ANCHOR = (
    "Common English word from a job advertisement: company, team, benefits, location, "
    "soft skill, or application instruction"
)
