"""Comprehensive holistic benchmark and evaluation suite for the Nomic implementation.

Tests:
1. High-sample-size evaluation using real archived jobs from jobs.db (WAL mode ro).
2. Multi-dimensional correlation & monotonicity across all 6 Matryoshka widths (64..768).
3. Discriminative separation margin between matched domain and distractor jobs.
4. Cold-start vs warm-cache throughput and speedup measurements.
5. Modular input resilience: testing ArchivedJob instances, raw dicts, raw text strings, and ProfileSignal objects.
6. Actionable tailoring build plan precision.
"""
from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from services.semantic.engine import MATRYOSHKA_DIMS, get_semantic_engine
from services.job_match import ArchivedJob, ProfileEntry, ProfileSignal, judge_jobs_neural


DB_PATH = Path(__file__).resolve().parents[1] / "data" / "jba" / "jobs" / "jobs.db"


def load_real_archived_jobs(limit: int = 150) -> list[dict[str, Any]]:
    """Sample real archived postings from jobs.db in read-only mode."""
    if not DB_PATH.is_file():
        pytest.skip(f"jobs.db not found at {DB_PATH}")

    conn = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)
    try:
        cur = conn.cursor()
        cur.execute("SELECT data FROM jobs LIMIT ?", (limit * 2,))
        rows = cur.fetchall()
    finally:
        conn.close()

    valid_jobs: list[dict[str, Any]] = []
    for (row,) in rows:
        try:
            d = json.loads(row)
            if isinstance(d, dict) and d.get("title"):
                valid_jobs.append(d)
                if len(valid_jobs) >= limit:
                    break
        except Exception:
            continue
    return valid_jobs


# ----------------------------------------------------------------------------
# 1. High-Sample-Size Evaluation on Real Archived Data
# ----------------------------------------------------------------------------

def test_high_sample_size_real_jobs_execution():
    """Execute neural judge over a batch of 100+ real postings from jobs.db."""
    jobs = load_real_archived_jobs(limit=100)
    assert len(jobs) >= 50, f"Expected at least 50 real jobs, got {len(jobs)}"

    resume_text = (
        "Senior Software Engineer specializing in distributed backend systems, Python, "
        "PostgreSQL, microservices, cloud infrastructure, and REST API design."
    )

    t0 = time.perf_counter()
    verdicts, ranker = judge_jobs_neural(resume_text, jobs, dim=384)
    cold_time = time.perf_counter() - t0

    assert ranker == "ok:nomic-neural"
    assert verdicts is not None
    assert len(verdicts) == len(jobs)
    assert all(0.0 <= v.score <= 1.0 for v in verdicts.values())

    # Warm-cache second pass: should be substantially faster due to embedding cache
    t1 = time.perf_counter()
    verdicts_warm, ranker_warm = judge_jobs_neural(resume_text, jobs, dim=384)
    warm_time = time.perf_counter() - t1

    assert ranker_warm == "ok:nomic-neural"
    assert len(verdicts_warm) == len(jobs)
    # Warm pass must achieve substantial speedup
    assert warm_time <= cold_time * 0.5, f"Expected warm pass speedup! Cold: {cold_time:.2f}s, Warm: {warm_time:.2f}s"


# ----------------------------------------------------------------------------
# 2. Domain Discrimination & Semantic Separation Margin
# ----------------------------------------------------------------------------

def test_domain_separation_margin():
    """Verify in-domain technical roles clearly separate from out-of-domain distractors."""
    embedded_signal = ProfileSignal(
        profile_key="embedded_engineer",
        anchors=("c", "c++", "stm32", "freertos", "rtos", "firmware", "microcontroller"),
        role_terms=("embedded systems engineer", "firmware developer"),
        seniority="student",
        locations=("toronto",),
        document_text="Embedded firmware engineer with hands-on C and C++ experience on STM32 microcontrollers, FreeRTOS, and device drivers.",
        entries=(
            ProfileEntry(
                entry_id="proj-flight-controller",
                title="STM32 Drone Controller",
                text="Designed and implemented low-level C firmware for an STM32F4 microcontroller.",
                anchors=("c", "stm32", "freertos"),
            ),
        ),
    )

    in_domain_jobs = [
        ArchivedJob(
            title="Firmware Engineering Intern",
            company="Robotics Corp",
            location="Toronto, ON",
            link="https://x/1",
            site_label="Lever",
            date_posted="2026-09-20",
            description="Develop low-level C device drivers, peripheral buses, and FreeRTOS tasks for microcontrollers.",
        ),
        ArchivedJob(
            title="Embedded Software Developer",
            company="Autonomous Systems",
            location="Toronto, ON",
            link="https://x/2",
            site_label="Greenhouse",
            date_posted="2026-09-20",
            description="Write modern C++ and C firmware for embedded ARM processors and test hardware bring-up.",
        ),
    ]

    out_of_domain_jobs = [
        ArchivedJob(
            title="Registered Nurse - ICU",
            company="General Hospital",
            location="Toronto, ON",
            link="https://x/3",
            site_label="Workday",
            date_posted="2026-09-20",
            description="Provide patient acute care, medication administration, and vital signs monitoring.",
        ),
        ArchivedJob(
            title="Commercial Landscape Laborer",
            company="Lawn Masters",
            location="Toronto, ON",
            link="https://x/4",
            site_label="Indeed",
            date_posted="2026-09-20",
            description="Operate heavy commercial mowing equipment and weed trimmers for municipal parks.",
        ),
    ]

    all_jobs = in_domain_jobs + out_of_domain_jobs
    verdicts, ranker = judge_jobs_neural(embedded_signal, all_jobs, dim=384)

    assert ranker == "ok:nomic-neural"
    assert verdicts is not None

    in_domain_scores = [verdicts[0].score, verdicts[1].score]
    out_domain_scores = [verdicts[2].score, verdicts[3].score]

    mean_in = np.mean(in_domain_scores)
    mean_out = np.mean(out_domain_scores)
    margin = mean_in - mean_out

    # Separation margin between embedded tech and medical/landscaping must be wide (>= 0.25)
    assert margin >= 0.25, f"Expected margin >= 0.25, got {margin:.3f} (In: {mean_in:.3f}, Out: {mean_out:.3f})"
    assert in_domain_scores[0] > out_domain_scores[0]
    assert in_domain_scores[1] > out_domain_scores[1]

    # In-domain jobs must receive the matching build plan entry
    assert "proj-flight-controller" in verdicts[0].entries
    assert "proj-flight-controller" in verdicts[1].entries
    assert "proj-flight-controller" not in verdicts[2].entries
    assert "proj-flight-controller" not in verdicts[3].entries


# ----------------------------------------------------------------------------
# 3. Matryoshka Consistency Across All 6 Dimensions
# ----------------------------------------------------------------------------

def test_matryoshka_ranking_correlation_across_dimensions():
    """Verify rank consistency across 768, 512, 384, 256, 128, and 64 dimensions."""
    resume = "Machine Learning Engineer with deep PyTorch, transformer models, and Python experience."
    test_jobs = [
        ArchivedJob(title="ML Engineer", company="AI Lab", location="Remote", link="https://x/1", site_label="A", date_posted="2026-09-20", description="Train large language models with PyTorch and distributed clusters."),
        ArchivedJob(title="Backend Dev", company="Tech Co", location="Remote", link="https://x/2", site_label="B", date_posted="2026-09-20", description="Python and Django microservices development."),
        ArchivedJob(title="Accountant", company="Audit Firm", location="Remote", link="https://x/3", site_label="C", date_posted="2026-09-20", description="Tax returns and QuickBooks accounting."),
    ]

    scores_by_dim: dict[int, list[float]] = {}
    for d in MATRYOSHKA_DIMS:
        verdicts, _ = judge_jobs_neural(resume, test_jobs, dim=d)
        assert verdicts is not None
        scores_by_dim[d] = [verdicts[i].score for i in range(len(test_jobs))]

    # In all dimensions: ML Engineer > Backend Dev > Accountant
    for d, s in scores_by_dim.items():
        assert s[0] > s[1] > s[2], f"Ranking inverted at dim {d}: {s}"


# ----------------------------------------------------------------------------
# 4. Input Modularity & Accessibility
# ----------------------------------------------------------------------------

def test_judge_jobs_neural_input_modularity():
    """Verify judge_jobs_neural seamlessly handles dicts, strings, and instances."""
    # A. String signal + dict jobs
    dict_jobs = [
        {"title": "DevOps Engineer", "company": "Cloud Corp", "location": "Remote", "description": "Manage Kubernetes clusters, Terraform, and CI/CD pipelines."},
        {"title": "Pastry Chef", "company": "Bakery", "location": "Remote", "description": "Bake croissants and artisan breads."},
    ]
    v_dict, r_dict = judge_jobs_neural("DevOps specialist with Kubernetes and Terraform experience.", dict_jobs)
    assert r_dict == "ok:nomic-neural"
    assert v_dict is not None
    assert v_dict[0].score > v_dict[1].score

    # B. Dict signal + ArchivedJob
    dict_signal = {
        "profile_key": "web_dev",
        "document_text": "Frontend developer experienced with React, TypeScript, and Tailwind CSS.",
    }
    obj_jobs = [
        ArchivedJob(title="Frontend Developer", company="SaaS Co", location="Remote", link="https://x/1", site_label="A", date_posted="2026-09-20", description="Build responsive React and TypeScript interfaces."),
    ]
    v_obj, r_obj = judge_jobs_neural(dict_signal, obj_jobs)
    assert r_obj == "ok:nomic-neural"
    assert v_obj is not None
    assert v_obj[0].score >= 0.50
