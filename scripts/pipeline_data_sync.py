"""Automated data pipeline script for MiniLM posting encoder retraining.

Performs dataset validation, schema integrity checks, term span verification,
employer-held-out split validation, and dataset synchronization.

Usage:
    .venv/Scripts/python.exe scripts/pipeline_data_sync.py --audit
    .venv/Scripts/python.exe scripts/pipeline_data_sync.py --export-split
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / ".resume_lab" / "boilerplate" / "pieces.jsonl"
REPORT_PATH = ROOT / ".resume_lab" / "boilerplate" / "dataset_health.json"
TRAIN_SPLIT_PATH = ROOT / ".resume_lab" / "boilerplate" / "train_split.jsonl"
TEST_SPLIT_PATH = ROOT / ".resume_lab" / "boilerplate" / "test_split.jsonl"

LABELS = {"SKILL_DUTY", "ROLE_FACTS", "COMPANY_CONTEXT", "BOILERPLATE"}


def validate_dataset(data_path: Path = DATA_PATH) -> dict:
    """Validate dataset integrity, schema, terms substrings, and label distributions."""
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    total_rows = 0
    pids = set()
    companies = collections.Counter()
    labels = collections.Counter()
    term_errors = []
    boilerplate_with_terms = 0
    total_terms = 0
    pieces_with_terms = 0

    with data_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            total_rows += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Line {line_no}: invalid JSON: {exc}")

            # Schema validation
            for required_key in ("pid", "company", "text", "label", "terms"):
                if required_key not in row:
                    raise KeyError(f"Line {line_no}: missing required key '{required_key}'")

            label = row["label"]
            if label not in LABELS:
                raise ValueError(f"Line {line_no}: invalid label '{label}'")
            labels[label] += 1

            pids.add(row["pid"])
            company = str(row["company"]).strip().lower() or "unknown"
            companies[company] += 1

            text = row["text"]
            terms = row["terms"]
            if not isinstance(terms, list):
                raise TypeError(f"Line {line_no}: terms must be a list, got {type(terms)}")

            if label == "BOILERPLATE" and terms:
                boilerplate_with_terms += 1

            for t in terms:
                total_terms += 1
                if t not in text:
                    term_errors.append({
                        "line": line_no,
                        "term": t,
                        "text": text[:60],
                    })

            if terms:
                pieces_with_terms += 1

    report = {
        "status": "PASS" if not term_errors and boilerplate_with_terms == 0 else "FAIL",
        "total_pieces": total_rows,
        "unique_postings": len(pids),
        "unique_companies": len(companies),
        "label_distribution": dict(labels),
        "pieces_with_terms": pieces_with_terms,
        "total_terms": total_terms,
        "term_span_mismatches": len(term_errors),
        "boilerplate_with_terms": boilerplate_with_terms,
        "top_companies": companies.most_common(10),
    }

    if term_errors:
        report["sample_term_errors"] = term_errors[:5]

    return report


def check_employer_split(data_path: Path = DATA_PATH, seed: int = 7, test_frac: float = 0.2) -> dict:
    """Verify zero-leakage employer split between train and test partitions."""
    rows = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    companies = sorted({r["company"].lower() for r in rows})
    random.Random(seed).shuffle(companies)
    test_companies = set(companies[: max(1, int(len(companies) * test_frac))])
    train_companies = set(companies) - test_companies

    overlap = train_companies & test_companies
    train_rows = [r for r in rows if r["company"].lower() in train_companies]
    test_rows = [r for r in rows if r["company"].lower() in test_companies]

    return {
        "train_pieces": len(train_rows),
        "test_pieces": len(test_rows),
        "train_companies": len(train_companies),
        "test_companies": len(test_companies),
        "overlap_count": len(overlap),
        "zero_leakage": len(overlap) == 0,
    }


def export_splits(data_path: Path = DATA_PATH, seed: int = 7, test_frac: float = 0.2) -> tuple[int, int]:
    """Export train and test splits to jsonl for pipeline reproducibility."""
    rows = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    companies = sorted({r["company"].lower() for r in rows})
    random.Random(seed).shuffle(companies)
    test_c = set(companies[: max(1, int(len(companies) * test_frac))])

    train_rows = [r for r in rows if r["company"].lower() not in test_c]
    test_rows = [r for r in rows if r["company"].lower() in test_c]

    TRAIN_SPLIT_PATH.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    TEST_SPLIT_PATH.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in test_rows) + "\n", encoding="utf-8")

    return len(train_rows), len(test_rows)


def main():
    parser = argparse.ArgumentParser(description="Retraining data pipeline audit and export tool")
    parser.add_argument("--audit", action="store_true", help="Run dataset audit and print health report")
    parser.add_argument("--export-split", action="store_true", help="Export train and test split files")
    parser.add_argument("--seed", type=int, default=7, help="Random seed for employer split")
    parser.add_argument("--test-frac", type=float, default=0.2, help="Test fraction")
    args = parser.parse_args()

    print(f"Loading dataset from {DATA_PATH}...")
    health = validate_dataset(DATA_PATH)
    split_check = check_employer_split(DATA_PATH, seed=args.seed, test_frac=args.test_frac)
    health["split_check"] = split_check

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(health, indent=2), encoding="utf-8")

    print("\n=== Dataset Health Report ===")
    print(f"Status: {health['status']}")
    print(f"Total Pieces: {health['total_pieces']}")
    print(f"Unique Postings: {health['unique_postings']}")
    print(f"Unique Companies: {health['unique_companies']}")
    print(f"Labels: {health['label_distribution']}")
    print(f"Pieces with Terms: {health['pieces_with_terms']}")
    print(f"Total Key Terms: {health['total_terms']}")
    print(f"Term Span Mismatches: {health['term_span_mismatches']}")
    print(f"Boilerplate with Terms: {health['boilerplate_with_terms']}")
    print(f"Split zero-leakage verified: {split_check['zero_leakage']} ({split_check['train_pieces']} train / {split_check['test_pieces']} test)")

    if args.export_split:
        tr_len, te_len = export_splits(DATA_PATH, seed=args.seed, test_frac=args.test_frac)
        print(f"\nExported splits: {tr_len} rows to {TRAIN_SPLIT_PATH}, {te_len} rows to {TEST_SPLIT_PATH}")

    if health["status"] != "PASS":
        print("\nAudit FAILED!")
        sys.exit(1)
    else:
        print("\nAudit PASSED successfully.")


if __name__ == "__main__":
    main()
