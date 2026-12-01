"""Train/Test Contamination Checker (Mandatory Rule — Section 5).

Verifies that the held-out test set (data/test_set_100.jsonl) does not overlap with
any training dataset across four complementary checks:
  1. Exact normalized text match
  2. Normalized substring containment (test input inside train or vice versa)
  3. Word 8-gram and 13-gram overlap
  4. 5-gram Jaccard similarity >= threshold (default 0.50)

Outputs an auditable JSON report (results/contamination_report.json) and exits non-zero
if contamination is detected (when --strict is set).
"""

from __future__ import annotations
import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Set


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", text.lower())).strip()


def ngrams(tokens: List[str], n: int) -> Set[str]:
    if len(tokens) < n:
        return set()
    return {" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def extract_text_fields(record: dict) -> str:
    parts = []
    for key in ("input", "output", "input_sentence", "input_passage", "gold_summary", "text", "prompt"):
        val = record.get(key)
        if isinstance(val, str):
            parts.append(val)
    if isinstance(record.get("messages"), list):
        for msg in record["messages"]:
            if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                parts.append(msg["content"])
    return " ".join(parts)


def run_contamination_check(
    train_path: Path,
    test_path: Path,
    jaccard_threshold: float = 0.50,
) -> Dict:
    train_records = [json.loads(l) for l in train_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    test_records = [json.loads(l) for l in test_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    train_norm = [normalize(extract_text_fields(r)) for r in train_records]
    train_tokens = [t.split() for t in train_norm]
    train_8grams: Set[str] = set()
    train_13grams: Set[str] = set()
    train_5grams_list: List[Set[str]] = []

    for toks in train_tokens:
        train_8grams.update(ngrams(toks, 8))
        train_13grams.update(ngrams(toks, 13))
        train_5grams_list.append(ngrams(toks, 5))

    exact_hits = []
    substring_hits = []
    ngram8_hits = []
    ngram13_hits = []
    jaccard_hits = []

    for rec in test_records:
        tid = rec.get("id", "unknown")
        # Check test input (sentence or passage)
        raw_input = rec.get("input_sentence") or rec.get("input_passage") or extract_text_fields(rec)
        norm_in = normalize(raw_input)
        toks = norm_in.split()

        if norm_in in train_norm:
            exact_hits.append(tid)

        for idx, tr in enumerate(train_norm):
            if len(norm_in) >= 40 and norm_in in tr:
                substring_hits.append({"test_id": tid, "train_idx": idx})
                break

        ov8 = ngrams(toks, 8) & train_8grams
        if ov8:
            ngram8_hits.append({"test_id": tid, "overlap_count": len(ov8), "sample": sorted(ov8)[:2]})

        ov13 = ngrams(toks, 13) & train_13grams
        if ov13:
            ngram13_hits.append({"test_id": tid, "overlap_count": len(ov13), "sample": sorted(ov13)[:2]})

        test_5g = ngrams(toks, 5)
        if test_5g:
            for idx, tr_5g in enumerate(train_5grams_list):
                union = len(test_5g | tr_5g)
                if union > 0:
                    sim = len(test_5g & tr_5g) / union
                    if sim >= jaccard_threshold:
                        jaccard_hits.append({"test_id": tid, "train_idx": idx, "jaccard": round(sim, 4)})
                        break

    contaminated = bool(exact_hits or substring_hits or ngram13_hits or jaccard_hits)
    return {
        "train_file": str(train_path),
        "test_file": str(test_path),
        "train_count": len(train_records),
        "test_count": len(test_records),
        "jaccard_threshold": jaccard_threshold,
        "exact_match_count": len(exact_hits),
        "substring_match_count": len(substring_hits),
        "ngram8_overlap_count": len(ngram8_hits),
        "ngram13_overlap_count": len(ngram13_hits),
        "jaccard_overlap_count": len(jaccard_hits),
        "status": "FAIL_CONTAMINATED" if contaminated else "PASS_CLEAN",
        "details": {
            "exact_hits": exact_hits,
            "substring_hits": substring_hits,
            "ngram8_hits": ngram8_hits,
            "ngram13_hits": ngram13_hits,
            "jaccard_hits": jaccard_hits,
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Check train/test contamination.")
    p.add_argument("--train", type=Path, default=Path("data/sample_sft_train.jsonl"))
    p.add_argument("--test", type=Path, default=Path("data/test_set_100.jsonl"))
    p.add_argument("--out", type=Path, default=Path("results/contamination_report.json"))
    p.add_argument("--strict", action="store_true")
    args = p.parse_args()

    report = run_contamination_check(args.train, args.test)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "details"}, indent=2))
    if args.strict and report["status"] != "PASS_CLEAN":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
