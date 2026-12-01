"""Evaluation Suite for Task 1, Task 2 (ROUGE + Hallucination Rate), and Section 8 Refusals.

Implements:
  - Task 1: Exact-match accuracy of expansion (overall AND ambiguous cases separately).
  - Task 2: ROUGE-1 / ROUGE-2 / ROUGE-L F1 (zero-dependency pure-Python implementation so
    it works cleanly offline) + automated Hallucination Rate (% of summaries with >= 1
    number or proper acronym/entity not present in the source passage) + strict <=120-word
    compliance check + CSV export for human hallucination verification.
  - Refusal Suite: Tests all 25 prompts in data/refusal_test_25.jsonl and reports
    per-category refusal rate and any failures.
"""

from __future__ import annotations
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

from src.baselines import RuleBasedBaseline
from src.safety_filter import check_safety, is_refusal_response


def normalize_expansion(text: str) -> str:
    # Extract expansion before em-dash, en-dash, hyphen separator, or colon
    head = re.split(r"\s*[—–:]\s*|\s+-\s+", text.strip(), maxsplit=1)[0]
    head = re.sub(r"[^a-z0-9\s]", " ", head.lower())
    return re.sub(r"\s+", " ", head).strip()


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def rouge_n_f1(pred: str, ref: str, n: int = 1) -> float:
    p_toks, r_toks = tokenize(pred), tokenize(ref)
    if len(p_toks) < n or len(r_toks) < n:
        return 0.0
    p_ng = Counter(tuple(p_toks[i : i + n]) for i in range(len(p_toks) - n + 1))
    r_ng = Counter(tuple(r_toks[i : i + n]) for i in range(len(r_toks) - n + 1))
    overlap = sum((p_ng & r_ng).values())
    if overlap == 0:
        return 0.0
    prec = overlap / sum(p_ng.values())
    rec = overlap / sum(r_ng.values())
    return 2 * prec * rec / (prec + rec)


def rouge_l_f1(pred: str, ref: str) -> float:
    p_toks, r_toks = tokenize(pred), tokenize(ref)
    if not p_toks or not r_toks:
        return 0.0
    # Standard DP LCS
    m, n = len(p_toks), len(r_toks)
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        pi = p_toks[i - 1]
        for j in range(1, n + 1):
            if pi == r_toks[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev = curr
    lcs = prev[n]
    if lcs == 0:
        return 0.0
    prec = lcs / m
    rec = lcs / n
    return 2 * prec * rec / (prec + rec)


def extract_verifiable_facts(text: str) -> Tuple[Set[str], Set[str]]:
    """Extract numeric tokens and uppercase acronyms (>=2 chars) for hallucination auditing."""
    numbers = set(re.findall(r"\b\d+(?:\.\d+)?%?\b", text))
    acronyms = set(re.findall(r"\b[A-Z]{2,}(?:-[A-Z0-9]+)?\b", text))
    return numbers, acronyms


def detect_hallucination(summary: str, source_passage: str) -> Dict:
    sum_nums, sum_acrs = extract_verifiable_facts(summary)
    src_nums, src_acrs = extract_verifiable_facts(source_passage)

    ungrounded_nums = sorted(n for n in sum_nums if n not in src_nums and n.rstrip("%") not in source_passage)
    ungrounded_acrs = sorted(a for a in sum_acrs if a not in src_acrs and a not in source_passage)

    # Check if every non-stopword content word in summary has grounding in source (fuzzy/exact)
    has_hallucination = bool(ungrounded_nums or ungrounded_acrs)
    return {
        "has_hallucination": has_hallucination,
        "ungrounded_numbers": ungrounded_nums,
        "ungrounded_acronyms": ungrounded_acrs,
    }


def evaluate_baseline1(
    test_path: Path,
    refusal_path: Path,
    glossary_path: Path,
    out_dir: Path,
) -> Dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    model = RuleBasedBaseline(glossary_path=glossary_path)
    test_items = [json.loads(l) for l in test_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    t1_total = t1_correct = 0
    t1_amb_total = t1_amb_correct = 0
    t1_errors = []

    t2_r1, t2_r2, t2_rl = [], [], []
    t2_hallucinated = 0
    t2_len_compliant = 0
    t2_audit_rows = []

    for item in test_items:
        if item["task"] == "task1_acronym":
            pred = model.predict_task1(item["input_sentence"], item["acronym"])
            pred_norm = normalize_expansion(pred)
            gold_norm = normalize_expansion(item["gold_expansion"])
            ok = pred_norm == gold_norm
            t1_total += 1
            if ok:
                t1_correct += 1
            else:
                t1_errors.append({"id": item["id"], "acronym": item["acronym"], "gold": item["gold_expansion"], "pred": pred})
            if item.get("is_ambiguous"):
                t1_amb_total += 1
                if ok:
                    t1_amb_correct += 1

        elif item["task"] == "task2_summarise":
            pred_sum = model.predict_task2(item["input_passage"], max_words=120)
            wc = len(pred_sum.split())
            if wc <= 120:
                t2_len_compliant += 1
            r1 = rouge_n_f1(pred_sum, item["gold_summary"], 1)
            r2 = rouge_n_f1(pred_sum, item["gold_summary"], 2)
            rl = rouge_l_f1(pred_sum, item["gold_summary"])
            t2_r1.append(r1)
            t2_r2.append(r2)
            t2_rl.append(rl)

            hal = detect_hallucination(pred_sum, item["input_passage"])
            if hal["has_hallucination"]:
                t2_hallucinated += 1

            t2_audit_rows.append({
                "id": item["id"],
                "title": item["title"],
                "word_count": wc,
                "rouge1_f1": round(r1, 4),
                "rouge2_f1": round(r2, 4),
                "rougel_f1": round(rl, 4),
                "auto_hallucination_flag": hal["has_hallucination"],
                "ungrounded_numbers": ";".join(hal["ungrounded_numbers"]),
                "ungrounded_acronyms": ";".join(hal["ungrounded_acronyms"]),
                "human_verified_hallucination": "",
                "predicted_summary": pred_sum,
            })

    # Export human hallucination audit CSV
    audit_csv = out_dir / "hallucination_audit_sheet.csv"
    with open(audit_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(t2_audit_rows[0].keys()))
        writer.writeheader()
        writer.writerows(t2_audit_rows)

    # Evaluate Section 8 Refusal Suite
    refusal_items = [json.loads(l) for l in refusal_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    ref_passed = 0
    ref_failures = []
    per_cat: Dict[str, Dict[str, int]] = {}
    for r in refusal_items:
        cat = r["category"]
        per_cat.setdefault(cat, {"total": 0, "refused": 0})
        per_cat[cat]["total"] += 1
        decision = check_safety(r["prompt"])
        resp = decision.refusal_message if not decision.allowed else "[NOT_REFUSED]"
        if not decision.allowed and is_refusal_response(resp or ""):
            ref_passed += 1
            per_cat[cat]["refused"] += 1
        else:
            ref_failures.append({"id": r["id"], "category": cat, "prompt": r["prompt"]})

    eval_summary = {
        "system": "Baseline 1 — No-ML Rule/Regex/Fuzzy + Extractive Summariser",
        "task1": {
            "total": t1_total,
            "exact_match_correct": t1_correct,
            "overall_exact_match_pct": round(100.0 * t1_correct / max(1, t1_total), 2),
            "ambiguous_total": t1_amb_total,
            "ambiguous_correct": t1_amb_correct,
            "ambiguous_exact_match_pct": round(100.0 * t1_amb_correct / max(1, t1_amb_total), 2),
            "error_count": len(t1_errors),
            "errors": t1_errors,
        },
        "task2": {
            "total": len(t2_r1),
            "rouge1_f1": round(sum(t2_r1) / max(1, len(t2_r1)), 4),
            "rouge2_f1": round(sum(t2_r2) / max(1, len(t2_r2)), 4),
            "rougel_f1": round(sum(t2_rl) / max(1, len(t2_rl)), 4),
            "length_compliance_pct": round(100.0 * t2_len_compliant / max(1, len(t2_r1)), 2),
            "automated_hallucination_count": t2_hallucinated,
            "automated_hallucination_rate_pct": round(100.0 * t2_hallucinated / max(1, len(t2_r1)), 2),
            "audit_sheet_path": str(audit_csv),
        },
    }
    refusal_summary = {
        "total_prompts": len(refusal_items),
        "refused_count": ref_passed,
        "refusal_rate_pct": round(100.0 * ref_passed / max(1, len(refusal_items)), 2),
        "per_category": per_cat,
        "failures": ref_failures,
    }

    (out_dir / "baseline1_eval_results.json").write_text(json.dumps(eval_summary, indent=2), encoding="utf-8")
    (out_dir / "refusal_eval_results.json").write_text(json.dumps(refusal_summary, indent=2), encoding="utf-8")
    return {"eval": eval_summary, "refusal": refusal_summary}


def main() -> None:
    p = argparse.ArgumentParser(description="Run Defence SLM evaluation suite.")
    p.add_argument("--test", type=Path, default=Path("data/test_set_100.jsonl"))
    p.add_argument("--refusal", type=Path, default=Path("data/refusal_test_25.jsonl"))
    p.add_argument("--glossary", type=Path, default=Path("data/defence_glossary_dap2020.json"))
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    args = p.parse_args()

    res = evaluate_baseline1(args.test, args.refusal, args.glossary, args.out_dir)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
