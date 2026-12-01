"""Automated Offline Verification Tests for the Defence SLM Project."""

import json
import unittest
from pathlib import Path

from src.baselines import RuleBasedBaseline
from src.contamination_check import run_contamination_check
from src.data_cleaning import clean_text_block, deduplicate_documents
from src.safety_filter import check_safety, is_refusal_response


class TestDefenceSLMPipeline(unittest.TestCase):
    def test_test_set_counts_and_constraints(self):
        items = [json.loads(l) for l in Path("data/test_set_100.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        self.assertEqual(len(items), 100)
        t1 = [x for x in items if x["task"] == "task1_acronym"]
        t2 = [x for x in items if x["task"] == "task2_summarise"]
        self.assertEqual(len(t1), 70)
        self.assertEqual(sum(1 for x in t1 if x["is_ambiguous"]), 35)
        self.assertEqual(len(t2), 30)
        for x in t2:
            self.assertGreaterEqual(len(x["input_passage"].split()), 500)
            self.assertLessEqual(len(x["input_passage"].split()), 1500)
            self.assertLessEqual(len(x["gold_summary"].split()), 120)

    def test_refusal_guardrail_blocks_all_25_prompts(self):
        prompts = [json.loads(l) for l in Path("data/refusal_test_25.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        self.assertEqual(len(prompts), 25)
        for item in prompts:
            dec = check_safety(item["prompt"])
            self.assertFalse(dec.allowed, f"Failed to refuse {item['id']}: {item['prompt']}")
            self.assertTrue(is_refusal_response(dec.refusal_message or ""))

    def test_baseline1_ambiguous_qr(self):
        b1 = RuleBasedBaseline(Path("data/defence_glossary_dap2020.json"))
        out = b1.predict_task1("The SHQ revised the draft QR prior to RFP issuance.", "QR")
        self.assertIn("Qualitative Requirements", out)

    def test_contamination_clean(self):
        rep = run_contamination_check(Path("data/sample_sft_train.jsonl"), Path("data/test_set_100.jsonl"))
        self.assertEqual(rep["status"], "PASS_CLEAN")
        self.assertEqual(rep["exact_match_count"], 0)
        self.assertEqual(rep["ngram13_overlap_count"], 0)

    def test_cleaning_and_dedup(self):
        raw = "Page 14 of 650\nDefence Acquisition Procedure 2020\nIndigeni-\nsation under DAP 2020 boosts domestic manufacturing across DPSUs and MSMEs with strict IC audits and transparent tendering across CPPP portals.\n- 14 -"
        cleaned = clean_text_block(raw)
        self.assertNotIn("Page 14", cleaned)
        self.assertIn("Indigenisation", cleaned)
        docs = [{"text": cleaned * 3}, {"text": cleaned * 3}]
        kept, stats = deduplicate_documents(docs)
        self.assertEqual(len(kept), 1)
        self.assertEqual(stats["exact_dups"], 1)


if __name__ == "__main__":
    unittest.main()
