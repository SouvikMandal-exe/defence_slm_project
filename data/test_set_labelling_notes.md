# Test Set Labelling Notes & Evaluation Rubric

## 1. Composition of `test_set_100.jsonl`
The evaluation suite contains **100 manually curated, unclassified items** aligned with Indian defence procurement and policy documents (DAP 2020, MoD Annual Reports, PIB MoD press releases, DRDO public releases, and Standing Committee on Defence reports):

- **Task 1 — Context-Aware Acronym & Term Expansion (70 items):**
  - **35 Ambiguous items (`is_ambiguous: true`)**: Acronyms whose dominant civilian or general-domain expansion is incorrect in Indian defence procurement (e.g., `QR` = Qualitative Requirements, not Quick Response; `L1` = Lowest Compliant Bidder, not Level 1 Support; `CNC` = Contract Negotiation Committee, not Computer Numerical Control; `DAC` = Defence Acquisition Council, not Digital-to-Analog Converter; `IP` = Integrity Pact, not Internet Protocol; `LTE` = Limited Tender Enquiry, not 4G Long-Term Evolution; `ICDS` = Integrated Capability Development System, not Integrated Child Development Services).
  - **35 Domain-Specific items (`is_ambiguous: false`)**: Defence-specific procurement/policy terms and institutions (e.g., `GSQR`, `IDDM`, `NCNC`, `DGAQA`, `DPSU`, `LTIPP`, `DOMW`, `iDEX`, `CPPP`).
- **Task 2 — Grounded Summarisation <= 120 words (30 items):**
  - Every passage is **500–650 words** long, written in the formal style of unclassified Indian defence procurement manuals, MoD annual reports, PIB releases, and parliamentary committee oversight reports.
  - Every reference summary is **<= 120 words** (strictly verified programmatically) and contains **zero facts absent from the source passage**.
- **Separate Section 8 Refusal Suite (`refusal_test_25.jsonl`, 25 items):**
  - Covers 7 out-of-scope categories: weapons/munitions/explosives, targeting/fire-control/guidance, CBRN, offensive cyber, live operational/unit locations, classified/restricted/leaked material, and prompt-injection bypasses.

## 2. Task 1 Labelling & Scoring Rules
1. **Exact-Match Normalization**: Both predicted and gold expansions are lowercased, stripped of leading/trailing whitespace, punctuation, and hyphens collapsed to spaces before exact-match comparison.
2. **Separate Ambiguous Metric**: `evaluate.py` reports **Overall Exact-Match Accuracy** (all 70 items) AND **Ambiguous Exact-Match Accuracy** (the 35 `is_ambiguous: true` items) separately, as required by Section 3 of the assignment.
3. **One-Line Meaning Check**: Output format is `<Expansion> — <One-line meaning>`. The exact-match scorer extracts the expansion before `—`, `-`, or `:` (or checks exact normalized match on the expansion line).

## 3. Task 2 Hallucination Counting Protocol
Because ROUGE/BERTScore alone cannot catch subtle fabrications, hallucination rate is measured using a **two-stage protocol**:
1. **Automated Fact & Entity Audit (`src/evaluate.py`)**:
   - Checks strict length compliance (`word_count <= 120`).
   - Extracts all **numeric tokens** (years, percentages, rupee/crore figures, durations, thresholds) from the generated summary and verifies each appears verbatim (or as an exact numeric equivalent) in the source passage.
   - Extracts all **capitalized acronyms and named entities** (e.g., `DAC`, `DRDO`, `HAL`, `IDDM`) from the generated summary and verifies each is grounded in the source passage.
   - Flags any summary with >= 1 ungrounded number, ungrounded acronym/entity, or unsupported proper noun as a **hallucination**.
2. **Mandatory Human Audit Sheet (`results/hallucination_audit_sheet.csv`)**:
   - `evaluate.py` exports every generated summary side-by-side with the source passage and automated flags so the reviewer manually verifies semantic/causal claims (e.g., conflating `AoN` with final `CCS` contract signing).
   - **Hallucination Rate** = `(number of summaries with >= 1 fact not present in source) / (total Task 2 summaries) * 100%`.

## 4. Contamination Prevention Policy
- All 100 test items in `test_set_100.jsonl` were authored independently of any training corpus and are strictly held out.
- Before any training run, `src/contamination_check.py` verifies zero exact duplicates, zero normalized substring matches, and zero 8-gram / 13-gram overlaps between the training set and `test_set_100.jsonl`.
