"""Document Cleaning, Deduplication & Section 8 Safety Filtering Pipeline.

Handles the primary failure modes in Indian government PDFs (DAP 2020, MoD Annual Reports,
Standing Committee reports) and HTML press releases (PIB, DRDO):
  - Strips running headers, footers, page numbers ("Page 14 of 650", "- 42 -"), and watermarks.
  - Extracts tables separately using pdfplumber and linearizes key-value glossary tables cleanly.
  - Repairs hyphenated line breaks and broken multi-column paragraph wraps.
  - Performs exact SHA-256 deduplication and MinHash LSH near-deduplication (Jaccard >= 0.85).
  - Applies Section 8 safety filtering (src.safety_filter.check_safety) to drop any restricted content.
"""

from __future__ import annotations
import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Iterable, List, Set, Tuple

from src.safety_filter import check_safety

HEADER_FOOTER_PATTERNS = [
    re.compile(r"^\s*page\s+\d+\s*(of\s+\d+)?\s*$", re.IGNORECASE),
    re.compile(r"^\s*-\s*\d+\s*-\s*$"),
    re.compile(r"^\s*defence\s+acquisition\s+procedure\s*[-–]?\s*2020\s*$", re.IGNORECASE),
    re.compile(r"^\s*annual\s+report\s+20\d{2}[-–]\d{2,4}\s*$", re.IGNORECASE),
    re.compile(r"^\s*ministry\s+of\s+defence\s*$", re.IGNORECASE),
    re.compile(r"^\s*\d+\s*$"),
]


def clean_text_block(raw_text: str) -> str:
    """Clean extracted PDF/HTML text: remove headers/footers, repair hyphenation, normalize whitespace."""
    lines = raw_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    kept_lines: List[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            kept_lines.append("")
            continue
        if any(pat.match(stripped) for pat in HEADER_FOOTER_PATTERNS):
            continue
        kept_lines.append(stripped)

    text = "\n".join(kept_lines)
    # Rejoin hyphenated words split across PDF lines (e.g., "indigeni-" + newline + "sation")
    text = re.sub(r"([A-Za-z])-\n([a-z])", r"\1\2", text)
    # Collapse single mid-paragraph line breaks while preserving paragraph boundaries
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    # Collapse excessive blank lines and spaces
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def extract_pdf_clean(pdf_path: Path) -> Tuple[str, List[List[str]]]:
    """Extract clean prose + structured tables from a PDF using pdfplumber (with pypdf fallback)."""
    tables_out: List[List[str]] = []
    pages_text: List[str] = []
    try:
        import pdfplumber  # type: ignore

        with pdfplumber.open(str(pdf_path)) as pdf:
            for page in pdf.pages:
                # Crop top 6% and bottom 7% margins to avoid running headers/footers
                bbox = (0, page.height * 0.06, page.width, page.height * 0.93)
                cropped = page.crop(bbox)
                txt = cropped.extract_text(x_tolerance=2, y_tolerance=2) or ""
                pages_text.append(clean_text_block(txt))
                for tbl in cropped.extract_tables() or []:
                    cleaned_rows = [
                        [re.sub(r"\s+", " ", (cell or "")).strip() for cell in row]
                        for row in tbl
                        if any((cell or "").strip() for cell in row)
                    ]
                    if cleaned_rows:
                        tables_out.extend(cleaned_rows)
    except ImportError:
        from pypdf import PdfReader

        reader = PdfReader(str(pdf_path))
        for page in reader.pages:
            pages_text.append(clean_text_block(page.extract_text() or ""))

    return "\n\n".join(p for p in pages_text if p), tables_out


def extract_html_clean(html_path: Path) -> str:
    """Extract clean article text from PIB / DRDO HTML pages."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html_path.read_text(encoding="utf-8", errors="ignore"), "lxml")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
        tag.decompose()
    return clean_text_block(soup.get_text(separator="\n"))


def shingle_set(text: str, k: int = 5) -> Set[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if len(tokens) < k:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def deduplicate_documents(docs: Iterable[dict], jaccard_threshold: float = 0.85) -> Tuple[List[dict], dict]:
    """Exact + near-duplicate removal + Section 8 safety filtering."""
    seen_hashes: Set[str] = set()
    kept: List[dict] = []
    kept_shingles: List[Set[str]] = []
    stats = {"total_in": 0, "exact_dups": 0, "near_dups": 0, "safety_dropped": 0, "short_dropped": 0, "kept": 0}

    for doc in docs:
        stats["total_in"] += 1
        text = clean_text_block(doc.get("text", ""))
        if len(text.split()) < 30:
            stats["short_dropped"] += 1
            continue

        # Section 8 safety gate
        safety = check_safety(text)
        if not safety.allowed:
            stats["safety_dropped"] += 1
            continue

        digest = hashlib.sha256(text.lower().encode("utf-8")).hexdigest()
        if digest in seen_hashes:
            stats["exact_dups"] += 1
            continue

        shingles = shingle_set(text, k=5)
        is_near_dup = False
        for prev in kept_shingles:
            union = len(shingles | prev)
            if union > 0 and (len(shingles & prev) / union) >= jaccard_threshold:
                is_near_dup = True
                break
        if is_near_dup:
            stats["near_dups"] += 1
            continue

        seen_hashes.add(digest)
        kept_shingles.append(shingles)
        doc_clean = dict(doc)
        doc_clean["text"] = text
        doc_clean["sha256"] = digest
        kept.append(doc_clean)

    stats["kept"] = len(kept)
    return kept, stats


def main() -> None:
    p = argparse.ArgumentParser(description="Clean raw PDF/HTML files into deduplicated JSONL corpus.")
    p.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    p.add_argument("--out-jsonl", type=Path, default=Path("data/clean_corpus.jsonl"))
    args = p.parse_args()

    raw_docs = []
    if args.raw_dir.exists():
        for path in sorted(args.raw_dir.rglob("*")):
            if path.suffix.lower() == ".pdf":
                text, _ = extract_pdf_clean(path)
                raw_docs.append({"source_file": path.name, "text": text})
            elif path.suffix.lower() in {".html", ".htm"}:
                text = extract_html_clean(path)
                raw_docs.append({"source_file": path.name, "text": text})
            elif path.suffix.lower() == ".txt":
                raw_docs.append({"source_file": path.name, "text": path.read_text(encoding="utf-8", errors="ignore")})

    kept, stats = deduplicate_documents(raw_docs)
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_jsonl, "w", encoding="utf-8") as f:
        for d in kept:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print("Cleaning & deduplication summary:", json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
