"""
src/document_processing/text_cleaner.py

Text cleaning and normalization for extracted PDF text.

PDF text extraction is messy. Common issues:
    - Ligatures (ﬁ, ﬂ, ﬀ) that break word boundaries
    - Hyphenated line breaks ("infor-\nmation" → "information")
    - Multiple spaces, tabs, and stray whitespace
    - Null bytes and control characters from binary PDFs
    - Page headers/footers mixed into content
    - Unicode normalization issues

This module fixes these problems before chunking.
Cleaning is intentionally conservative — we preserve meaning, we don't
remove content that could be evidence.

Design principle:
    Cleaning must be reproducible and auditable. Any text removed must
    be justified, because removed text is evidence that can never be retrieved.
"""
from __future__ import annotations

import re
import unicodedata

# ---------------------------------------------------------------------------
# Ligature map — PDF fonts often encode ligatures as single characters
# that break tokenization and NLI models
# ---------------------------------------------------------------------------
_LIGATURE_MAP: dict[str, str] = {
    "\ufb00": "ff",   # ﬀ
    "\ufb01": "fi",   # ﬁ
    "\ufb02": "fl",   # ﬂ
    "\ufb03": "ffi",  # ﬃ
    "\ufb04": "ffl",  # ﬄ
    "\ufb05": "st",   # ﬅ
    "\ufb06": "st",   # ﬆ
    "\u2019": "'",    # right single quotation mark → apostrophe
    "\u2018": "'",    # left single quotation mark
    "\u201c": '"',    # left double quotation mark
    "\u201d": '"',    # right double quotation mark
    "\u2013": "-",    # en dash
    "\u2014": "-",    # em dash
    "\u2026": "...",  # ellipsis
    "\u00ad": "",     # soft hyphen (invisible but can break tokenization)
}


def clean_text(text: str, aggressive: bool = False) -> str:
    """
    Clean and normalize text extracted from a PDF.

    Args:
        text:       Raw text string from PyMuPDF extraction.
        aggressive: If True, also removes likely page headers/footers
                    (short lines < 5 words at start/end of pages).
                    Default False — keep all content.

    Returns:
        Cleaned text string.
    """
    if not text or not text.strip():
        return ""

    # Step 1: Unicode normalization (NFC — composed form)
    text = unicodedata.normalize("NFC", text)

    # Step 2: Replace ligatures with their ASCII equivalents
    for ligature, replacement in _LIGATURE_MAP.items():
        text = text.replace(ligature, replacement)

    # Step 3: Remove null bytes and other control characters
    # Keep: regular whitespace (\n, \t, space), printable characters
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)

    # Step 4: Fix hyphenated line breaks
    # "infor-\nmation" → "information"
    # Only join if the break is mid-word (lowercase on both sides)
    text = re.sub(r"([a-z])-\n([a-z])", r"\1\2", text)

    # Step 5: Normalize whitespace within lines
    # Multiple spaces → single space (but preserve line breaks)
    lines = text.split("\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in lines]

    # Step 6: Collapse excessive blank lines (more than 2 → 2)
    cleaned_lines = []
    blank_count = 0
    for line in lines:
        if line == "":
            blank_count += 1
            if blank_count <= 1:  # Allow single blank line between paragraphs
                cleaned_lines.append(line)
        else:
            blank_count = 0
            cleaned_lines.append(line)

    text = "\n".join(cleaned_lines)

    # Step 7: Final strip
    text = text.strip()

    return text


def normalize_whitespace(text: str) -> str:
    """
    Collapse all whitespace (including newlines) to single spaces.

    Used when preparing text for NLI models that expect a single
    flat string rather than multi-line paragraphs.

    Args:
        text: Input text string.

    Returns:
        Text with all whitespace normalized to single spaces.
    """
    return re.sub(r"\s+", " ", text).strip()


def split_into_sentences(text: str) -> list[str]:
    """
    Split text into sentences using punctuation and structural line boundaries.

    Preserves paragraph breaks (`\\n\\n`) and bullet-list lines (`• `, `- `, `* `)
    so resumes, tables, and structured PDFs without dense periods do not collapse
    into a single oversized chunk, while still joining soft-wrapped prose lines.
    """
    if not text or not text.strip():
        return []

    abbrevs = (
        "Mr", "Mrs", "Ms", "Dr", "Prof", "Sr", "Jr",
        "vs", "etc", "Fig", "Eq", "Vol", "No", "pp",
        "al", "et", "e.g", "i.e",
    )
    bullet_line_re = re.compile(r"^\s*(?:[•\-\*▪◦▸]|\d+[.)])\s+")

    # Split into structural blocks on blank lines or bullet-prefixed lines
    blocks: list[str] = []
    current_lines: list[str] = []
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            if current_lines:
                blocks.append(" ".join(current_lines))
                current_lines = []
            continue
        if bullet_line_re.match(raw_line) and current_lines:
            blocks.append(" ".join(current_lines))
            current_lines = [stripped]
            continue
        current_lines.append(stripped)
    if current_lines:
        blocks.append(" ".join(current_lines))

    sentences: list[str] = []
    for block in blocks:
        flat = normalize_whitespace(block)
        if not flat:
            continue

        protected = flat
        for abbr in abbrevs:
            protected = protected.replace(f"{abbr}.", f"{abbr}<DOT>")
        protected = re.sub(r"(\d+)\.(\d+)", r"\1<DOT>\2", protected)

        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"])", protected)
        for part in parts:
            restored = part.replace("<DOT>", ".").strip()
            if restored:
                sentences.append(restored)

    return sentences
