"""
tests/unit/test_text_cleaner.py

Unit tests for PDF text cleaning and sentence splitting (Phase 2).
"""
from __future__ import annotations

from src.document_processing.text_cleaner import (
    clean_text,
    normalize_whitespace,
    split_into_sentences,
)


class TestCleanText:
    """Tests for clean_text normalization rules."""

    def test_empty_and_whitespace_return_empty(self):
        assert clean_text("") == ""
        assert clean_text("   \n\t  ") == ""

    def test_replaces_ligatures_and_typographic_quotes(self):
        raw = "The \ufb01le \ufb02ow uses \u201csmart\u201d \u2018quotes\u2019\u2014and soft\u00adhyphens\u2026"
        cleaned = clean_text(raw)
        assert cleaned == "The file flow uses \"smart\" 'quotes'-and softhyphens..."

    def test_joins_mid_word_hyphenated_line_breaks(self):
        raw = "Retrieving infor-\nmation across multi-\nple documents."
        cleaned = clean_text(raw)
        assert "information" in cleaned
        assert "multiple" in cleaned

    def test_removes_control_chars_and_collapses_spaces(self):
        raw = "First\x00\x07   line.\n\n\n\nSecond\t\tline."
        cleaned = clean_text(raw)
        assert cleaned == "First line.\n\nSecond line."


class TestNormalizeWhitespace:
    """Tests for normalize_whitespace."""

    def test_collapses_newlines_and_tabs(self):
        assert normalize_whitespace("Line one.\n\tLine   two.\n") == "Line one. Line two."


class TestSplitIntoSentences:
    """Tests for sentence-boundary-aware splitting."""

    def test_empty_returns_empty_list(self):
        assert split_into_sentences("   \n  ") == []

    def test_splits_standard_sentences(self):
        text = "First sentence here. Second sentence follows! Is there a third? Yes there is."
        sentences = split_into_sentences(text)
        assert sentences == [
            "First sentence here.",
            "Second sentence follows!",
            "Is there a third?",
            "Yes there is.",
        ]

    def test_protects_abbreviations_and_decimals(self):
        text = "Dr. Smith measured 3.14 units in Fig. 2 yesterday. The results matched expectations."
        sentences = split_into_sentences(text)
        assert len(sentences) == 2
        assert sentences[0] == "Dr. Smith measured 3.14 units in Fig. 2 yesterday."
        assert sentences[1] == "The results matched expectations."

    def test_single_sentence_without_split_punctuation_returns_single_item(self):
        text = "Heading or fragment without ending punctuation"
        assert split_into_sentences(text) == [text]

    def test_splits_bullet_lines_and_blank_line_paragraphs(self):
        text = (
            "EXPERIENCE\n\n"
            "- Software Engineering Intern at TechNova (May 2025 - July 2025)\n"
            "- Built FastAPI RAG pipelines"
        )
        parts = split_into_sentences(text)
        assert len(parts) == 3
        assert parts[0] == "EXPERIENCE"
        assert "TechNova" in parts[1]
        assert "FastAPI" in parts[2]
