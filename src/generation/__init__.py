"""
src/generation/__init__.py

Public exports for LLM Providers and Phase 7 Answer Generation.
"""
from src.generation.answer_generator import AnswerGenerator, extract_citation_ids
from src.generation.llm_factory import LLMFactory
from src.generation.llm_provider import LLMProvider, LLMResponse
from src.generation.models import CitationRef, DecisionLabel, GeneratedAnswer
from src.generation.prompt_builder import DEFAULT_SYSTEM_PROMPT, GroundedPromptBuilder

__all__ = [
    "AnswerGenerator",
    "CitationRef",
    "DEFAULT_SYSTEM_PROMPT",
    "DecisionLabel",
    "GeneratedAnswer",
    "GroundedPromptBuilder",
    "LLMFactory",
    "LLMProvider",
    "LLMResponse",
    "extract_citation_ids",
]
