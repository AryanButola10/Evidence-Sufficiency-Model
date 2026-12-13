"""
src/evidence_evaluation/nli_backend.py

Shared Natural Language Inference (NLI) backend powered by DeBERTa-v3.

Sharing a single lazy-loaded DeBERTa-v3 instance across EntailmentScorer,
ContradictionDetector, and Phase 8 ClaimVerifier saves ~0.7-0.8 GB of unified
memory on MacBook Air M4 (16 GB RAM).

Important implementation note:
    Label indices vary across Hugging Face NLI checkpoints (e.g.
    cross-encoder/nli-deberta-v3-base uses 0=contradiction, 1=entailment,
    2=neutral, while some MNLI models use 0=entailment). We resolve indices
    dynamically from model.config.id2label instead of hardcoding them.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from config import get_logger, settings
from src.evidence_evaluation.models import NLIProbs
from src.retrieval.semantic_retriever import resolve_torch_device

logger = get_logger(__name__)


class BaseNLIBackend(ABC):
    """Abstract NLI interface enabling deterministic unit tests without model downloads."""

    @abstractmethod
    def predict_pairs(self, pairs: list[tuple[str, str]]) -> list[NLIProbs]:
        """Score a batch of (premise, hypothesis) pairs."""

    def predict_pair(self, premise: str, hypothesis: str) -> NLIProbs:
        """Convenience wrapper for scoring a single (premise, hypothesis) pair."""
        results = self.predict_pairs([(premise, hypothesis)])
        return results[0]


def _resolve_label_indices(id2label: dict[int, str] | dict[str, str] | None) -> tuple[int, int, int]:
    """
    Resolve (entailment_idx, neutral_idx, contradiction_idx) from checkpoint config.
    Falls back to cross-encoder/nli-deberta-v3-base ordering (0=contradiction, 1=entailment, 2=neutral)
    if metadata is absent.
    """
    if not id2label:
        return (1, 2, 0)

    ent_idx = None
    neu_idx = None
    con_idx = None

    for raw_idx, raw_label in id2label.items():
        idx = int(raw_idx)
        label = str(raw_label).strip().lower()
        if "entail" in label:
            ent_idx = idx
        elif "contradict" in label:
            con_idx = idx
        elif "neutral" in label:
            neu_idx = idx

    if ent_idx is None or neu_idx is None or con_idx is None:
        logger.warning(
            "Could not fully infer NLI id2label={mapping}; using DeBERTa NLI default (C=0,E=1,N=2).",
            mapping=id2label,
        )
        return (1, 2, 0)

    return (ent_idx, neu_idx, con_idx)


class DeBERTaNLIBackend(BaseNLIBackend):
    """
    Lazy-loaded DeBERTa-v3 NLI sequence classifier for entailment and contradiction.
    """

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        batch_size: int = 16,
        max_length: int = 512,
    ) -> None:
        self.model_name = model_name or settings.nli_model
        self.preferred_device = device or settings.nli_device
        self.batch_size = batch_size
        self.max_length = max_length
        self._tokenizer: Any = None
        self._model: Any = None
        self._device: str = "cpu"
        self._label_indices: tuple[int, int, int] = (1, 2, 0)

    def _load_model(self) -> tuple[Any, Any]:
        if self._model is not None and self._tokenizer is not None:
            return self._tokenizer, self._model

        try:
            import torch  # noqa: F401
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "transformers and torch are required for DeBERTaNLIBackend. "
                "Install them with: uv pip install transformers torch sentencepiece"
            ) from exc

        self._device = resolve_torch_device(self.preferred_device)
        logger.info(
            "Loading NLI model '{model}' on device='{device}'",
            model=self.model_name,
            device=self._device,
        )

        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        except Exception as exc:
            if "sentencepiece" in str(exc).lower():
                raise ImportError(
                    "sentencepiece is required for DeBERTa-v3 tokenization. "
                    "Install it with: uv pip install sentencepiece"
                ) from exc
            raise

        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self._model.to(self._device)
        self._model.eval()
        self._label_indices = _resolve_label_indices(getattr(self._model.config, "id2label", None))
        return self._tokenizer, self._model

    def predict_pairs(self, pairs: list[tuple[str, str]]) -> list[NLIProbs]:
        """Run batched NLI inference and return softmax probabilities per pair."""
        if not pairs:
            return []

        import torch

        tokenizer, model = self._load_model()
        ent_idx, neu_idx, con_idx = self._label_indices
        outputs: list[NLIProbs] = []

        for start in range(0, len(pairs), self.batch_size):
            batch = pairs[start : start + self.batch_size]
            premises = [p for p, _ in batch]
            hypotheses = [h for _, h in batch]

            encoded = tokenizer(
                premises,
                hypotheses,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(self._device) for k, v in encoded.items()}

            with torch.no_grad():
                logits = model(**encoded).logits
                probs = torch.softmax(logits, dim=-1).detach().cpu().tolist()

            for row in probs:
                outputs.append(
                    NLIProbs(
                        entailment=float(row[ent_idx]),
                        neutral=float(row[neu_idx]),
                        contradiction=float(row[con_idx]),
                    )
                )

        return outputs
