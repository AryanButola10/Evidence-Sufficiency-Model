"""
src/retrieval/semantic_retriever.py

Dense semantic retrieval using BGE-M3 embeddings and Qdrant vector storage.

Hardware notes (MacBook Air M4, 16 GB RAM):
    - BAAI/bge-m3 (~1.1-2.2 GB depending on precision) is loaded lazily on first
      use so server startup and unit tests incur zero download or memory overhead.
    - Device defaults to settings.embedding_device ('mps' on Apple Silicon) with
      automatic fallback to 'cpu' if MPS is unavailable.
    - Qdrant runs in-memory by default (use_persistent_qdrant=False) and connects
      to a local/Docker Qdrant server when use_persistent_qdrant=True.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from config import get_logger, settings
from src.document_processing.metadata_manager import DocumentChunk
from src.retrieval.models import RetrievedPassage

logger = get_logger(__name__)


def resolve_torch_device(preferred_device: str) -> str:
    """Resolve 'mps'/'cuda'/'cpu' safely against the active PyTorch runtime."""
    try:
        import torch
    except ImportError:
        return "cpu"

    if preferred_device == "mps":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        logger.warning("MPS requested but unavailable; falling back to CPU.")
        return "cpu"

    if preferred_device == "cuda":
        if torch.cuda.is_available():
            return "cuda"
        logger.warning("CUDA requested but unavailable; falling back to CPU.")
        return "cpu"

    return "cpu"


class BaseEmbedder(ABC):
    """Abstract embedder interface enabling deterministic mocks in tests."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Dimensionality of output embedding vectors."""

    @abstractmethod
    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        """Encode document passages into normalized embedding vectors."""

    @abstractmethod
    def encode_query(self, query: str) -> list[float]:
        """Encode a search query into a normalized embedding vector."""


class BGEM3Embedder(BaseEmbedder):
    """
    Lazy-loaded BGE-M3 dense embedder via sentence-transformers.

    Vectors are L2-normalized so Qdrant cosine similarity is exact and bounded.
    """

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        batch_size: int = 16,
    ) -> None:
        self.model_name = model_name or settings.embedding_model
        self.preferred_device = device or settings.embedding_device
        self.batch_size = batch_size
        self._model = None
        self._dimension: int = 1024  # BGE-M3 dense output dimension

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required for BGEM3Embedder. "
                "Install it with: uv pip install sentence-transformers torch"
            ) from exc

        resolved_device = resolve_torch_device(self.preferred_device)
        logger.info(
            "Loading embedding model '{model}' on device='{device}'",
            model=self.model_name,
            device=resolved_device,
        )
        self._model = SentenceTransformer(self.model_name, device=resolved_device)
        dim = self._model.get_sentence_embedding_dimension()
        if dim:
            self._dimension = int(dim)
        return self._model

    @property
    def dimension(self) -> int:
        if self._model is not None:
            dim = self._model.get_sentence_embedding_dimension()
            if dim:
                return int(dim)
        return self._dimension

    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load_model()
        vectors = model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vec.tolist() for vec in vectors]

    def encode_query(self, query: str) -> list[float]:
        model = self._load_model()
        vector = model.encode(
            query,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vector.tolist()


class SemanticRetriever:
    """
    Qdrant-backed dense semantic retriever.

    Stores DocumentChunk payloads alongside their embeddings so retrieved hits
    reconstruct full DocumentChunk provenance (document ID, page number, offsets).
    """

    def __init__(
        self,
        embedder: BaseEmbedder | None = None,
        qdrant_client: Any | None = None,
        collection_name: str | None = None,
    ) -> None:
        self.embedder: BaseEmbedder = embedder or BGEM3Embedder()
        self.collection_name = collection_name or settings.qdrant_collection_name
        self._client = qdrant_client
        self._collection_ready = False
        self._indexed_chunk_ids: set[str] = set()

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client

        try:
            from qdrant_client import QdrantClient
        except ImportError as exc:
            raise ImportError(
                "qdrant-client is required for SemanticRetriever. "
                "Install it with: uv pip install qdrant-client"
            ) from exc

        if settings.use_persistent_qdrant:
            logger.info(
                "Connecting to Qdrant server at {host}:{port}",
                host=settings.qdrant_host,
                port=settings.qdrant_port,
            )
            self._client = QdrantClient(
                host=settings.qdrant_host,
                port=settings.qdrant_port,
            )
        else:
            logger.info("Initializing Qdrant in-memory client")
            self._client = QdrantClient(":memory:")

        return self._client

    def _ensure_collection(self) -> Any:
        client = self._get_client()
        if self._collection_ready:
            return client

        from qdrant_client.models import Distance, VectorParams

        if not client.collection_exists(self.collection_name):
            client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.embedder.dimension,
                    distance=Distance.COSINE,
                ),
            )
            logger.info(
                "Created Qdrant collection '{name}' (dim={dim}, COSINE)",
                name=self.collection_name,
                dim=self.embedder.dimension,
            )

        self._collection_ready = True
        return client

    @property
    def total_chunks(self) -> int:
        if self._client is None or not self._collection_ready:
            return len(self._indexed_chunk_ids)
        try:
            info = self._client.get_collection(self.collection_name)
            if info.points_count is not None:
                return int(info.points_count)
        except Exception:
            pass
        return len(self._indexed_chunk_ids)

    def clear(self) -> None:
        """Delete and reset the Qdrant collection."""
        if self._client is not None and self._collection_ready:
            if self._client.collection_exists(self.collection_name):
                self._client.delete_collection(self.collection_name)
        self._collection_ready = False
        self._indexed_chunk_ids.clear()

    def index_chunks(self, chunks: list[DocumentChunk]) -> int:
        """
        Embed and upsert chunks into Qdrant, skipping already-indexed chunk IDs.

        Returns:
            Number of newly upserted chunks.
        """
        new_chunks = [c for c in chunks if c.chunk_id not in self._indexed_chunk_ids]
        if not new_chunks:
            return 0

        from qdrant_client.models import PointStruct

        client = self._ensure_collection()
        vectors = self.embedder.encode_documents([c.text for c in new_chunks])

        points = [
            PointStruct(
                id=chunk.chunk_id,
                vector=vector,
                payload=chunk.to_dict(),
            )
            for chunk, vector in zip(new_chunks, vectors)
        ]

        client.upsert(collection_name=self.collection_name, points=points)
        for chunk in new_chunks:
            self._indexed_chunk_ids.add(chunk.chunk_id)

        logger.info(
            "Qdrant indexed {n} chunks into '{collection}'",
            n=len(new_chunks),
            collection=self.collection_name,
        )
        return len(new_chunks)

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        exclude_chunk_ids: set[str] | None = None,
    ) -> list[RetrievedPassage]:
        """
        Retrieve top-k semantically similar chunks from Qdrant.

        Args:
            query:             Search query string.
            top_k:             Maximum passages to return.
            exclude_chunk_ids: Optional set of chunk IDs to exclude.
        """
        if not query or not query.strip() or top_k <= 0:
            return []

        client = self._ensure_collection()
        if self.total_chunks == 0:
            return []

        excluded = exclude_chunk_ids or set()
        fetch_limit = top_k + len(excluded)
        query_vector = self.embedder.encode_query(query)

        if hasattr(client, "query_points"):
            response = client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                limit=fetch_limit,
                with_payload=True,
            )
            hits = response.points
        else:
            hits = client.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                limit=fetch_limit,
                with_payload=True,
            )

        results: list[RetrievedPassage] = []
        for hit in hits:
            payload = hit.payload or {}
            chunk_id = payload.get("chunk_id") or str(hit.id)
            if chunk_id in excluded:
                continue

            chunk = DocumentChunk(
                chunk_id=chunk_id,
                document_id=payload["document_id"],
                document_name=payload["document_name"],
                chunk_index=int(payload["chunk_index"]),
                text=payload["text"],
                page_number=payload.get("page_number"),
                start_char=int(payload.get("start_char", 0)),
                end_char=int(payload.get("end_char", 0)),
                word_count=int(payload.get("word_count", len(payload["text"].split()))),
                source_metadata=payload.get("source_metadata") or {},
            )
            score = float(hit.score)
            results.append(
                RetrievedPassage(
                    chunk=chunk,
                    score=score,
                    rank=len(results) + 1,
                    method="semantic",
                    semantic_score=score,
                )
            )
            if len(results) >= top_k:
                break

        logger.debug(
            "Semantic retriever returned {n} passages for query='{q}'",
            n=len(results),
            q=query[:60],
        )
        return results
