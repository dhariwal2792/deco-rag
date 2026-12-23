"""Provider-agnostic embedding backends (local deterministic hash, SentenceTransformers, OpenAI, Gemini)."""

from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod

import numpy as np

from decorag.config import Settings

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class BaseEmbedder(ABC):
    name: str
    dim: int

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Return an (N, D) float32 L2-normalized embedding matrix."""

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])[0]


class LocalHashEmbedder(BaseEmbedder):
    """Zero-dependency deterministic dense embedding via signed word + char-trigram hashing.

    Useful for fast offline CI, unit tests, and baseline dense-retrieval verification
    before plugging in OpenAI / Gemini / SentenceTransformers models.
    """

    def __init__(self, dim: int = 384) -> None:
        self.name = f"local_hash_{dim}"
        self.dim = dim

    def _featurize(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        lowered = text.lower()
        words = _TOKEN_RE.findall(lowered)
        # Word unigrams (weight 1.0) + character 4-grams (weight 0.35) mimic semantic/morphological overlap
        for w in words:
            self._add_feature(vec, f"w:{w}", 1.0)
            if len(w) >= 4:
                for i in range(len(w) - 3):
                    self._add_feature(vec, f"c:{w[i:i+4]}", 0.35)
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec

    def _add_feature(self, vec: np.ndarray, token: str, weight: float) -> None:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest, "little")
        idx = h % self.dim
        sign = 1.0 if ((h >> 32) & 1) == 0 else -1.0
        vec[idx] += sign * weight

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._featurize(t) for t in texts])


class SentenceTransformersEmbedder(BaseEmbedder):
    """Local neural dense embedder via sentence-transformers (requires optional `local-ml` extra)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        from sentence_transformers import SentenceTransformer

        self.name = f"st:{model_name}"
        self._model = SentenceTransformer(model_name)
        get_dim = getattr(self._model, "get_embedding_dimension", self._model.get_sentence_embedding_dimension)
        self.dim = int(get_dim())

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        arr = self._model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return np.asarray(arr, dtype=np.float32)


class OpenAIEmbedder(BaseEmbedder):
    """OpenAI embedding provider (requires `llm` extra and OPENAI_API_KEY)."""

    def __init__(self, api_key: str, model: str = "text-embedding-3-small") -> None:
        from openai import OpenAI

        self.name = f"openai:{model}"
        self._model = model
        self._client = OpenAI(api_key=api_key)
        self.dim = 1536 if "small" in model else 3072

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        resp = self._client.embeddings.create(model=self._model, input=texts)
        mat = np.array([item.embedding for item in resp.data], dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        self.dim = mat.shape[1]
        return mat / norms


class GeminiEmbedder(BaseEmbedder):
    """Google Gemini embedding provider (requires `llm` extra and GEMINI_API_KEY)."""

    def __init__(self, api_key: str, model: str = "gemini-embedding-001") -> None:
        from google import genai

        self.name = f"gemini:{model}"
        self._model = model
        self._client = genai.Client(api_key=api_key)
        self.dim = 768

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        resp = self._client.models.embed_content(model=self._model, contents=texts)
        mat = np.array([e.values for e in resp.embeddings], dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        self.dim = mat.shape[1]
        return mat / norms


def create_embedder(settings: Settings) -> BaseEmbedder:
    provider = settings.decorag_embedding_provider
    if provider == "local_hash":
        return LocalHashEmbedder(dim=settings.decorag_embedding_dim)
    if provider == "sentence_transformers":
        return SentenceTransformersEmbedder(model_name=settings.decorag_embedding_model)
    if provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required for openai embedding provider.")
        return OpenAIEmbedder(api_key=settings.openai_api_key, model=settings.decorag_embedding_model)
    if provider == "gemini":
        if not settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is required for gemini embedding provider.")
        return GeminiEmbedder(api_key=settings.gemini_api_key, model=settings.decorag_embedding_model)
    raise ValueError(f"Unsupported embedding provider: {provider}")
