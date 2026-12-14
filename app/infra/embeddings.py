"""Local text embeddings with fastembed (ONNX on CPU), memoized per text."""

import hashlib
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

EmbeddingModel = Callable[[list[str]], Iterable[Any]]


def _fastembed(model_name: str, cache_dir: Path) -> EmbeddingModel:
    """Load a fastembed model (downloads it into ``cache_dir`` on first use).

    Args:
        model_name: Hugging Face model id supported by fastembed.
        cache_dir: Where model files are kept (on D:).

    Returns:
        A function embedding a batch of texts.
    """
    from fastembed import TextEmbedding  # heavy import: only when embeddings are needed

    model = TextEmbedding(model_name=model_name, cache_dir=str(cache_dir))

    def run(texts: list[str]) -> Iterable[Any]:
        """Embed one batch.

        Args:
            texts: Texts.

        Returns:
            Vectors (numpy arrays).
        """
        return model.embed(texts, batch_size=16)

    return run


class FastEmbedder:
    """``Embedder`` port on a fastembed model, loaded lazily, with an in-memory memo."""

    def __init__(
        self,
        model_name: str,
        cache_dir: Path,
        loader: Callable[[str, Path], EmbeddingModel] = _fastembed,
    ) -> None:
        """Remember the model to load.

        Args:
            model_name: fastembed model id (e.g. ``BAAI/bge-small-en-v1.5``).
            cache_dir: Model cache directory.
            loader: Model factory (tests inject a fake).
        """
        self.model_name = model_name
        self._cache_dir = cache_dir
        self._loader = loader
        self._model: EmbeddingModel | None = None
        self._memo: dict[str, list[float]] = {}

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed texts, computing only those not seen before (shortest first).

        Args:
            texts: Texts.

        Returns:
            One vector per text, in input order.
        """
        keys = [hashlib.sha256(t.encode("utf-8")).hexdigest() for t in texts]
        todo = sorted(
            {k: t for k, t in zip(keys, texts, strict=True) if k not in self._memo}.items(),
            key=lambda kv: len(kv[1]),
        )
        if todo:
            if self._model is None:
                self._model = self._loader(self.model_name, self._cache_dir)
            vectors = self._model([t for _, t in todo])
            for (key, _), vector in zip(todo, vectors, strict=True):
                self._memo[key] = [float(x) for x in vector]
        return [self._memo[k] for k in keys]
