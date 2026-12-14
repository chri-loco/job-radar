import sys
import types

from app.infra import embeddings
from app.infra.embeddings import FastEmbedder


def test_embeds_lazily_with_memo_and_keeps_input_order(tmp_path):
    loads, batches = [], []

    def loader(name, cache_dir):
        loads.append((name, cache_dir))

        def run(texts):
            batches.append(list(texts))
            return [[float(len(t)), 1.0] for t in texts]

        return run

    embedder = FastEmbedder("m", tmp_path, loader=loader)
    assert loads == []
    first = embedder.embed(["ccc", "a", "ccc"])
    second = embedder.embed(["a", "bb"])

    assert first == [[3.0, 1.0], [1.0, 1.0], [3.0, 1.0]]
    assert second == [[1.0, 1.0], [2.0, 1.0]]
    assert loads == [("m", tmp_path)]
    assert batches == [["a", "ccc"], ["bb"]]
    assert embedder.embed(["a"]) == [[1.0, 1.0]] and len(batches) == 2


def test_fastembed_loader_uses_the_cache_dir(monkeypatch, tmp_path):
    seen = {}

    class TextEmbedding:
        def __init__(self, model_name, cache_dir):
            seen["init"] = (model_name, cache_dir)

        def embed(self, texts, batch_size):
            seen["batch_size"] = batch_size
            return [[1.0] for _ in texts]

    monkeypatch.setitem(
        sys.modules, "fastembed", types.SimpleNamespace(TextEmbedding=TextEmbedding)
    )
    run = embeddings._fastembed("BAAI/bge-small-en-v1.5", tmp_path)

    assert list(run(["x", "y"])) == [[1.0], [1.0]]
    assert seen == {"init": ("BAAI/bge-small-en-v1.5", str(tmp_path)), "batch_size": 16}
