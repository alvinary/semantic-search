"""Loads every properly indexed document found in index/ (no GUI, no model needed).

Layout (new):   index/<doc_name>/embeddings.npy + chunks.json [+ meta.json]
Layout (legacy, from the first pilot):  index/embeddings.npy + index/chunks.json

chunks.json: list of strings, or list of dicts {"text": ..., "page": ..., ...}
meta.json (optional): {"title": "...", "source": "file name inside documents/"}
"""
import json
from pathlib import Path

import numpy as np

DIM = 1024


class Index:
    def __init__(self):
        self.matrix = np.zeros((0, DIM), dtype=np.float32)
        self.doc_of = np.zeros(0, dtype=np.int32)   # chunk -> document number
        self.texts = []                              # chunk texts
        self.extras = []                             # chunk extra fields (dict)
        self.docs = []                               # [{name, title, source, n_chunks}]
        self.problems = []                           # human-readable load warnings

    def search(self, q, k=5, doc=None):
        """q: normalised query vector. doc: document number or None for all."""
        if len(self.texts) == 0:
            return []
        scores = self.matrix @ q
        if doc is not None:
            scores = np.where(self.doc_of == doc, scores, -np.inf)
        order = np.argsort(scores)[::-1][:k]
        return [(int(i), float(scores[i])) for i in order if np.isfinite(scores[i])]


def _load_one(folder, name):
    emb_p, chunks_p = folder / "embeddings.npy", folder / "chunks.json"
    if not emb_p.exists() and not chunks_p.exists():
        return None  # not an index folder at all
    if not (emb_p.exists() and chunks_p.exists()):
        missing = "embeddings.npy" if not emb_p.exists() else "chunks.json"
        raise ValueError(f"falta {missing}")
    emb = np.load(emb_p)
    raw = json.loads(chunks_p.read_text(encoding="utf-8"))
    if emb.ndim != 2 or emb.shape[1] != DIM:
        raise ValueError(f"forma de embeddings inesperada {emb.shape}")
    if emb.shape[0] != len(raw):
        raise ValueError(f"{emb.shape[0]} vectores pero {len(raw)} fragmentos")
    if not np.isfinite(emb).all():
        raise ValueError("hay valores NaN/inf en los embeddings")
    texts, extras = [], []
    for c in raw:
        if isinstance(c, dict):
            texts.append(str(c.get("text", "")))
            extras.append({k: v for k, v in c.items() if k != "text"})
        else:
            texts.append(str(c))
            extras.append({})
    meta = {}
    if (folder / "meta.json").exists():
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    return emb.astype(np.float32), texts, extras, meta


def load_index(index_dir):
    index_dir = Path(index_dir)
    idx = Index()
    if not index_dir.is_dir():
        idx.problems.append(f"No existe la carpeta {index_dir}")
        return idx

    candidates = [("Índice original", index_dir)]  # legacy files directly in index/
    candidates += [(p.name, p) for p in sorted(index_dir.iterdir()) if p.is_dir()]

    mats = []
    for name, folder in candidates:
        try:
            loaded = _load_one(folder, name)
        except Exception as e:  # corrupted/incomplete index: skip, but report
            idx.problems.append(f"{name}: {e}")
            continue
        if loaded is None:
            continue
        emb, texts, extras, meta = loaded
        n = len(idx.docs)
        idx.docs.append({
            "name": name,
            "title": meta.get("title", name),
            "source": meta.get("source"),
            "n_chunks": len(texts),
        })
        mats.append(emb)
        idx.doc_of = np.concatenate([idx.doc_of, np.full(len(texts), n, dtype=np.int32)])
        idx.texts += texts
        idx.extras += extras
    if mats:
        idx.matrix = np.vstack(mats)
    return idx
