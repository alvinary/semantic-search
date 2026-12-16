"""Offline semantic search over a precomputed index. This is the file Nuitka compiles."""
import json
import sys
import textwrap
from pathlib import Path

import numpy as np

from bge_onnx import BGEM3Onnx

# Folder containing the .exe (or this script when run with plain Python)
BASE = Path(sys.argv[0]).resolve().parent


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    print("Cargando modelo... (unos segundos)")
    encoder = BGEM3Onnx(BASE / "model")
    emb = np.load(BASE / "index" / "embeddings.npy")
    chunks = json.loads((BASE / "index" / "chunks.json").read_text(encoding="utf-8"))
    print(f"Listo: {len(chunks)} fragmentos indexados.\n")

    k = 3
    while True:
        try:
            query = input("Consulta (vacío para salir): ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not query:
            break
        q = encoder.encode(query)[0]
        scores = emb @ q                       # cosine similarity (both normalised)
        for rank, i in enumerate(np.argsort(scores)[::-1][:k], 1):
            print(f"\n[{rank}] fragmento {i}  |  similitud {scores[i]:.3f}")
            print(textwrap.fill(chunks[i][:700] + " ...", width=100))
        print()


if __name__ == "__main__":
    main()
