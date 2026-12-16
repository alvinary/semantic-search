"""Offline semantic search with a Tailwind web UI inside a native window (pywebview).

Layout next to this script / the .exe:  model/  index/  ui/  [documents/]
"""
import ctypes
import os
import subprocess
import sys
import threading
from pathlib import Path

os.environ.setdefault("QT_API", "pyside6")  # tell qtpy which Qt binding to use (before importing webview)
import webview

from bge_onnx import BGEM3Onnx, check_model_files
from citations import (Bookmarks, MetadataStore, export_citations, format_citation,
                       metadata_lines)
from index_store import load_index

BASE = Path(sys.argv[0]).resolve().parent
UI = BASE / "ui"


def fatal(msg):
    """Console is hidden in the built exe, so show startup errors in a dialog."""
    if sys.platform.startswith("win"):
        ctypes.windll.user32.MessageBoxW(0, msg, "Búsqueda semántica", 0x10)
    else:
        print(msg, file=sys.stderr)
    sys.exit(1)


class Api:
    """Public methods are callable from JS as pywebview.api.<name>(...).
    Attributes starting with '_' are NOT exposed (pywebview would otherwise walk
    into the model/index objects), so all internal state is private."""

    def __init__(self):
        self._lock = threading.Lock()
        self._encoder = None
        self._index = None
        self._window = None          # set in main(); needed for the save dialog
        self._doc_start = []         # first global chunk number of each document
        self._bookmarks = Bookmarks(BASE / "bookmarks.json")
        self._metadata = MetadataStore([BASE / "documents" / "metadata.json",
                                        BASE / "metadata.json"])
        self._state = {"state": "loading", "message": "Cargando modelo e índice..."}

    # ---- internal: runs in a background thread once the window is shown --------
    def _load(self):
        try:
            err = check_model_files(BASE / "model")
            if err:
                raise RuntimeError(err)
            self._encoder = BGEM3Onnx(BASE / "model")
            self._index = load_index(BASE / "index")
            docs = []
            for n, d in enumerate(self._index.docs):
                docs.append({"id": n, "title": d["title"], "n_chunks": d["n_chunks"],
                             "has_source": self._source_path(d) is not None})
            self._doc_start = [0]
            for d in self._index.docs[:-1]:
                self._doc_start.append(self._doc_start[-1] + d["n_chunks"])
            problems = list(self._index.problems)
            if self._metadata.error:
                problems.append("Metadatos: " + self._metadata.error)
            if self._bookmarks.error:
                problems.append("Marcadores: " + self._bookmarks.error)
            self._state = {"state": "ready", "docs": docs,
                           "n_chunks": len(self._index.texts),
                           "n_bookmarks": len(self._bookmarked_chunks()),
                           "metadata_file": bool(self._metadata.path),
                           "problems": problems}
        except Exception as e:
            self._state = {"state": "error", "message": f"{type(e).__name__}: {e}"}

    def _source_path(self, doc):
        src = doc.get("source")
        if not src:
            return None
        p = Path(src)
        if not p.is_absolute():
            p = BASE / "documents" / src
        return p if p.exists() else None

    def _chunk_key(self, i):
        """Global chunk number -> (document name, chunk number inside its document)."""
        n = int(self._index.doc_of[i])
        return self._index.docs[n]["name"], i - self._doc_start[n]

    def _bookmarked_chunks(self):
        """Bookmarks as global chunk numbers; stale ones (index changed) are skipped."""
        by_name = {d["name"]: n for n, d in enumerate(self._index.docs)}
        out = []
        for b in self._bookmarks.items:
            n = by_name.get(b["doc"])
            if n is not None and 0 <= b["chunk"] < self._index.docs[n]["n_chunks"]:
                out.append(self._doc_start[n] + b["chunk"])
        return out

    def _entry(self, i):
        """Everything needed to cite global chunk i."""
        n = int(self._index.doc_of[i])
        d = self._index.docs[n]
        page = self._index.extras[i].get("page")
        meta = self._metadata.lookup(d)
        m = meta or {}
        return {
            "citation": format_citation(meta, d, page),
            "author": m.get("author"), "title": m.get("title"), "year": m.get("year"),
            "metadata_found": meta is not None,
            "metadata_lines": metadata_lines(meta),
            "document": d["title"], "source": d.get("source"),
            "fragment": int(i), "page": page, "text": self._index.texts[i],
        }

    def _result(self, i, score=None, rank=None):
        n = int(self._index.doc_of[i])
        d = self._index.docs[n]
        e = self._entry(i)
        return {
            "rank": rank, "score": None if score is None else float(score), "chunk": int(i),
            "doc_id": n, "doc_title": d["title"],
            "page": e["page"],
            "has_source": self._source_path(d) is not None,
            "text": e["text"],
            "bookmarked": self._bookmarks.has(*self._chunk_key(i)),
            "metadata_found": e["metadata_found"],
            "metadata": {"author": e["author"], "title": e["title"], "year": e["year"]},
            "metadata_lines": e["metadata_lines"],
            "citation": e["citation"],
        }

    # ---- exposed to JavaScript ---------------------------------------------------
    def status(self):
        return dict(self._state)

    def search(self, query, k=5, doc=None):
        try:
            if self._state.get("state") != "ready":
                return {"error": "El motor de búsqueda aún no está listo."}
            query = str(query).strip()[:2000]
            if not query:
                return {"results": []}
            k = max(1, min(int(k), 50))
            doc = None if doc in (None, "") else int(doc)
            with self._lock:
                vec = self._encoder.encode(query)[0]
            out = [self._result(i, score, rank)
                   for rank, (i, score) in enumerate(self._index.search(vec, k, doc), 1)]
            return {"results": out}
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}"}

    def toggle_bookmark(self, chunk):
        """Bookmark / un-bookmark a result by its global `chunk` number."""
        try:
            if self._state.get("state") != "ready":
                return {"error": "El motor de búsqueda aún no está listo."}
            i = int(chunk)
            if not 0 <= i < len(self._index.texts):
                return {"error": "Fragmento inexistente."}
            with self._lock:
                now = self._bookmarks.toggle(*self._chunk_key(i))
            return {"bookmarked": now, "count": len(self._bookmarked_chunks())}
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}"}

    def list_bookmarks(self):
        """All bookmarked fragments, in the same shape as search results (score is null)."""
        try:
            if self._state.get("state") != "ready":
                return {"error": "El motor de búsqueda aún no está listo."}
            return {"results": [self._result(i) for i in self._bookmarked_chunks()]}
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}"}

    def export_citations(self):
        """Ask where to save, then write citations for every bookmark (.txt or .json)."""
        try:
            if self._state.get("state") != "ready":
                return {"error": "El motor de búsqueda aún no está listo."}
            chunks = self._bookmarked_chunks()
            if not chunks:
                return {"error": "No hay marcadores para exportar."}
            if self._window is None:
                return {"error": "La ventana no está disponible."}
            kind = getattr(getattr(webview, "FileDialog", None), "SAVE", None)
            if kind is None:
                kind = webview.SAVE_DIALOG          # pywebview < 5.0
            path = self._window.create_file_dialog(
                kind, save_filename="citas.txt",
                file_types=("Texto (*.txt)", "JSON (*.json)"))
            if not path:
                return {"cancelled": True}
            path = Path(path if isinstance(path, str) else path[0])
            if not path.suffix:
                path = path.with_suffix(".txt")
            entries = [self._entry(i) for i in chunks]
            export_citations([{k: v for k, v in e.items() if k != "metadata_lines"}
                              for e in entries], path)
            return {"exported": len(entries), "path": str(path),
                    "missing_metadata": sum(not e["metadata_found"] for e in entries)}
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}"}

    def open_source(self, doc_id):
        try:
            p = self._source_path(self._index.docs[int(doc_id)])
            if not p:
                return False
            if sys.platform.startswith("win"):
                os.startfile(str(p))
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(p)])
            else:
                subprocess.Popen(["xdg-open", str(p)])
            return True
        except Exception:
            return False


def main():
    page = UI / "index.html"
    if not page.exists() or not (UI / "style.css").exists():
        fatal(f"Faltan archivos de interfaz en {UI} (index.html, style.css).")
    api = Api()
    api._window = webview.create_window("Búsqueda semántica (sin conexión)", str(page),
                                        js_api=api, width=1150, height=740, min_size=(820, 520))
    webview.start(api._load, gui="qt")  # Qt WebEngine backend: no pythonnet / WebView2 needed


if __name__ == "__main__":
    main()
