"""Metadata lookup, bookmarks and citation export (no GUI, no model needed).

metadata.json (optional) maps a document's file name to its metadata:

    {
      "informe_2019.pdf": {"author": "Ana Pérez", "title": "Informe anual", "year": 2019},
      "otro.docx":        {"author": ["A. Gómez", "B. Ruiz"], "title": "...", "year": "2021"}
    }

Keys may be written with or without the file extension. A list of
[name, metadata] pairs is accepted as well. It is looked for in documents/metadata.json first, then next to the program.
bookmarks.json (created automatically) stores the user's bookmarked fragments.
"""
import json
import os
import tempfile
from datetime import datetime
from pathlib import Path

FIELDS = ("author", "title", "year")
NO_META = "No se encontraron los metadatos de este documento."


def _norm(s):
    return str(s).strip().casefold()


class MetadataStore:
    def __init__(self, candidates):
        self.path = None
        self.error = None      # human-readable problem loading the file, if any
        self.data = {}         # exact key -> metadata dict
        self.folded = {}       # casefolded key -> metadata dict
        for p in candidates:
            p = Path(p)
            if not p.is_file():
                continue
            self.path = p
            try:
                raw = json.loads(p.read_text(encoding="utf-8-sig"))
                if isinstance(raw, list):   # also accept [[name, {...}], ...]
                    pairs = [(e[0], e[1]) for e in raw
                             if isinstance(e, (list, tuple)) and len(e) == 2]
                elif isinstance(raw, dict):
                    pairs = list(raw.items())
                else:
                    raise ValueError("se esperaba {archivo: metadatos} o [[archivo, metadatos], ...]")
                for k, v in pairs:
                    if isinstance(v, dict):
                        self.data[str(k)] = v
                        self.folded[_norm(k)] = v
            except Exception as e:
                self.error = f"{p.name}: {type(e).__name__}: {e}"
            break

    def lookup(self, doc):
        """doc: index document dict {name, title, source}. Returns metadata dict or None."""
        src = doc.get("source")
        keys = []
        if src:
            base = os.path.basename(str(src))
            keys += [str(src), base, os.path.splitext(base)[0]]   # with and without extension
        keys += [doc.get("name"), doc.get("title")]
        for k in keys:
            if k and k in self.data:
                return self.data[k]
        for k in keys:
            if k and _norm(k) in self.folded:
                return self.folded[_norm(k)]
        return None


def _clean(meta, field):
    """Return the field as a display string, or '' if missing/empty."""
    if not meta:
        return ""
    v = meta.get(field)
    if isinstance(v, (list, tuple)):
        v = "; ".join(str(x).strip() for x in v if str(x).strip())
    return "" if v is None else str(v).strip()


def metadata_lines(meta):
    """Lines for the preview pane. Always returns at least one line."""
    if meta is None:
        return [NO_META]
    labels = {"author": "Autor", "title": "Título", "year": "Año"}
    lines = []
    for f in FIELDS:
        val = _clean(meta, f)
        lines.append(f"{labels[f]}: {val if val else '(no indicado)'}")
    return lines


def format_citation(meta, doc, page=None):
    """One-line citation, e.g. 'Ana Pérez (2019). Informe anual. pág. 4.'"""
    name = doc.get("source") or doc.get("title") or doc.get("name") or "?"
    if meta is None:
        return f"[{NO_META[:-1]}: «{name}»]"
    author, title, year = (_clean(meta, f) for f in FIELDS)
    parts = []
    if author:
        parts.append(author + (f" ({year})" if year else ""))
    elif year:
        parts.append(f"({year})")
    if title:
        parts.append(title)
    cit = ". ".join(p.rstrip(".") for p in parts)
    if page is not None:
        cit += f", pág. {page}"
    missing = [f for f, v in zip(("autor", "título", "año"), (author, title, year)) if not v]
    if not cit:
        cit = f"[Sin datos bibliográficos para «{name}»]"
    else:
        cit += "."
    if missing:
        cit += f" [Faltan: {', '.join(missing)}]"
    return cit


class Bookmarks:
    """Bookmarked fragments, keyed by (document name, fragment number inside that document)."""

    def __init__(self, path):
        self.path = Path(path)
        self.items = []     # [{"doc": name, "chunk": local_index, "added": iso8601}]
        self.error = None
        if self.path.is_file():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                self.items = [b for b in raw
                              if isinstance(b, dict) and "doc" in b and isinstance(b.get("chunk"), int)]
            except Exception as e:
                self.error = f"{self.path.name}: {type(e).__name__}: {e}"

    def has(self, doc, chunk):
        return any(b["doc"] == doc and b["chunk"] == chunk for b in self.items)

    def toggle(self, doc, chunk):
        """Returns True if the fragment is now bookmarked."""
        if self.has(doc, chunk):
            self.items = [b for b in self.items if not (b["doc"] == doc and b["chunk"] == chunk)]
            now = False
        else:
            self.items.append({"doc": doc, "chunk": chunk,
                               "added": datetime.now().isoformat(timespec="seconds")})
            now = True
        self.save()
        return now

    def save(self):
        """Write atomically so a crash can't leave a half-written file."""
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self.items, f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.path)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise


def export_citations(entries, path):
    """entries: list of dicts with keys citation, author, title, year, metadata_found,
    document, source, fragment, page, text. Format chosen by extension (.json or text)."""
    path = Path(path)
    if path.suffix.lower() == ".json":
        path.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
        return
    blocks = []
    for n, e in enumerate(entries, 1):
        lines = [f"[{n}] {e['citation']}"]
        if e["source"]:
            lines.append(f"    Archivo: {e['source']}")
        lines.append(f"    Fragmento {e['fragment']}" + (f", pág. {e['page']}" if e["page"] is not None else ""))
        lines.append("")
        lines.append("    " + e["text"].strip().replace("\n", "\n    "))
        blocks.append("\n".join(lines))
    path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
