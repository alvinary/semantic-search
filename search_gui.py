"""Tkinter front-end: offline semantic search over every document indexed in index/."""
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from bge_onnx import BGEM3Onnx
from index_store import load_index

BASE = Path(sys.argv[0]).resolve().parent
ALL_DOCS = "Todos los documentos"


def check_model_files(model_dir):
    """Return a human-readable error, or None if model/ looks complete."""
    onnx, tok = model_dir / "model_quantized.onnx", model_dir / "tokenizer.json"
    if not tok.exists():
        return f"Falta {tok}"
    if not onnx.exists():
        return f"Falta {onnx}"
    if onnx.stat().st_size < 50_000_000 and not list(model_dir.glob("model_quantized*.data")):
        return ("El modelo parece incompleto: falta el archivo de pesos "
                "'model_quantized.onnx.data' en la carpeta model/.")
    return None


class App:
    def __init__(self, root):
        self.root = root
        self.encoder = None
        self.index = None
        self.hits = []
        self.q = queue.Queue()

        root.title("Búsqueda semántica (sin conexión)")
        root.geometry("1050x680")
        root.minsize(800, 500)

        top = ttk.Frame(root, padding=8)
        top.pack(fill="x")
        self.entry = ttk.Entry(top, font=("Segoe UI", 11))
        self.entry.pack(side="left", fill="x", expand=True)
        self.entry.bind("<Return>", lambda e: self.start_search())
        self.doc_var = tk.StringVar(value=ALL_DOCS)
        self.doc_box = ttk.Combobox(top, textvariable=self.doc_var, state="readonly", width=32,
                                    values=[ALL_DOCS])
        self.doc_box.pack(side="left", padx=6)
        ttk.Label(top, text="Resultados:").pack(side="left")
        self.k_var = tk.IntVar(value=5)
        ttk.Spinbox(top, from_=1, to=50, width=4, textvariable=self.k_var).pack(side="left", padx=(2, 6))
        self.btn = ttk.Button(top, text="Buscar", command=self.start_search)
        self.btn.pack(side="left")

        panes = ttk.PanedWindow(root, orient="horizontal")
        panes.pack(fill="both", expand=True, padx=8, pady=(0, 4))

        left = ttk.Frame(panes)
        self.tree = ttk.Treeview(left, columns=("score", "doc", "frag"), show="headings",
                                 selectmode="browse")
        self.tree.heading("score", text="Similitud")
        self.tree.heading("doc", text="Documento")
        self.tree.heading("frag", text="Frag.")
        self.tree.column("score", width=70, anchor="center")
        self.tree.column("doc", width=230)
        self.tree.column("frag", width=50, anchor="center")
        self.tree.pack(fill="both", expand=True)
        self.tree.bind("<<TreeviewSelect>>", self.show_selected)
        panes.add(left, weight=1)

        right = ttk.Frame(panes)
        self.text = tk.Text(right, wrap="word", font=("Segoe UI", 10), padx=8, pady=8,
                            state="disabled")
        sb = ttk.Scrollbar(right, command=self.text.yview)
        self.text.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.text.pack(side="left", fill="both", expand=True)
        panes.add(right, weight=2)

        bottom = ttk.Frame(root, padding=(8, 0, 8, 6))
        bottom.pack(fill="x")
        self.status = tk.StringVar(value="Cargando modelo e índice...")
        ttk.Label(bottom, textvariable=self.status).pack(side="left")
        self.open_btn = ttk.Button(bottom, text="Abrir documento original",
                                   command=self.open_source, state="disabled")
        self.open_btn.pack(side="right")

        self.entry.configure(state="disabled")
        self.btn.configure(state="disabled")
        threading.Thread(target=self.load_worker, daemon=True).start()
        self.root.after(100, self.poll)

    # ---- background work ---------------------------------------------------
    def load_worker(self):
        try:
            err = check_model_files(BASE / "model")
            if err:
                raise RuntimeError(err)
            enc = BGEM3Onnx(BASE / "model")
            idx = load_index(BASE / "index")
            self.q.put(("loaded", enc, idx))
        except Exception as e:
            self.q.put(("fatal", f"{type(e).__name__}: {e}"))

    def search_worker(self, query, k, doc):
        try:
            vec = self.encoder.encode(query)[0]
            self.q.put(("results", self.index.search(vec, k, doc)))
        except Exception as e:
            self.q.put(("error", f"{type(e).__name__}: {e}"))

    def poll(self):
        try:
            while True:
                msg = self.q.get_nowait()
                getattr(self, "on_" + msg[0])(*msg[1:])
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    # ---- queue handlers (run in the UI thread) -------------------------------
    def on_loaded(self, enc, idx):
        self.encoder, self.index = enc, idx
        names = [d["title"] for d in idx.docs]
        self.doc_box.configure(values=[ALL_DOCS] + names)
        self.entry.configure(state="normal")
        self.btn.configure(state="normal")
        self.entry.focus()
        self.status.set(f"Listo: {len(idx.docs)} documento(s), {len(idx.texts)} fragmentos.")
        if idx.problems:
            messagebox.showwarning("Índices omitidos",
                                   "Estos índices no se cargaron:\n\n" + "\n".join(idx.problems))
        if not idx.docs:
            messagebox.showinfo("Sin documentos", "No se encontró ningún documento indexado en index/.")

    def on_fatal(self, msg):
        self.status.set("Error al iniciar.")
        messagebox.showerror("No se pudo iniciar", msg)

    def on_error(self, msg):
        self.btn.configure(state="normal")
        self.status.set("Error en la búsqueda.")
        messagebox.showerror("Error", msg)

    def on_results(self, hits):
        self.hits = hits
        self.tree.delete(*self.tree.get_children())
        for n, (i, s) in enumerate(hits):
            doc = self.index.docs[int(self.index.doc_of[i])]
            self.tree.insert("", "end", iid=str(n), values=(f"{s:.3f}", doc["title"], i))
        self.btn.configure(state="normal")
        self.status.set(f"{len(hits)} resultado(s).")
        if hits:
            self.tree.selection_set("0")
        else:
            self.set_text("")
            self.open_btn.configure(state="disabled")

    # ---- user actions ---------------------------------------------------------
    def start_search(self):
        query = self.entry.get().strip()
        if not query or self.encoder is None:
            return
        sel = self.doc_box.current()
        doc = None if sel <= 0 else sel - 1
        self.btn.configure(state="disabled")
        self.status.set("Buscando...")
        threading.Thread(target=self.search_worker,
                         args=(query, int(self.k_var.get()), doc), daemon=True).start()

    def set_text(self, s):
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.insert("1.0", s)
        self.text.configure(state="disabled")

    def current_doc(self):
        sel = self.tree.selection()
        if not sel:
            return None
        return self.index.docs[int(self.index.doc_of[self.hits[int(sel[0])][0]])]

    def show_selected(self, _event=None):
        sel = self.tree.selection()
        if not sel:
            return
        i, score = self.hits[int(sel[0])]
        doc = self.index.docs[int(self.index.doc_of[i])]
        extra = self.index.extras[i]
        head = f"{doc['title']}  |  fragmento {i}  |  similitud {score:.3f}"
        if "page" in extra:
            head += f"  |  pág. {extra['page']}"
        self.set_text(head + "\n\n" + self.index.texts[i])
        self.open_btn.configure(state="normal" if self.source_path(doc) else "disabled")

    def source_path(self, doc):
        src = doc.get("source")
        if not src:
            return None
        p = Path(src)
        if not p.is_absolute():
            p = BASE / "documents" / src
        return p if p.exists() else None

    def open_source(self):
        doc = self.current_doc()
        p = self.source_path(doc) if doc else None
        if not p:
            return
        if sys.platform.startswith("win"):
            os.startfile(str(p))
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(p)])
        else:
            subprocess.Popen(["xdg-open", str(p)])


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
