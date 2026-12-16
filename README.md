# BGE-M3 offline search (ONNX Runtime + Tkinter + Nuitka, CPU, Windows)

## Folder layout (next to search_gui.py / search_gui.exe)
    model/      tokenizer.json, model_quantized.onnx, model_quantized.onnx.data
    index/      one subfolder per document: embeddings.npy, chunks.json, meta.json
                (old pilot files directly in index/ still load as "Índice original")
    documents/  (optional) original files, so "Abrir documento original" works

## 1. Index documents (dev machine / Colab)
    pip install -U transformers torch onnx onnxruntime tokenizers numpy
    python prepare_index.py TIL_1815_plain_text.txt            # index/TIL_1815_plain_text/
    python prepare_index.py otro.txt "Nombre visible"          # more documents, same model/
The first run exports + quantizes the model; later runs reuse model/.

## 2. Try it
    python search_gui.py

## 3. Build (Windows, Python 3.12 recommended)
    build_windows.bat      ->  dist\search_gui.dist\search_gui.exe

Incomplete or corrupted index folders are skipped, and listed in a warning at startup.
meta.json: {"title": "...", "source": "file name inside documents/"}
chunks.json may hold dicts {"text": ..., "page": ...}; the page is shown if present.

## Web-style UI (pywebview + Qt WebEngine + Tailwind) -- search_web.py
    pip install --only-binary :all: onnxruntime tokenizers numpy PySide6 QtPy proxy_tools bottle typing_extensions
    pip install --no-deps pywebview        # --no-deps skips pythonnet (Windows-only dependency, not needed for Qt)
    python search_web.py                   # try it first
    build_windows_web.bat                  # Nuitka build -> dist\search_web.dist\search_web.exe
Uses the Qt backend (bundled Chromium), so it does not depend on WebView2 or pythonnet.
If you change classes in ui/index.html, rebuild the CSS (standalone Tailwind CLI, no Node needed):
    cd ui && tailwindcss -i input.css -o style.css --minify
The built ui/style.css is already included.

## prepare_index.py extras
    --model-dir <folder>   use an existing quantized model, skip the export
    --overwrite            replace an existing index/<name>/ (otherwise it refuses)
