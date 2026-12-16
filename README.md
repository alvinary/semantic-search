## Dependencies

The application depends on `onnxruntime`, `tokenizers` (version 0.23) and `numpy` for running the models, `docling` for exporting PDFs to markdown, and on `pywebui[qt]`, `PySide6` and `QtPy` for running the web-like UI. 

The Tkinter interface should work out of the box with no additional dependencies.

## Usage

`to_markdwon.py` converts a PDF to markdown. It downloads a docling model every time, so consider using glob and run the same model on a batch of files instead of just calling it once per file you need to convert.

`prepare_index.py` takes in a document, chunks it, and prepares the embeddings on the `index/` directory. Once embeddings are exported, the user only needs numpy, the onnx runtime, and the serialized model.

`search_web.py` is the web-like UI.

Metadata is read from the JSON in `documents/`.
