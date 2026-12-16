"""Minimal BGE-M3 dense encoder on ONNX Runtime (CPU). No PyTorch needed.

Used both to embed the corpus chunks (prepare_index.py) and the user's
queries (search_app.py), so both sides use exactly the same model files.
"""
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


class BGEM3Onnx:
    def __init__(self, model_dir, onnx_name="model_quantized.onnx", max_length=1024):
        model_dir = Path(model_dir)
        self.tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tok.enable_truncation(max_length=max_length)
        pad_id = self.tok.token_to_id("<pad>")
        self.tok.enable_padding(pad_id=pad_id if pad_id is not None else 1, pad_token="<pad>")

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(
            str(model_dir / onnx_name), opts, providers=["CPUExecutionProvider"]
        )
        self.input_names = {i.name for i in self.sess.get_inputs()}

    def encode(self, texts, batch_size=8, progress=False):
        """Return L2-normalised dense vectors, shape (len(texts), 1024), float32."""
        if isinstance(texts, str):
            texts = [texts]
        out = []
        for start in range(0, len(texts), batch_size):
            enc = self.tok.encode_batch(texts[start:start + batch_size])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feeds = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.input_names:
                feeds["token_type_ids"] = np.zeros_like(ids)
            hidden = self.sess.run(None, feeds)[0]      # (batch, seq, 1024)
            cls = hidden[:, 0, :]                       # BGE-M3 dense = CLS token
            cls = cls / np.linalg.norm(cls, axis=1, keepdims=True)
            out.append(cls.astype(np.float32))
            if progress:
                print(f"  embedded {min(start + batch_size, len(texts))}/{len(texts)}", flush=True)
        return np.vstack(out)


def check_model_files(model_dir):
    """Return a human-readable problem description, or None if model/ looks complete."""
    model_dir = Path(model_dir)
    onnx, tok = model_dir / "model_quantized.onnx", model_dir / "tokenizer.json"
    if not tok.exists():
        return f"Falta {tok}"
    if not onnx.exists():
        return f"Falta {onnx}"
    if onnx.stat().st_size < 50_000_000 and not list(model_dir.glob("model_quantized*.data")):
        return ("El modelo parece incompleto: falta el archivo de pesos "
                "'model_quantized.onnx.data' en la carpeta model/.")
    return None
