"""Run ONCE on your dev machine (not shipped to users).

1. Exports BAAI/bge-m3 to ONNX and quantizes it to int8   -> model/
2. Chunks the text file and embeds the chunks with THAT SAME ONNX model -> index/

Usage:
    pip install -U transformers torch onnx onnxruntime tokenizers numpy
    python prepare_index.py TIL_1815_plain_text.txt
"""
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FP32_DIR = HERE / "onnx_fp32"      # temporary, NOT shipped
MODEL_DIR = HERE / "model"         # shipped
INDEX_DIR = HERE / "index"         # shipped

CHUNK_WORDS = 300   # ~500-600 tokens in Spanish
STRIDE_WORDS = 150  # 50% overlap


def export_fp32():
    """Export BGE-M3 to ONNX with plain torch (no optimum)."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    class Wrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask):
            return self.m(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

    FP32_DIR.mkdir(exist_ok=True)
    tok = AutoTokenizer.from_pretrained("BAAI/bge-m3")
    tok.save_pretrained(FP32_DIR)  # writes tokenizer.json
    model = AutoModel.from_pretrained("BAAI/bge-m3", attn_implementation="eager").eval()
    dummy = tok(["hola mundo", "un texto de ejemplo algo más largo"], return_tensors="pt", padding=True)
    with torch.no_grad():
        torch.onnx.export(
            Wrapper(model),
            (dummy["input_ids"], dummy["attention_mask"]),
            str(FP32_DIR / "model.onnx"),
            input_names=["input_ids", "attention_mask"],
            output_names=["last_hidden_state"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "last_hidden_state": {0: "batch", 1: "seq"},
            },
            opset_version=17,
            dynamo=False,
        )


def build_model():
    if (MODEL_DIR / "model_quantized.onnx").exists() and (MODEL_DIR / "tokenizer.json").exists():
        print(f"{MODEL_DIR} already has the model, skipping export.")
        return
    from onnxruntime.quantization import QuantType, quantize_dynamic

    print("Exporting BAAI/bge-m3 to ONNX (downloads ~2 GB, takes a few minutes)...")
    export_fp32()

    MODEL_DIR.mkdir(exist_ok=True)
    print("Quantizing to int8...")
    quantize_dynamic(
        str(FP32_DIR / "model.onnx"),
        str(MODEL_DIR / "model_quantized.onnx"),
        weight_type=QuantType.QInt8,
        use_external_data_format=True,
    )
    shutil.copy(FP32_DIR / "tokenizer.json", MODEL_DIR / "tokenizer.json")
    print("model/ ready:", sorted(p.name for p in MODEL_DIR.iterdir()))


def load_chunks(path):
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    text = text.replace("<!-- image -->", " ")
    words = re.sub(r"\s+", " ", text).strip().split(" ")
    chunks, i = [], 0
    while True:
        chunks.append(" ".join(words[i:i + CHUNK_WORDS]))
        if i + CHUNK_WORDS >= len(words):
            break
        i += STRIDE_WORDS
    return chunks


def safe_folder(name):
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name).strip(" .") or "documento"


def main(txt_path, name=None, model_dir=None, overwrite=False):
    global MODEL_DIR
    if model_dir:
        MODEL_DIR = Path(model_dir).resolve()
        missing = [f for f in ("model_quantized.onnx", "tokenizer.json") if not (MODEL_DIR / f).exists()]
        if missing:
            sys.exit(f"--model-dir {MODEL_DIR} is missing: {', '.join(missing)}")
        print(f"Using existing model in {MODEL_DIR}")
    else:
        build_model()

    sys.path.insert(0, str(HERE))
    from bge_onnx import BGEM3Onnx

    txt_path = Path(txt_path)
    name = name or txt_path.stem
    out_dir = INDEX_DIR / safe_folder(name)
    if out_dir.exists() and not overwrite:
        sys.exit(f"{out_dir} already exists. Pick another name, or pass --overwrite to replace it.")

    chunks = load_chunks(txt_path)
    print(f"{len(chunks)} chunks")

    enc = BGEM3Onnx(MODEL_DIR)
    emb = enc.encode(chunks, batch_size=4, progress=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "embeddings.npy", emb)
    (out_dir / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    (out_dir / "meta.json").write_text(
        json.dumps({"title": name, "source": txt_path.name}, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_dir} (embeddings.npy {emb.shape}, chunks.json, meta.json)")
    print("Copy the original file into documents/ if you want the 'open original' button to work.")
    print("You can now delete onnx_fp32/ (about 2 GB).")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Embed a text file into index/<name>/")
    ap.add_argument("textfile")
    ap.add_argument("name", nargs="?", help="index name (default: file name)")
    ap.add_argument("--model-dir", help="existing folder with the quantized model; skips the export")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing index of the same name")
    a = ap.parse_args()
    main(a.textfile, a.name, a.model_dir, a.overwrite)
