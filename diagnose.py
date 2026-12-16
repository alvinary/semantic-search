"""Put next to search_app.py. Each step runs in its own process, so a silent crash is still reported."""
import os
import platform
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent

STEPS = [
    ("import numpy", "import numpy; print(numpy.__version__)"),
    ("import onnxruntime", "import onnxruntime; print(onnxruntime.__version__)"),
    ("import tokenizers", "import tokenizers; print(tokenizers.__version__)"),
    ("load tokenizer", "from tokenizers import Tokenizer; Tokenizer.from_file('model/tokenizer.json')"),
    ("load model", "from bge_onnx import BGEM3Onnx; BGEM3Onnx('model')"),
    ("encode a query", "from bge_onnx import BGEM3Onnx; print(BGEM3Onnx('model').encode('hola').shape)"),
    ("load index", "from index_store import load_index; i = load_index('index'); "
                   "print(len(i.texts), 'chunks;', i.problems)"),
]


def say(*a):
    print(*a, flush=True)


say("Python:", sys.version)
say("Executable:", sys.executable)
say("Windows:", platform.platform(), "| CPU:", platform.processor())
say("Folder:", BASE)

if os.name == "nt":
    system32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    for dll in ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll", "msvcp140_1.dll"):
        say(dll, "found" if (system32 / dll).exists() else "MISSING")

say("\nModel files:")
for f in sorted((BASE / "model").glob("*")):
    say(f"  {f.name}: {f.stat().st_size:,} bytes")

for name, code in STEPS:
    say(f"\n--- {name} ---")
    try:
        r = subprocess.run([sys.executable, "-X", "faulthandler", "-c", code], cwd=BASE,
                           capture_output=True, text=True, errors="replace", timeout=240)
    except subprocess.TimeoutExpired:
        say("HUNG (more than 240 s)")
        continue
    say((r.stdout + r.stderr).strip()[-2000:])
    say("OK" if r.returncode == 0 else f"FAILED, exit code {r.returncode} "
                                       f"(0x{r.returncode & 0xFFFFFFFF:08X})")
