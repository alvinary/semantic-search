from pathlib import Path
import subprocess
import sys

BASE_DIR = Path(__file__).resolve().parent
TARGET_DIR = BASE_DIR / "sources"
INDEX_DIR = BASE_DIR / "index"
SCRIPT_PATH = BASE_DIR / "prepare_index.py"

def main() -> None:
    md_paths = sorted(TARGET_DIR.glob("*.md"))
    print(f"Found {len(md_paths)} Markdown file(s) in {TARGET_DIR}")

    for md_path in md_paths:
        directory_path = INDEX_DIR / md_path.stem
        if directory_path.is_dir():
            print(f"Skipping (already exists): {directory_path.name}")
            continue

        print(f"Processing: {md_path.name}")
        subprocess.run(
            [sys.executable, str(SCRIPT_PATH), str(md_path)],
            check=True,
        )


if __name__ == "__main__":
    main()
