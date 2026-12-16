from pathlib import Path
import subprocess
import sys

TARGET_DIR = Path("/sources")
INDEX_DIR = Path("/index")
SCRIPT_PATH = Path("prepare_index.py")  # Update if it's in another folder


def main() -> None:
    for md_path in sorted(TARGET_DIR.glob("*.md")):
        directory_path = INDEX_DIR / pdf_path.with_suffix("")
        if directory_path.exists():
            print(f"Skipping (already exists): {directory_path_path.name}")
            continue

        print(f"Processing: {md_path.name}")
        subprocess.run(
            [sys.executable, str(SCRIPT_PATH), str(md_path)],
            check=True,
        )

if __name__ == "__main__":
    main()