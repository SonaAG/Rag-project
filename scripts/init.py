import shutil
from pathlib import Path


def init():
    root = Path(__file__).resolve().parent.parent

    src_data = root / "ai_tools.json"
    dst_data = root / "data" / "ai_tools.json"

    if src_data.exists():
        shutil.copy2(src_data, dst_data)
        print(f"[init] Copied {src_data} -> {dst_data}")
    else:
        print(f"[init] WARNING: {src_data} not found. Place ai_tools.json in project root.")

    print("[init] Run `python -m src.main --build` to build the index.")
    print("[init] Run `python -m src.main --interactive` to chat.")
    print("[init] Run `python -m src.main --eval --gate` to run CI gate.")


if __name__ == "__main__":
    init()
