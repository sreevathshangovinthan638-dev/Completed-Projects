"""Public CI guard for repository contents. No data or network required."""

import json
import subprocess
from pathlib import Path


def check():
    root = Path(
        subprocess.check_output(
            ["git", "rev-parse", "--show-toplevel"], text=True
        ).strip()
    )
    files = (
        subprocess.check_output(["git", "ls-files", "-z"], cwd=root)
        .decode()
        .split(chr(0))
    )
    for name in filter(None, files):
        p = root / name
        if p.is_symlink() or p.stat().st_size > 1_000_000:
            raise ValueError(f"Unexpected large file or symlink: {name}")
        if p.suffix.lower() not in {
            ".md",
            ".cff",
            ".yaml",
            ".yml",
            ".py",
            ".ipynb",
        } and p.name not in {"requirements.txt", "LICENSE", ".gitignore"}:
            raise ValueError(f"Review file type before release: {name}")
        if p.suffix == ".ipynb":
            for cell in json.loads(p.read_text(encoding="utf8"))["cells"]:
                if cell.get("outputs") or cell.get("attachments"):
                    raise ValueError(f"Remove notebook outputs or attachments: {name}")


if __name__ == "__main__":
    check()
