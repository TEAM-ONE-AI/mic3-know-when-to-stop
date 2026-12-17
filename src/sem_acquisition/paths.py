"""Resolve a checked-out repository, including editable installs."""
from pathlib import Path

def project_root() -> Path:
    source_root = Path(__file__).resolve().parents[2]
    for candidate in (source_root, Path.cwd(), *Path.cwd().parents):
        if (candidate / "data/cache_manifest.json").is_file() and (candidate / "config/reproduction.toml").is_file():
            return candidate
    raise FileNotFoundError("Run from the checked-out Know When to Stop repository.")

ROOT = project_root()
