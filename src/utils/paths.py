"""Single source of truth for dataset paths. Reads configs/paths.yaml.

All scripts should import from here rather than hardcoding dataset roots.
Moving extracted data to a new location is then a one-line yaml edit.
"""
from pathlib import Path
import yaml

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_CFG: dict | None = None


def load_paths() -> dict:
    """Load and cache configs/paths.yaml."""
    global _CFG
    if _CFG is None:
        with open(_PROJECT_ROOT / "configs" / "paths.yaml") as f:
            _CFG = yaml.safe_load(f)
    return _CFG


def ntnu_data_root() -> Path:
    """Canonical root for all extracted NTNU/Dumbbell datasets."""
    return Path(load_paths()["ntnu_data_root"])


def ntnu_seq_dir(seq: str) -> Path:
    """Per-sequence directory under the NTNU root (e.g. 'mclab_1', 'dumbbell')."""
    return ntnu_data_root() / seq
