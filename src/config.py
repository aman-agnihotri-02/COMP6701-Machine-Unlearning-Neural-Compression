"""Configuration loading and project paths."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
DATA_DIR = ROOT / "data"
INDEX_DIR = ROOT / "indices"
CKPT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"


def load_config(name="default.json"):
    """Load the fixed settings, overlaid with configs/tuned.json if tuning has been run."""
    with open(CONFIG_DIR / name) as f:
        cfg = json.load(f)
    tuned = CONFIG_DIR / "tuned.json"
    if name == "default.json" and tuned.exists():
        with open(tuned) as f:
            cfg["unlearn"].update(json.load(f)["unlearn"])
    return cfg
