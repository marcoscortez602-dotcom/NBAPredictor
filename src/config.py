"""
Project settings in one place: which seasons to use, how they split into
train/validation/test, and the tuning knobs used when building features.
Change a value here and everything that imports it follows.
"""
from pathlib import Path

#Paths
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"   # add to .gitignore

#Seasons and chronological split (60/20/20)
SEASONS = ["2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]
TRAIN_SEASONS = ["2021-22", "2022-23", "2023-24"]
VAL_SEASONS = ["2024-25"]
TEST_SEASONS = ["2025-26"]


def assign_split(season):
    """Return 'train', 'val' or 'test' for a season label like '2024-25'."""
    if season in TRAIN_SEASONS:
        return "train"
    if season in VAL_SEASONS:
        return "val"
    if season in TEST_SEASONS:
        return "test"
    raise ValueError(f"Season {season} is not in the split")


#Feature settings
K_SHRINKAGE = 20        # placeholder; tune on validation only
ROTATION_GAMES = 10     # opponent's last N games used to estimate their rotation
MIN_MPG = 15            # keep players averaging at least this many minutes