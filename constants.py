from pathlib import Path

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data"
DATA_FILENAME = "adult.data"
DATA_FILEPATH = DATA_DIR / DATA_FILENAME

SEED = 2026