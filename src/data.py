"""Data loading utilities, reused across client projects."""
from pathlib import Path
import urllib.request

import pandas as pd

# Part 1: paths. ROOT is the project folder, so paths work from the terminal or a notebook.
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


# Part 2: general downloader. Reusable for any client file; skips files you already have.
def download_if_missing(url: str, dest: Path) -> Path:
    """Download url to dest unless the file already exists."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"Downloading {url} -> {dest}")
        urllib.request.urlretrieve(url, dest)
    return dest


# Part 3: Banking77-specific loader.
BANKING77_URLS = {
    "train": "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv",
    "test": "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv",
}


def load_banking77() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train, test) DataFrames, downloading the CSVs on first use."""
    frames = []
    for split, url in BANKING77_URLS.items():
        path = download_if_missing(url, DATA_DIR / "banking77" / f"{split}.csv")
        frames.append(pd.read_csv(path, skipinitialspace=True))
    return frames[0], frames[1]