from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

from src.utils import ensure_dirs


DATASET_REF = "wanghaohan/confused-eeg"


def download_dataset(raw_dir: Path, force: bool = False) -> Path:
    raw_dir = Path(raw_dir)
    output_dir = raw_dir / "confused"
    ensure_dirs(output_dir)
    eeg_csv = output_dir / "EEG_data.csv"
    if eeg_csv.exists() and not force:
        return output_dir

    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(DATASET_REF, path=output_dir, unzip=True)

    if not eeg_csv.exists():
        raise FileNotFoundError("EEG_data.csv not found after download. Check Kaggle credentials.")
    return output_dir
