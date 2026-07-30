"""
Download the processed UT-HAR CSI data into ./data/.

The benchmark data lives in a shared Google Drive folder (contains several
datasets as zip files). This script fetches and unzips UT_HAR.zip automatically.

If Google Drive rate-limits the automated download, open the folder link printed
below, download UT_HAR.zip manually into the data/ folder, then run:
    cd data && unzip UT_HAR.zip
"""
import glob
import zipfile
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C  # noqa: E402


def main():
    try:
        import gdown
    except ImportError:
        print("gdown not installed. Run:  pip install gdown")
        sys.exit(1)

    C.DATA_DIR.mkdir(exist_ok=True)

    # --- Check if already extracted ---
    if (C.UT_HAR_DIR / "data").exists() and (C.UT_HAR_DIR / "label").exists():
        print(f"UT_HAR already extracted at {C.UT_HAR_DIR}")
        print("data files :", glob.glob(str(C.UT_HAR_DIR / "data" / "*")))
        print("label files:", glob.glob(str(C.UT_HAR_DIR / "label" / "*")))
        return

    # --- Check if zip already downloaded ---
    zip_path = C.DATA_DIR / "UT_HAR.zip"
    if zip_path.exists():
        print(f"Found existing {zip_path}, skipping download.")
    else:
        print(f"Downloading benchmark data into {C.DATA_DIR} ...")
        print(f"Source: {C.GDRIVE_FOLDER}\n")
        try:
            gdown.download_folder(
                C.GDRIVE_FOLDER,
                output=str(C.DATA_DIR),
                quiet=False,
                use_cookies=False
            )
        except Exception as e:
            print("\nAutomated download failed:", e)
            print(f"Manual fallback: open {C.GDRIVE_FOLDER}")
            print(f"Download UT_HAR.zip into {C.DATA_DIR}, then re-run this script.")
            return

    # --- Unzip UT_HAR.zip ---
    if zip_path.exists():
        print(f"\nExtracting {zip_path} ...")
        with zipfile.ZipFile(zip_path, 'r') as z:
            z.extractall(C.DATA_DIR)
        print("Extraction complete.")
    else:
        print(f"UT_HAR.zip not found at {zip_path}")
        print("Check your data/ folder manually.")
        return

    # --- Verify ---
    if (C.UT_HAR_DIR / "data").exists() and (C.UT_HAR_DIR / "label").exists():
        print(f"\nUT-HAR ready at {C.UT_HAR_DIR}")
        print("data files :", glob.glob(str(C.UT_HAR_DIR / "data" / "*")))
        print("label files:", glob.glob(str(C.UT_HAR_DIR / "label" / "*")))
        print("\nAll good! Now run:  python main.py --all")
    else:
        print(f"\nExtracted but can't find data/ and label/ under {C.UT_HAR_DIR}")
        print("Contents of data/:", list(C.DATA_DIR.iterdir()))


if __name__ == "__main__":
    main()
