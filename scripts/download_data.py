"""Download the SECOM dataset from the UCI Machine Learning Repository.

Dataset: SECOM (McCann & Johnston, 2008), licensed CC BY 4.0.
https://archive.ics.uci.edu/dataset/179/secom
"""
import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/179/secom.zip"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
FILES = ("secom.data", "secom_labels.data", "secom.names")


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    if all((DATA_DIR / name).is_file() for name in FILES):
        print(f"Data already present in {DATA_DIR}")
        return
    print(f"Downloading {URL} ...")
    with urllib.request.urlopen(URL, timeout=60) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    for name in FILES:
        member = next(m for m in archive.namelist() if m.endswith(name))
        (DATA_DIR / name).write_bytes(archive.read(member))
        print(f"  saved data/{name}")


if __name__ == "__main__":
    main()
