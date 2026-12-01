"""Fetch or import the course dataset, verify bytes, then install it atomically."""

import argparse
import hashlib
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

URL = (
    "https://cloud.tsinghua.edu.cn/d/9f0b20575828433dacf2/files/?p=%2Fdataset.zip&dl=1"
)
SHA = "a5fdbe5774d60cdd3e1e1791410e44f163126ab122407b45e706768b72ad71b8"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", type=Path, help="Existing course dataset.zip")
    args = parser.parse_args()
    root = Path("data")
    root.mkdir(exist_ok=True)
    target = root / "eai"
    if target.exists():
        for task in ("lift", "stack", "sort"):
            if not (target / task / "meta/info.json").is_file():
                raise SystemExit(f"Incomplete {target}. Move it aside and retry.")
        print(f"Using existing {target}")
        return
    with TemporaryDirectory(dir=root) as temp:
        stage = Path(temp)
        path = args.zip
        if path is None:
            path = stage / "dataset.zip"
            print("Downloading course demonstrations (830 MiB)...", flush=True)
            with urlopen(URL, timeout=90) as response, path.open("wb") as dest:
                shutil.copyfileobj(response, dest)
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
                raise SystemExit("Archive differs from the verified course release")
        with ZipFile(path) as archive:
            archive.extractall(stage)
        (stage / "eai").rename(target)
    print(target)


if __name__ == "__main__":
    main()
