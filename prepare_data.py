"""Extract verified NASA C-MAPSS files from the original archive, or download it."""

import argparse
import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path
from zipfile import ZipFile

from cmapss import SUBSETS
from storage import atomic_write

SOURCE = "https://zenodo.org/records/15346912/files/CMAPSSData.zip?download=1"
ZIP_SHA256 = "74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f"


def extract(archive, destination, subsets):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ZIP_SHA256:
        raise ValueError("SHA-256 differs from the verified NASA C-MAPSS archive.")
    destination.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as zipfile:
        for subset in subsets:
            for kind in ("train", "test", "RUL"):
                name = f"{kind}_{subset}.txt"
                data = zipfile.read(name)
                path = destination / name
                if path.exists():
                    if path.read_bytes() != data:
                        raise ValueError(
                            f"{path} already exists with different contents."
                        )
                else:
                    atomic_write(
                        path, lambda stream, content=data: stream.write(content)
                    )
                print(f"{name}: {len(data):,} bytes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    p.add_argument("--archive", type=Path, help="Use a local CMAPSSData.zip")
    p.add_argument("--subsets", nargs="+", choices=SUBSETS, default=list(SUBSETS))
    args = p.parse_args()
    if args.archive:
        extract(args.archive, args.destination, args.subsets)
    else:
        args.destination.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.destination) as folder:
            path = Path(folder) / "CMAPSSData.zip"
            with (
                urllib.request.urlopen(SOURCE, timeout=60) as remote,
                path.open("wb") as local,
            ):
                shutil.copyfileobj(remote, local)
            extract(path, args.destination, args.subsets)
