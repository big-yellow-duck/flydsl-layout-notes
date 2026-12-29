"""Read or recover the search archive without requiring a GPU."""

import argparse
import csv
import hashlib
import tarfile
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

RESULTS = Path(__file__).resolve().parent / "results"
ARCHIVE = RESULTS / "search.tar.xz"
INDEX = RESULTS / "archive.csv"


def unpack(destination, *, directory=None):
    """Copy only verified regular files, without overwriting edited experiments."""
    index = INDEX if directory is None else directory / INDEX.name
    archive_path = ARCHIVE if directory is None else directory / ARCHIVE.name
    with index.open() as f:
        expected = {r["path"]: r for r in csv.DictReader(f)}
    with tarfile.open(archive_path, mode="r|xz") as archive:
        for entry in archive:
            meta = expected.pop(entry.name)
            name = Path(entry.name)
            if (
                not entry.isfile()
                or name.is_absolute()
                or ".." in name.parts
                or name.parts[0] not in ("results", "prototypes", "observations")
                or entry.size != int(meta["bytes"])
            ):
                raise ValueError(f"Unexpected archive entry {entry.name}")
            data = archive.extractfile(entry).read()
            if hashlib.sha256(data).hexdigest() != meta["sha256"]:
                raise ValueError(f"Changed data for {entry.name}")
            path = destination / name
            if not path.resolve().is_relative_to(destination.resolve()):
                raise ValueError(f"Outside destination: {entry.name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists() and path.read_bytes() == data:
                continue
            with path.open("xb") as f:
                f.write(data)
    if expected:
        raise ValueError(f"Missing entries: {sorted(expected)}")


@contextmanager
def materialize(directory=None):
    root = RESULTS if directory is None else directory
    archive = ARCHIVE if directory is None else root / ARCHIVE.name
    with TemporaryDirectory() as scratch:
        temp = Path(scratch)
        paths = {p.stem: p for p in root.glob("*.json*")}
        if archive.is_file():
            unpack(temp, directory=directory)
            for p in (temp / "results").glob("*.jsonl"):
                if p.stem in paths and p.read_bytes() != paths[p.stem].read_bytes():
                    raise ValueError(f"Conflicting data for {p.name}")
                paths[p.stem] = p
        yield paths, temp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--directory",
        type=Path,
        help="Alternate results directory containing the archive and its index",
    )
    args = parser.parse_args()
    unpack(args.destination, directory=args.directory)
    print(f"Verified and unpacked the search in {args.destination}")


if __name__ == "__main__":
    main()
