"""Download the 37 standard OR-Library capacitated warehouse location files."""

from __future__ import annotations

import argparse
from pathlib import Path
from urllib.request import urlopen

from .instance import standard_instance_names

BASE_URL = "https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files"


def download_file(url: str, dest: Path, force: bool = False) -> bool:
    if dest.exists() and not force:
        return False
    with urlopen(url, timeout=30) as resp:
        content = resp.read()
    dest.write_bytes(content)
    return True


def download_all(data_dir: str | Path = "data", force: bool = False) -> None:
    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    names = standard_instance_names()
    downloaded = 0
    for name in names:
        url = f"{BASE_URL}/{name}.txt"
        dest = out_dir / f"{name}.txt"
        if download_file(url, dest, force=force):
            downloaded += 1
            print(f"Downloaded {name}.txt ({dest.stat().st_size} bytes)")
        else:
            print(f"Skipped {name}.txt (already exists)")

    capopt_dest = out_dir / "capopt.txt"
    if download_file(f"{BASE_URL}/capopt.txt", capopt_dest, force=force):
        print(f"Downloaded capopt.txt ({capopt_dest.stat().st_size} bytes)")
    else:
        print("Skipped capopt.txt (already exists)")

    print(f"Done. {len(names)} instances ready in {out_dir} ({downloaded} newly downloaded).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download OR-Library cap41-cap134 datasets.")
    parser.add_argument("--data-dir", default="data", help="Destination directory for data files.")
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    args = parser.parse_args()
    download_all(data_dir=args.data_dir, force=args.force)


if __name__ == "__main__":
    main()
