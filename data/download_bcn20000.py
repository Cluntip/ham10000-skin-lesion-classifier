"""Fetch the frozen BCN20000 evaluation cohort from the public ISIC Archive."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import csv
from io import BytesIO
import json
from pathlib import Path
import re
from time import sleep
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import urlopen

from PIL import Image

from src.config import resolve_path


def _get(url: str) -> bytes:
    for attempt in range(3):
        try:
            with urlopen(url, timeout=30) as response:
                return response.read()
        except HTTPError as error:
            if error.code not in {408, 429, 500, 502, 503, 504} or attempt == 2:
                raise
        except OSError:
            if attempt == 2:
                raise
        sleep(2 ** attempt)
    raise AssertionError("The download retry loop should return or raise.")


def download_image(row: dict[str, str], destination: Path) -> None:
    """Download one original image and confirm its identity against the cohort."""
    image_id = row["image_id"]
    if re.fullmatch(r"ISIC_\d{7}", image_id) is None:
        raise ValueError(f"Invalid ISIC identifier: {image_id!r}")
    path = destination / f"{image_id}.jpg"
    if path.is_file():
        return

    info = json.loads(_get(f"https://api.isic-archive.com/api/v2/images/{image_id}/"))
    if (
        info["isic_id"] != image_id
        or info["metadata"]["clinical"]["lesion_id"] != row["lesion_id"]
        or info["copyright_license"] != "CC-BY-NC"
        or not info["public"]
    ):
        raise ValueError(f"The public ISIC record differs from the cohort for {image_id}.")
    original = info["files"]["full"]
    parsed = urlsplit(original["url"])
    if parsed.scheme != "https" or parsed.hostname != "isic-archive.s3.us-east-1.amazonaws.com":
        raise ValueError(f"Unexpected original image source for {image_id}.")
    image = _get(original["url"])
    # The archive can attach metadata to the served file after recording its size.
    with Image.open(BytesIO(image)) as decoded:
        acquisition = info["metadata"]["acquisition"]
        if decoded.format != "JPEG" or decoded.size != (acquisition["pixels_x"], acquisition["pixels_y"]):
            raise ValueError(f"Unexpected image format or dimensions for {image_id}.")
        decoded.load()

    partial = path.with_suffix(".part")
    partial.write_bytes(image)
    partial.replace(path)


def main() -> None:
    """Download the cohort into a local, untracked directory."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="docs/results/bcn20000_external_cohort.csv")
    parser.add_argument("--output", default="data/raw/bcn20000_external")
    args = parser.parse_args()
    destination = resolve_path(args.output)
    with resolve_path(args.manifest).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    destination.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as executor:
        for count, _ in enumerate(executor.map(lambda row: download_image(row, destination), rows), 1):
            if count % 30 == 0:
                print(f"{count}/{len(rows)} images ready", flush=True)


if __name__ == "__main__":
    main()
