"""Download and verify the Criteo Attribution Modeling dataset."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

DATASET_URL = (
    "https://huggingface.co/datasets/criteo/criteo-attribution-dataset/"
    "resolve/main/criteo_attribution_dataset.tsv.gz"
)
EXPECTED_SHA256 = "94ac7a465564349bc7ba008602211d5990a3c53cc133abc0aadef61ea2391a98"
EXPECTED_BYTES = 653_015_824


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def ensure_dataset(
    dest_path: Path = Path("data/raw/criteo_attribution_dataset.tsv.gz"),
    verify_checksum: bool = True,
) -> Path:
    """Download criteo_attribution_dataset.tsv.gz if missing and verify checksum."""
    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    if dest_path.exists():
        actual_bytes = dest_path.stat().st_size
        if actual_bytes == EXPECTED_BYTES:
            if not verify_checksum:
                return dest_path
            digest = sha256_file(dest_path)
            if digest == EXPECTED_SHA256:
                print(f"Verified existing dataset at {dest_path} (SHA-256 ok).")
                return dest_path
            print(
                f"Checksum mismatch at {dest_path} ({digest}); re-downloading..."
            )
        else:
            print(
                f"Size mismatch at {dest_path} ({actual_bytes} != {EXPECTED_BYTES}); "
                "re-downloading..."
            )

    tmp_path = dest_path.with_suffix(".tsv.gz.part")
    print(f"Downloading {DATASET_URL} -> {dest_path} ...")
    urllib.request.urlretrieve(DATASET_URL, tmp_path)
    tmp_path.replace(dest_path)

    if dest_path.stat().st_size != EXPECTED_BYTES:
        raise RuntimeError(
            f"Downloaded size {dest_path.stat().st_size} != expected {EXPECTED_BYTES}"
        )
    if verify_checksum:
        digest = sha256_file(dest_path)
        if digest != EXPECTED_SHA256:
            raise RuntimeError(
                f"SHA-256 mismatch: got {digest}, expected {EXPECTED_SHA256}"
            )
    print(f"Download complete and verified: {dest_path}")
    return dest_path


if __name__ == "__main__":
    ensure_dataset()
