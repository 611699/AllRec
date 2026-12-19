"""Reliable download fallback for the Amazon Reviews 2014 raw files."""

from __future__ import annotations

import gzip
import os
from typing import Callable

import requests


LEGACY_BASE_URL = (
    "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles"
)
OFFICIAL_HTTPS_BASE_URL = (
    "https://mcauleylab.ucsd.edu/public_datasets/data/amazon/categoryFiles"
)
OFFICIAL_HTTP_BASE_URL = (
    "http://mcauleylab.ucsd.edu/public_datasets/data/amazon/categoryFiles"
)


def _validate_gzip(path: str) -> None:
    """Read through a gzip stream so truncation and CRC errors are detected."""
    with gzip.open(path, "rb") as stream:
        for _ in iter(lambda: stream.read(1024 * 1024), b""):
            pass


def _stream_download(url: str, path: str) -> None:
    """Stream one URL to disk and expose network/HTTP failures to the caller."""
    with requests.get(
        url,
        verify=False,
        stream=True,
        timeout=(30, 300),
        headers={"User-Agent": "AllRec-AmazonReviews2014/1.0"},
    ) as response:
        response.raise_for_status()
        with open(path, "wb") as output:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    output.write(chunk)


def download_category_file(
    category: str,
    data_type: str,
    directory: str,
    log: Callable[..., object],
) -> str:
    """Download from SNAP first, then fall back to the official UCSD mirror."""
    if data_type not in {"reviews", "meta"}:
        raise ValueError(
            f"AmazonReviews2014 data_type must be 'reviews' or 'meta', "
            f"got {data_type!r}."
        )

    suffix = "_5" if data_type == "reviews" else ""
    filename = f"{data_type}_{category}{suffix}.json.gz"
    destination = os.path.join(directory, filename)
    if os.path.isfile(destination) and os.path.getsize(destination) > 0:
        return destination

    os.makedirs(directory, exist_ok=True)
    temporary_path = f"{destination}.{os.getpid()}.part"
    candidates = (
        ("legacy SNAP", f"{LEGACY_BASE_URL}/{filename}", 1),
        (
            "official McAuley Lab HTTPS",
            f"{OFFICIAL_HTTPS_BASE_URL}/{filename}",
            3,
        ),
        (
            "official McAuley Lab HTTP",
            f"{OFFICIAL_HTTP_BASE_URL}/{filename}",
            3,
        ),
    )
    errors = []

    for source_name, url, max_attempts in candidates:
        for attempt in range(1, max_attempts + 1):
            if os.path.exists(temporary_path):
                os.unlink(temporary_path)
            log(
                f"[AmazonReviews2014] Downloading {filename} from "
                f"{source_name} (attempt {attempt}/{max_attempts}): {url}"
            )
            try:
                _stream_download(url, temporary_path)
                if (
                    not os.path.isfile(temporary_path)
                    or os.path.getsize(temporary_path) == 0
                ):
                    raise RuntimeError("download did not create a non-empty file")
                _validate_gzip(temporary_path)
                os.replace(temporary_path, destination)
                log(
                    f"[AmazonReviews2014] Downloaded and verified {filename} "
                    f"from {source_name}."
                )
                return destination
            except Exception as error:
                errors.append(
                    f"{source_name} attempt {attempt}/{max_attempts}: "
                    f"{type(error).__name__}: {error}"
                )
                has_more_attempts = attempt < max_attempts
                next_action = (
                    "retrying the same source"
                    if has_more_attempts
                    else "trying the next source"
                )
                log(
                    f"[AmazonReviews2014] Failed to download {filename} from "
                    f"{source_name}; {next_action}. Error: {error}",
                    level="warning",
                )
            finally:
                if os.path.exists(temporary_path):
                    os.unlink(temporary_path)

    details = " | ".join(errors)
    raise RuntimeError(
        f"Failed to download AmazonReviews2014 file {filename} from all "
        f"configured sources. {details}"
    )


__all__ = ["download_category_file"]
