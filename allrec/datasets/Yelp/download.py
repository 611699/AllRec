"""Yelp 官方开放数据集下载。"""

from __future__ import annotations

import os
import zipfile
from typing import Callable

import requests


YELP_JSON_URL = (
    "https://business.yelp.com/external-assets/files/Yelp-JSON.zip"
)
YELP_TAR_MEMBER = "Yelp JSON/yelp_dataset.tar"


def _has_expected_member(path: str) -> bool:
    """只检查 ZIP 目录和目标成员，避免每次启动都重读 4GB 数据。"""
    try:
        with zipfile.ZipFile(path) as archive:
            return YELP_TAR_MEMBER in archive.namelist()
    except (OSError, zipfile.BadZipFile):
        return False


def download_yelp_json(directory: str, log: Callable[..., object]) -> str:
    """将 Yelp 官方 JSON 包可续传地下载到 ``directory``。"""
    os.makedirs(directory, exist_ok=True)
    destination = os.path.join(directory, "Yelp-JSON.zip")
    if _has_expected_member(destination):
        return destination

    partial_path = f"{destination}.part"
    errors = []

    for attempt in range(1, 4):
        downloaded = (
            os.path.getsize(partial_path)
            if os.path.isfile(partial_path)
            else 0
        )
        headers = {
            "User-Agent": "AllRec-Yelp/1.0",
        }
        if downloaded > 0:
            headers["Range"] = f"bytes={downloaded}-"

        log(
            f"[Yelp] Downloading official JSON archive "
            f"(attempt {attempt}/3, resume_from={downloaded}): "
            f"{YELP_JSON_URL}"
        )
        try:
            with requests.get(
                YELP_JSON_URL,
                headers=headers,
                stream=True,
                timeout=(30, 300),
            ) as response:
                response.raise_for_status()
                resumed = downloaded > 0 and response.status_code == 206
                mode = "ab" if resumed else "wb"
                with open(partial_path, mode) as output:
                    for chunk in response.iter_content(1024 * 1024):
                        if chunk:
                            output.write(chunk)

            if not _has_expected_member(partial_path):
                raise RuntimeError(
                    "downloaded file is not a complete Yelp JSON archive"
                )
            os.replace(partial_path, destination)
            return destination
        except Exception as error:
            errors.append(
                f"attempt {attempt}/3: {type(error).__name__}: {error}"
            )
            log(
                f"[Yelp] Download failed; the partial file is retained for "
                f"the next resume attempt. Error: {error}",
                level="warning",
            )

    raise RuntimeError(
        "Failed to download the Yelp official JSON archive. "
        + " | ".join(errors)
    )


__all__ = ["YELP_TAR_MEMBER", "download_yelp_json"]
