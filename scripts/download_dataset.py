#!/usr/bin/env python3
"""Download official TACO COCO annotations and their original images."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import get_logger, load_config, project_path  # noqa: E402

ANNOTATIONS_URL = "https://raw.githubusercontent.com/pedropro/TACO/master/data/annotations.json"
LOGGER = get_logger("taco_download")
CURL_EXECUTABLE = shutil.which("curl.exe") or shutil.which("curl")


def _safe_file_path(root: Path, file_name: str) -> Path:
    normalized = file_name.replace("\\", "/")
    relative = PurePosixPath(normalized)
    if relative.is_absolute() or ".." in relative.parts or (relative.parts and ":" in relative.parts[0]):
        raise ValueError(f"Unsafe TACO image path: {file_name!r}")
    return root.joinpath(*relative.parts)


def _download(
    url: str,
    destination: Path,
    retries: int = 3,
    fallback_urls: tuple[str, ...] = (),
) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    error: Exception | None = None
    candidates = tuple(dict.fromkeys(candidate for candidate in (url, *fallback_urls) if candidate))
    for candidate_index, candidate in enumerate(candidates):
        for attempt in range(retries):
            try:
                temporary = destination.with_suffix(destination.suffix + ".part")
                if CURL_EXECUTABLE:
                    result = subprocess.run(
                        [
                            CURL_EXECUTABLE,
                            "--fail",
                            "--location",
                            "--silent",
                            "--show-error",
                            "--max-time",
                            "35",
                            "--output",
                            str(temporary),
                            candidate,
                        ],
                        capture_output=True,
                        text=True,
                        timeout=45,
                        check=False,
                    )
                    if result.returncode != 0:
                        detail = result.stderr.strip() or f"curl exited with status {result.returncode}"
                        if temporary.exists():
                            temporary.unlink()
                        permanent = re.search(r"error:\s*(400|403|404|410|451)\b", detail, re.IGNORECASE)
                        if permanent:
                            raise HTTPError(
                                candidate,
                                int(permanent.group(1)),
                                detail,
                                hdrs=None,
                                fp=None,
                            )
                        raise OSError(detail)
                    if not temporary.is_file() or temporary.stat().st_size == 0:
                        raise OSError(f"Empty response from {candidate}")
                else:
                    request = Request(candidate, headers={"User-Agent": "StreetLitterAI/1.0 educational dataset downloader"})
                    with urlopen(request, timeout=35) as response:
                        status = getattr(response, "status", 200)
                        if status != 200:
                            raise OSError(f"HTTP {status} for {candidate}")
                        payload = response.read()
                    if not payload:
                        raise OSError(f"Empty response from {candidate}")
                    temporary.write_bytes(payload)
                temporary.replace(destination)
                return candidate
            except (HTTPError, URLError, TimeoutError, OSError, subprocess.TimeoutExpired) as exc:
                error = exc
                if temporary.exists():
                    temporary.unlink()
                if isinstance(exc, HTTPError) and exc.code in (400, 403, 404, 410, 451):
                    break
                if attempt + 1 < retries:
                    time.sleep(1.5 * (attempt + 1))
        if candidate_index + 1 < len(candidates):
            LOGGER.warning("Original TACO image URL failed; trying the VGA image URL for %s", destination.name)
    raise OSError(f"Could not download {url}: {error}")


def download_taco(
    raw_root: Path | None = None,
    annotations_only: bool = False,
    limit: int | None = None,
    workers: int = 4,
) -> dict[str, int]:
    config = load_config()
    raw_root = raw_root or project_path(config["paths"]["raw_dataset"])
    annotations_path = raw_root / "annotations.json"
    raw_root.mkdir(parents=True, exist_ok=True)
    if not annotations_path.exists():
        LOGGER.info("Downloading official TACO annotation file from %s", ANNOTATIONS_URL)
        _download(ANNOTATIONS_URL, annotations_path)
    try:
        coco = json.loads(annotations_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read TACO annotations at {annotations_path}: {exc}") from exc
    images = coco.get("images", [])
    if not isinstance(images, list):
        raise ValueError("TACO COCO JSON does not contain a valid images array.")
    if annotations_only:
        return {
            "images_total": len(images),
            "downloaded": 0,
            "already_present": 0,
            "resized_fallbacks": 0,
            "failed": 0,
        }
    selected = images[:limit] if limit is not None else images
    todo: list[tuple[dict, Path, str, tuple[str, ...]]] = []
    present = 0
    source_manifest_path = raw_root / "download_sources.json"
    if source_manifest_path.is_file():
        try:
            source_records = json.loads(source_manifest_path.read_text(encoding="utf-8"))
            if not isinstance(source_records, dict):
                source_records = {}
        except (OSError, json.JSONDecodeError):
            LOGGER.warning("Could not read prior download source manifest; it will be rebuilt.")
            source_records = {}
    else:
        source_records = {}
    for image in selected:
        file_name = str(image.get("file_name", ""))
        url = str(image.get("flickr_url", "")).strip()
        resized_url = str(image.get("flickr_640_url", "")).strip()
        if not file_name or not (url or resized_url):
            LOGGER.warning("Skipping image record with missing file_name or flickr_url: %s", image.get("id"))
            continue
        destination = _safe_file_path(raw_root, file_name)
        if destination.is_file() and destination.stat().st_size > 0:
            present += 1
            source_records.setdefault(file_name, url or resized_url)
            continue
        primary_url = url or resized_url
        fallback_urls = (resized_url,) if url and resized_url and resized_url != url else ()
        todo.append((image, destination, primary_url, fallback_urls))

    failures: list[tuple[str, str]] = []
    completed = 0
    resized_fallbacks = 0
    updated_records: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {
            pool.submit(_download, url, destination, 3, fallback_urls): (
                str(image["file_name"]),
                url,
            )
            for image, destination, url, fallback_urls in todo
        }
        for future in as_completed(futures):
            name, original_url = futures[future]
            try:
                used_url = future.result()
                completed += 1
                updated_records[name] = used_url
                if used_url != original_url:
                    resized_fallbacks += 1
            except Exception as exc:
                failures.append((name, str(exc)))
            processed = completed + len(failures)
            if processed % 50 == 0 or processed == len(todo):
                LOGGER.info("Image downloads: %d/%d finished; %d failed", processed, len(todo), len(failures))
    for name, error in failures[:20]:
        LOGGER.warning("Image unavailable: %s: %s", name, error)
        source_records.pop(name, None)
    source_records.update(updated_records)
    manifest_temp = source_manifest_path.with_suffix(".json.part")
    manifest_temp.write_text(
        json.dumps(source_records, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    manifest_temp.replace(source_manifest_path)
    failure_path = raw_root / "download_failures.txt"
    if failures:
        failure_path.write_text(
            "\n".join(f"{name}\t{error}" for name, error in failures) + "\n",
            encoding="utf-8",
        )
    elif failure_path.exists():
        failure_path.unlink()
    summary = {
        "images_total": len(images),
        "downloaded": completed,
        "already_present": present,
        "resized_fallbacks": resized_fallbacks,
        "failed": len(failures),
    }
    report_path = raw_root / "download_report.json"
    report_path.write_text(
        json.dumps(
            {
                **summary,
                "failures": [{"file_name": name, "error": error} for name, error in failures],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations-only", action="store_true", help="Download annotations without image files.")
    parser.add_argument("--limit", type=int, help="Download only the first N images for a small smoke run.")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent downloads (default: 4).")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be a positive integer.")
    result = download_taco(annotations_only=args.annotations_only, limit=args.limit, workers=args.workers)
    for key, value in result.items():
        print(f"{key}: {value}")
    if result["failed"]:
        print("Some images could not be fetched. Rerun this command to retry; successful files are kept.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()

