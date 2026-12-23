"""Anonymous access to the public ``usgs-nims-images`` S3 bucket."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterator

from ..config import S3_BASE
from .http import Http

_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


def list_keys(http: Http, prefix: str, start_after: str | None = None,
              max_keys: int = 1000) -> Iterator[str]:
    """Yield object keys under a prefix (ListObjectsV2, paginated). Fallback to NIMS listFiles."""
    token = None
    while True:
        params = {"list-type": "2", "prefix": prefix, "max-keys": str(max_keys)}
        if token:
            params["continuation-token"] = token
        elif start_after:
            params["start-after"] = start_after
        root = ET.fromstring(http.get(S3_BASE, params=params).content)
        for c in root.findall("s3:Contents", _NS):
            yield c.findtext("s3:Key", namespaces=_NS)
        if root.findtext("s3:IsTruncated", namespaces=_NS) != "true":
            return
        token = root.findtext("s3:NextContinuationToken", namespaces=_NS)


def download(http: Http, url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = http.get(url, timeout=120)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(r.content)
    tmp.replace(dest)
    return dest


def download_many(http: Http, items: list[tuple[str, Path]], workers: int = 8,
                  progress: bool = True) -> dict[str, Exception]:
    """Download (url, dest) pairs concurrently; returns {url: error} for failures."""
    errors: dict[str, Exception] = {}
    todo = [(u, d) for u, d in items if not (d.exists() and d.stat().st_size > 0)]
    if not todo:
        return errors
    bar = None
    if progress:
        from tqdm import tqdm
        bar = tqdm(total=len(todo), desc="download", unit="img")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(download, http, u, d): u for u, d in todo}
        for f in as_completed(futs):
            try:
                f.result()
            except Exception as e:  # noqa: BLE001 - report and continue
                errors[futs[f]] = e
            if bar:
                bar.update(1)
    if bar:
        bar.close()
    return errors
