from __future__ import annotations

import argparse
import csv
import os
import ssl
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler
from urllib.request import HTTPSHandler
from urllib.request import Request
from urllib.request import build_opener
from urllib.request import urlopen


DEFAULT_BASE_URL = "https://data.gdeltproject.org/events"
DEFAULT_USER_AGENT = "ai-factor-factory/1.0"
DEFAULT_PROXY_URL = "http://127.0.0.1:7897"


@dataclass(slots=True)
class DownloadResult:
    day: str
    url: str
    path: str
    status: str
    size_bytes: int
    error: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download a local mirror of GDELT daily event archives.")
    parser.add_argument("--start-date", required=True, help="Start date in YYYY-MM-DD.")
    parser.add_argument("--end-date", required=True, help="End date in YYYY-MM-DD.")
    parser.add_argument("--output-dir", default="data/gdelt_events", help="Directory to store downloaded archives.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="GDELT archive base url.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip files that already exist.")
    parser.add_argument(
        "--proxy-url",
        default=DEFAULT_PROXY_URL,
        help="Optional proxy url for archive downloads. Default points to local proxy 7897.",
    )
    return parser.parse_args()


def _date_range(start: date, end: date) -> list[date]:
    days: list[date] = []
    cur = start
    while cur <= end:
        days.append(cur)
        cur = cur + timedelta(days=1)
    return days


def _download_one(day: str, url: str, path: Path, skip_existing: bool) -> DownloadResult:
    if skip_existing and path.exists() and path.stat().st_size > 0:
        return DownloadResult(day=day, url=url, path=str(path), status="skipped", size_bytes=path.stat().st_size)

    proxy_url = os.environ.get("AI_FACTOR_FACTORY_PROXY") or os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY") or DEFAULT_PROXY_URL
    request = Request(url, headers={"User-Agent": DEFAULT_USER_AGENT})
    opener = (
        build_opener(
            ProxyHandler({"http": proxy_url, "https": proxy_url}),
            HTTPSHandler(context=ssl._create_unverified_context()),
        )
        if proxy_url
        else None
    )
    try:
        if opener is not None:
            with opener.open(request, timeout=120) as response:
                payload = response.read()
        else:
            with urlopen(request, timeout=120) as response:  # nosec - controlled archive URL
                payload = response.read()
    except HTTPError as exc:
        return DownloadResult(day=day, url=url, path=str(path), status="http_error", size_bytes=0, error=str(exc))
    except URLError as exc:
        return DownloadResult(day=day, url=url, path=str(path), status="url_error", size_bytes=0, error=str(exc))

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return DownloadResult(day=day, url=url, path=str(path), status="downloaded", size_bytes=len(payload))


def main() -> None:
    args = parse_args()
    if args.proxy_url:
        os.environ["AI_FACTOR_FACTORY_PROXY"] = args.proxy_url
    start = datetime.strptime(args.start_date, "%Y-%m-%d").date()
    end = datetime.strptime(args.end_date, "%Y-%m-%d").date()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results: list[DownloadResult] = []
    for day in _date_range(start, end):
        ymd = day.strftime("%Y%m%d")
        url = f"{args.base_url}/{ymd}.export.CSV.zip"
        path = out_dir / f"{ymd}.export.CSV.zip"
        result = _download_one(ymd, url, path, skip_existing=bool(args.skip_existing))
        results.append(result)
        print(f"[{result.status}] {day.isoformat()} {result.size_bytes} bytes {result.error}".rstrip())

    manifest_path = out_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["day", "url", "path", "status", "size_bytes", "error"])
        for row in results:
            writer.writerow([row.day, row.url, row.path, row.status, row.size_bytes, row.error])
    print(f"[done] manifest={manifest_path}")


if __name__ == "__main__":
    main()
