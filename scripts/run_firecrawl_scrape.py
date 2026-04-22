from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alpha_factory.firecrawl_tool import scrape_url


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scrape a single URL with Firecrawl.")
    parser.add_argument("--url", required=True, help="Target URL to scrape.")
    parser.add_argument("--format", choices=["html", "markdown", "json"], default="html", help="Output format.")
    parser.add_argument("--output", type=str, default="", help="Optional output file path.")
    parser.add_argument("--base-url", type=str, default="", help="Firecrawl base url, default uses FIRECRAWL_BASE_URL or official endpoint.")
    parser.add_argument("--proxy-url", type=str, default="", help="Optional proxy url, default uses local proxy 7897 or env proxy.")
    parser.add_argument("--timeout-sec", type=float, default=60.0, help="Request timeout in seconds.")
    parser.add_argument("--wait-for-ms", type=int, default=0, help="Firecrawl wait time in milliseconds.")
    parser.add_argument("--main-content", action="store_true", help="Only keep main content.")
    parser.add_argument("--cache", action="store_true", help="Allow Firecrawl cache.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not os.environ.get("FIRECRAWL_API_KEY") and not os.environ.get("FIRECRAWL_KEY") and not os.environ.get("FIRECRAWL_TOKEN"):
        raise SystemExit("请先设置 FIRECRAWL_API_KEY")

    result = scrape_url(
        args.url,
        base_url=args.base_url or None,
        proxy_url=args.proxy_url or None,
        timeout_sec=args.timeout_sec,
        formats=["html", "markdown"],
        only_main_content=bool(args.main_content),
        wait_for_ms=args.wait_for_ms,
        store_in_cache=bool(args.cache),
    )

    if args.format == "json":
        payload = result.raw
        text = json.dumps(payload, ensure_ascii=False, indent=2)
    elif args.format == "markdown":
        text = result.markdown or result.text
    else:
        text = result.html or result.text

    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
