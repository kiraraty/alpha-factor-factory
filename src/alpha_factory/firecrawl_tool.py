from __future__ import annotations

import json
import os
import ssl
from dataclasses import dataclass
from typing import Any
from urllib.error import HTTPError
from urllib.error import URLError
from urllib.request import ProxyHandler
from urllib.request import HTTPSHandler
from urllib.request import Request
from urllib.request import build_opener


_DEFAULT_FIRECRAWL_BASE_URL = "https://api.firecrawl.dev/v2"
_DEFAULT_USER_AGENT = "ai-factor-factory/1.0"
_DEFAULT_PROXY_URL = "http://127.0.0.1:7897"


@dataclass(slots=True)
class FirecrawlScrapeResult:
    url: str
    success: bool
    raw: dict[str, Any]

    @property
    def html(self) -> str:
        data = self.raw.get("data") if isinstance(self.raw, dict) else {}
        if isinstance(data, dict):
            value = data.get("html") or data.get("rawHtml")
            return str(value or "")
        return ""

    @property
    def markdown(self) -> str:
        data = self.raw.get("data") if isinstance(self.raw, dict) else {}
        if isinstance(data, dict):
            value = data.get("markdown")
            return str(value or "")
        return ""

    @property
    def text(self) -> str:
        html = self.html.strip()
        if html:
            return html
        return self.markdown.strip()


def _resolve_api_key(api_key: str | None = None) -> str | None:
    if api_key:
        return api_key.strip()
    for key in ("FIRECRAWL_API_KEY", "FIRECRAWL_KEY", "FIRECRAWL_TOKEN", "AI_FACTOR_FACTORY_FIRECRAWL_API_KEY"):
        value = os.environ.get(key)
        if value:
            return value.strip()
    return None


def _resolve_base_url(base_url: str | None = None) -> str:
    value = (base_url or os.environ.get("FIRECRAWL_BASE_URL") or _DEFAULT_FIRECRAWL_BASE_URL).strip()
    return value.rstrip("/")


def _resolve_proxy_url(proxy_url: str | None = None) -> str | None:
    if proxy_url:
        return proxy_url.strip()
    for key in ("AI_FACTOR_FACTORY_PROXY", "HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "https_proxy", "http_proxy", "all_proxy"):
        value = os.environ.get(key)
        if value:
            return value.strip()
    return _DEFAULT_PROXY_URL


def _request_opener(proxy_url: str | None = None):
    resolved_proxy = _resolve_proxy_url(proxy_url)
    if not resolved_proxy:
        return None
    context = ssl._create_unverified_context()
    return build_opener(
        ProxyHandler({"http": resolved_proxy, "https": resolved_proxy}),
        HTTPSHandler(context=context),
    )


def scrape_url(
    url: str,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    proxy_url: str | None = None,
    timeout_sec: float = 60.0,
    formats: list[str] | None = None,
    only_main_content: bool = False,
    wait_for_ms: int = 0,
    skip_tls_verification: bool = True,
    store_in_cache: bool = False,
    user_agent: str = _DEFAULT_USER_AGENT,
) -> FirecrawlScrapeResult:
    key = _resolve_api_key(api_key)
    if not key:
        raise RuntimeError("未配置 FIRECRAWL_API_KEY")

    payload: dict[str, Any] = {
        "url": url,
        "formats": formats or ["html"],
        "onlyMainContent": bool(only_main_content),
        "waitFor": int(wait_for_ms),
        "skipTlsVerification": bool(skip_tls_verification),
        "proxy": "auto",
        "storeInCache": bool(store_in_cache),
        "headers": {"User-Agent": user_agent},
        "timeout": max(1000, min(int(timeout_sec * 1000), 300000)),
    }
    request = Request(
        f"{_resolve_base_url(base_url)}/scrape",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "User-Agent": user_agent,
        },
        method="POST",
    )

    opener = _request_opener(proxy_url)
    try:
        if opener is not None:
            with opener.open(request, timeout=timeout_sec) as response:
                raw = json.loads(response.read().decode("utf-8", errors="replace"))
        else:
            from urllib.request import urlopen

            with urlopen(request, timeout=timeout_sec) as response:  # nosec - controlled API request
                raw = json.loads(response.read().decode("utf-8", errors="replace"))
    except HTTPError as exc:
        raise RuntimeError(f"Firecrawl 抓取失败: {url} ({exc})") from exc
    except URLError as exc:
        raise RuntimeError(f"Firecrawl 抓取失败: {url}") from exc

    success = bool(raw.get("success")) if isinstance(raw, dict) else False
    return FirecrawlScrapeResult(url=url, success=success, raw=raw if isinstance(raw, dict) else {"raw": raw})


def scrape_text(
    url: str,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    proxy_url: str | None = None,
    timeout_sec: float = 60.0,
    formats: list[str] | None = None,
    only_main_content: bool = False,
    wait_for_ms: int = 0,
    skip_tls_verification: bool = True,
    store_in_cache: bool = False,
    user_agent: str = _DEFAULT_USER_AGENT,
) -> str:
    result = scrape_url(
        url,
        api_key=api_key,
        base_url=base_url,
        proxy_url=proxy_url,
        timeout_sec=timeout_sec,
        formats=formats or ["html", "markdown"],
        only_main_content=only_main_content,
        wait_for_ms=wait_for_ms,
        skip_tls_verification=skip_tls_verification,
        store_in_cache=store_in_cache,
        user_agent=user_agent,
    )
    if not result.success:
        raise RuntimeError(f"Firecrawl 返回异常: {url}")
    return result.text
