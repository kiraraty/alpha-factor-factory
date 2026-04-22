from __future__ import annotations

import hashlib
import html as html_lib
import os
import json
import math
import re
import ssl
import zipfile
from dataclasses import dataclass, field
from io import BytesIO
from io import StringIO
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.error import HTTPError
from urllib.parse import urlparse
from urllib.request import ProxyHandler
from urllib.request import HTTPSHandler
from urllib.request import Request
from urllib.request import build_opener
from urllib.request import urlopen
from urllib.parse import urljoin
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd
import yaml


_DEFAULT_USER_AGENT = "ai-factor-factory/1.0"
_DEFAULT_PROXY_URL = "http://127.0.0.1:7897"
_DEFAULT_FIRECRAWL_BASE_URL = "https://api.firecrawl.dev/v2"

GDELT_EVENT_COLUMNS = [
    "GlobalEventID",
    "Day",
    "MonthYear",
    "Year",
    "FractionDate",
    "Actor1Code",
    "Actor1Name",
    "Actor1CountryCode",
    "Actor1KnownGroupCode",
    "Actor1EthnicCode",
    "Actor1Religion1Code",
    "Actor1Religion2Code",
    "Actor1Type1Code",
    "Actor1Type2Code",
    "Actor1Type3Code",
    "Actor2Code",
    "Actor2Name",
    "Actor2CountryCode",
    "Actor2KnownGroupCode",
    "Actor2EthnicCode",
    "Actor2Religion1Code",
    "Actor2Religion2Code",
    "Actor2Type1Code",
    "Actor2Type2Code",
    "Actor2Type3Code",
    "IsRootEvent",
    "EventCode",
    "EventBaseCode",
    "EventRootCode",
    "QuadClass",
    "GoldsteinScale",
    "NumMentions",
    "NumSources",
    "NumArticles",
    "AvgTone",
    "Actor1Geo_Type",
    "Actor1Geo_FullName",
    "Actor1Geo_CountryCode",
    "Actor1Geo_ADM1Code",
    "Actor1Geo_Lat",
    "Actor1Geo_Long",
    "Actor1Geo_FeatureID",
    "Actor2Geo_Type",
    "Actor2Geo_FullName",
    "Actor2Geo_CountryCode",
    "Actor2Geo_ADM1Code",
    "Actor2Geo_Lat",
    "Actor2Geo_Long",
    "Actor2Geo_FeatureID",
    "ActionGeo_Type",
    "ActionGeo_FullName",
    "ActionGeo_CountryCode",
    "ActionGeo_ADM1Code",
    "ActionGeo_Lat",
    "ActionGeo_Long",
    "ActionGeo_FeatureID",
    "DATEADDED",
    "SOURCEURL",
]


def _is_http_location(location: str) -> bool:
    scheme = urlparse(location).scheme.lower()
    return scheme in {"http", "https"}


def _resolve_proxy_url(proxy_url: str | None = None) -> str | None:
    if proxy_url:
        return proxy_url.strip()
    for key in ("AI_FACTOR_FACTORY_PROXY", "HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "https_proxy", "http_proxy", "all_proxy"):
        value = os.environ.get(key)
        if value:
            return value.strip()
    return _DEFAULT_PROXY_URL


def _open_url(request: Request, timeout_sec: float, proxy_url: str | None = None):
    resolved_proxy = _resolve_proxy_url(proxy_url)
    if resolved_proxy:
        context = ssl._create_unverified_context()
        opener = build_opener(
            ProxyHandler({"http": resolved_proxy, "https": resolved_proxy}),
            HTTPSHandler(context=context),
        )
        return opener.open(request, timeout=timeout_sec)
    return urlopen(request, timeout=timeout_sec)  # nosec - controlled user input


def _resolve_firecrawl_api_key() -> str | None:
    for key in ("FIRECRAWL_API_KEY", "FIRECRAWL_KEY", "FIRECRAWL_TOKEN", "AI_FACTOR_FACTORY_FIRECRAWL_API_KEY"):
        value = os.environ.get(key)
        if value:
            return value.strip()
    return None


def _resolve_firecrawl_base_url() -> str:
    base_url = os.environ.get("FIRECRAWL_BASE_URL", _DEFAULT_FIRECRAWL_BASE_URL).strip()
    return base_url.rstrip("/")


def _firecrawl_scrape_text(location: str, timeout_sec: float, user_agent: str = _DEFAULT_USER_AGENT) -> str:
    from alpha_factory.firecrawl_tool import scrape_text

    return scrape_text(
        location,
        timeout_sec=timeout_sec,
        user_agent=user_agent,
    )


def _read_text(location: str, timeout_sec: float = 30.0, user_agent: str = _DEFAULT_USER_AGENT) -> str:
    if _is_http_location(location):
        request = Request(location, headers={"User-Agent": user_agent})
        try:
            with _open_url(request, timeout_sec) as response:
                payload = response.read()
        except (HTTPError, URLError) as exc:
            api_key = _resolve_firecrawl_api_key()
            if api_key:
                try:
                    return _firecrawl_scrape_text(location, timeout_sec, user_agent=user_agent)
                except Exception as firecrawl_exc:
                    raise RuntimeError(f"抓取失败: {location}; Firecrawl 兜底失败: {firecrawl_exc}") from exc
            raise RuntimeError(f"抓取失败: {location}") from exc
        return payload.decode("utf-8", errors="replace")

    path = Path(location)
    if not path.exists():
        raise FileNotFoundError(f"找不到事件源: {location}")
    return path.read_text(encoding="utf-8", errors="replace")


def _load_yaml(path: str) -> dict[str, Any]:
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"找不到配置文件: {path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError("事件配置必须是 YAML mapping")
    return raw


def _project_root_from_config(config_path: str) -> Path:
    cfg = Path(config_path).resolve()
    if cfg.parent.name.lower() in {"config", "configs"}:
        return cfg.parent.parent
    return cfg.parent


def _resolve_relative_path(config_path: str, raw_path: str | None) -> str | None:
    text = _as_str(raw_path)
    if not text:
        return None
    path = Path(text)
    if path.is_absolute():
        return str(path)
    return str((_project_root_from_config(config_path) / path).resolve())


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return float(default)
        if isinstance(value, bool):
            return float(int(value))
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _as_str(value: Any, default: str = "") -> str:
    if value is None:
        return default
    text = str(value).strip()
    return text if text else default


def _utc_string(value: Any) -> str | None:
    if value is None or value == "":
        return None
    if isinstance(value, (int, np.integer)):
        text = str(int(value))
        if len(text) == 8:
            ts = pd.to_datetime(text, format="%Y%m%d", utc=True, errors="coerce")
        elif len(text) >= 13:
            ts = pd.to_datetime(int(value), unit="ms", utc=True, errors="coerce")
        else:
            ts = pd.to_datetime(text, utc=True, errors="coerce")
    elif isinstance(value, float) and float(value).is_integer():
        return _utc_string(int(value))
    else:
        text = str(value).strip()
        url_match = re.search(
            r"(?:(?P<ymd1>\d{4})[-_/](?P<mo1>\d{2})[-_/](?P<day1>\d{2}))"
            r"|(?:(?P<mdy>\d{2})[-_/](?P<day2>\d{2})[-_/](?P<yr2>\d{4}))"
            r"|(?:(?P<mmddyyyy>\d{8}))",
            text,
        )
        if url_match:
            if url_match.group("ymd1"):
                ts = pd.to_datetime(
                    f"{url_match.group('ymd1')}-{url_match.group('mo1')}-{url_match.group('day1')}",
                    utc=True,
                    errors="coerce",
                )
            elif url_match.group("mdy"):
                ts = pd.to_datetime(
                    f"{url_match.group('yr2')}-{url_match.group('mdy')[:2]}-{url_match.group('day2')}",
                    utc=True,
                    errors="coerce",
                )
            else:
                digits = url_match.group("mmddyyyy")
                if digits and len(digits) == 8:
                    # Prefer month-day-year for legacy archive URLs like cpi_03112026.htm
                    ts = pd.to_datetime(digits, format="%m%d%Y", utc=True, errors="coerce")
                else:
                    ts = pd.NaT
            if not pd.isna(ts):
                return ts.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
        month_match = re.search(
            r"(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s+\d{4}",
            text,
            re.I,
        )
        if month_match:
            ts = pd.to_datetime(month_match.group(0), utc=True, errors="coerce")
            if not pd.isna(ts):
                return ts.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
        month_year_match = re.search(
            r"(January|February|March|April|May|June|July|August|September|October|November|December)\s+(?P<year>(19|20)\d{2})",
            text,
            re.I,
        )
        if month_year_match:
            month_text = month_year_match.group(1)
            year_text = month_year_match.group("year")
            ts = pd.to_datetime(f"{month_text} 1, {year_text}", utc=True, errors="coerce")
            if not pd.isna(ts):
                return ts.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
        month_day_match = re.search(
            r"(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}",
            text,
            re.I,
        )
        if month_day_match:
            year_match = re.search(r"(19|20)\d{2}", text)
            if year_match:
                year_text = year_match.group(0)
                month_day_text = month_day_match.group(0)
                ts = pd.to_datetime(f"{month_day_text}, {year_text}", utc=True, errors="coerce")
                if not pd.isna(ts):
                    return ts.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
        if re.fullmatch(r"\d{8}", text):
            ts = pd.to_datetime(text, format="%Y%m%d", utc=True, errors="coerce")
        elif re.fullmatch(r"\d{12,14}", text):
            fmt = "%Y%m%d%H%M%S" if len(text) >= 14 else "%Y%m%d%H%M"
            ts = pd.to_datetime(text, format=fmt, utc=True, errors="coerce")
        else:
            ts = pd.to_datetime(text, utc=True, errors="coerce")
    if pd.isna(ts):
        return None
    return ts.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def _canonical_headline(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", _as_str(text).strip().lower())
    cleaned = re.sub(r"[^\w\u4e00-\u9fff\s-]+", "", cleaned)
    return cleaned.strip()


def _hash_event_key(record: dict[str, Any]) -> str:
    payload = json.dumps(
        {
            "event_ts": record.get("event_ts", ""),
            "event_type": record.get("event_type", ""),
            "event_group": record.get("event_group", ""),
            "source": record.get("source", ""),
            "headline": _canonical_headline(record.get("headline", "")),
            "url": _as_str(record.get("url", "")),
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.blake2b(payload.encode("utf-8"), digest_size=16).hexdigest()


def _canonical_event_key(record: dict[str, Any]) -> str:
    payload = json.dumps(
        {
            "event_ts": record.get("event_ts", ""),
            "event_type": record.get("event_type", ""),
            "event_group": record.get("event_group", ""),
            "headline": _canonical_headline(record.get("headline", "")),
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.blake2b(payload.encode("utf-8"), digest_size=16).hexdigest()


def _impact_to_factor(impact_type: str) -> float:
    impact = _as_str(impact_type, "medium").lower()
    if impact in {"high", "severe", "critical"}:
        return 1.0
    if impact in {"medium", "moderate", "normal"}:
        return 0.6
    if impact in {"low", "minor"}:
        return 0.3
    return 0.5


def _extract_json_rows(payload: Any, rows_path: str | None) -> list[dict[str, Any]]:
    current = payload
    if rows_path:
        for part in rows_path.split("."):
            if current is None:
                break
            if isinstance(current, list):
                try:
                    idx = int(part)
                except ValueError as exc:
                    raise ValueError(f"JSON 路径需要整数索引: {part}") from exc
                if idx < 0 or idx >= len(current):
                    current = None
                else:
                    current = current[idx]
            elif isinstance(current, dict):
                current = current.get(part)
            else:
                current = None

    if current is None:
        return []
    if isinstance(current, list):
        return [x for x in current if isinstance(x, dict)]
    if isinstance(current, dict):
        if "items" in current and isinstance(current["items"], list):
            return [x for x in current["items"] if isinstance(x, dict)]
        return [current]
    return []


def _value_from_row(
    row: dict[str, Any],
    field_map: dict[str, str],
    key: str,
    aliases: tuple[str, ...] = (),
    default: Any = None,
) -> Any:
    candidates = [field_map.get(key)] if field_map.get(key) else []
    candidates.extend([key, *aliases])
    for candidate in candidates:
        if not candidate:
            continue
        if candidate in row and row[candidate] not in (None, ""):
            return row[candidate]
    return default


@dataclass(slots=True)
class EventSourceSpec:
    name: str
    kind: str
    location: str
    source: str
    event_group: str = "news"
    event_type: str = "event"
    impact_type: str = "medium"
    confidence: float = 0.5
    source_priority: int = 50
    rows_path: str | None = None
    table_index: int = 0
    page_template: str | None = None
    page_start: int = 1
    page_end: int = 1
    page_step: int = 1
    link_include_regex: str | None = None
    link_exclude_regex: str | None = None
    title_exclude_regex: str | None = None
    date_regex: str | None = None
    timeout_sec: float = 30.0
    user_agent: str = _DEFAULT_USER_AGENT
    field_map: dict[str, str] = field(default_factory=dict)

    @staticmethod
    def from_dict(raw: dict[str, Any]) -> "EventSourceSpec":
        location = _as_str(raw.get("location") or raw.get("url") or raw.get("path"))
        if not location:
            raise ValueError("事件源缺少 location/url/path")
        name = _as_str(raw.get("name"), location)
        kind = _as_str(raw.get("kind"), "csv").lower()
        field_map = raw.get("field_map") or raw.get("fields") or {}
        if not isinstance(field_map, dict):
            raise ValueError(f"事件源 {name} 的 field_map 必须是字典")
        return EventSourceSpec(
            name=name,
            kind=kind,
            location=location,
            source=_as_str(raw.get("source"), name),
            event_group=_as_str(raw.get("event_group"), "news"),
            event_type=_as_str(raw.get("event_type"), "event"),
            impact_type=_as_str(raw.get("impact_type"), "medium"),
            confidence=_as_float(raw.get("confidence"), 0.5),
            source_priority=int(raw.get("source_priority", 50)),
            rows_path=_as_str(raw.get("rows_path")) or None,
            table_index=int(raw.get("table_index", 0)),
            page_template=_as_str(raw.get("page_template")) or None,
            page_start=int(raw.get("page_start", 1)),
            page_end=int(raw.get("page_end", 1)),
            page_step=max(1, int(raw.get("page_step", 1))),
            link_include_regex=_as_str(raw.get("link_include_regex")) or None,
            link_exclude_regex=_as_str(raw.get("link_exclude_regex")) or None,
            title_exclude_regex=_as_str(raw.get("title_exclude_regex")) or None,
            date_regex=_as_str(raw.get("date_regex")) or None,
            timeout_sec=_as_float(raw.get("timeout_sec"), 30.0),
            user_agent=_as_str(raw.get("user_agent"), _DEFAULT_USER_AGENT),
            field_map={str(k): str(v) for k, v in field_map.items()},
        )


@dataclass(slots=True)
class EventCrawlConfig:
    sources: list[EventSourceSpec]
    output_events_path: str
    output_signals_path: str | None = None
    signal_prefix: str = "event"
    active_window_hours: float = 12.0
    long_window_hours: float = 72.0
    decay_half_life_hours: float = 6.0

    @staticmethod
    def from_yaml(path: str) -> "EventCrawlConfig":
        raw = _load_yaml(path)
        sources_raw = raw.get("sources") or []
        if not isinstance(sources_raw, list) or not sources_raw:
            raise ValueError("事件配置里必须提供非空 sources 列表")
        sources = [EventSourceSpec.from_dict(item) for item in sources_raw]
        output = raw.get("output") or {}
        signal = raw.get("signal") or {}
        return EventCrawlConfig(
            sources=sources,
            output_events_path=_resolve_relative_path(path, output.get("events_path"))
            or str((_project_root_from_config(path) / "outputs/external_events_normalized.csv").resolve()),
            output_signals_path=_resolve_relative_path(path, output.get("signals_path")),
            signal_prefix=_as_str(signal.get("prefix"), "event"),
            active_window_hours=_as_float(signal.get("active_window_hours"), 12.0),
            long_window_hours=_as_float(signal.get("long_window_hours"), 72.0),
            decay_half_life_hours=_as_float(signal.get("decay_half_life_hours"), 6.0),
        )


def load_source_records(spec: EventSourceSpec) -> list[dict[str, Any]]:
    kind = spec.kind.lower()
    if kind == "csv":
        text = _read_text(spec.location, timeout_sec=spec.timeout_sec, user_agent=spec.user_agent)
        frame = pd.read_csv(StringIO(text))
        return frame.to_dict(orient="records")
    if kind == "zip_csv":
        if _is_http_location(spec.location):
            request = Request(spec.location, headers={"User-Agent": spec.user_agent})
            try:
                with _open_url(request, spec.timeout_sec) as response:
                    payload = response.read()
            except URLError as exc:
                raise RuntimeError(f"抓取失败: {spec.location}") from exc
            raw_bytes = payload
        else:
            path = Path(spec.location)
            if not path.exists():
                raise FileNotFoundError(f"找不到事件源: {spec.location}")
            raw_bytes = path.read_bytes()
        with zipfile.ZipFile(BytesIO(raw_bytes)) as zf:
            return _load_zip_csv_records(zf)
    if kind == "gdelt_events_zip":
        raw_bytes = _read_bytes(spec.location, timeout_sec=spec.timeout_sec, user_agent=spec.user_agent)
        with zipfile.ZipFile(BytesIO(raw_bytes)) as zf:
            return _load_gdelt_zip_records(zf)
    if kind == "gdelt_events_dir":
        path = Path(spec.location)
        if not path.exists() or not path.is_dir():
            raise FileNotFoundError(f"找不到 GDELT 目录: {spec.location}")
        all_records: list[dict[str, Any]] = []
        zip_paths = sorted([p for p in path.iterdir() if p.is_file() and p.suffix.lower() == ".zip"])
        for zip_path in zip_paths:
            with zipfile.ZipFile(zip_path) as zf:
                all_records.extend(_load_gdelt_zip_records(zf))
        return all_records
    if kind == "json":
        text = _read_text(spec.location, timeout_sec=spec.timeout_sec, user_agent=spec.user_agent)
        payload = json.loads(text)
        return _extract_json_rows(payload, spec.rows_path)
    if kind in {"rss", "atom"}:
        text = _read_text(spec.location, timeout_sec=spec.timeout_sec, user_agent=spec.user_agent)
        return _load_rss_records(text)
    if kind == "html":
        text = _read_text(spec.location, timeout_sec=spec.timeout_sec, user_agent=spec.user_agent)
        tables = pd.read_html(StringIO(text))
        if not tables:
            return []
        idx = min(max(spec.table_index, 0), len(tables) - 1)
        return tables[idx].to_dict(orient="records")
    if kind == "paginated_html":
        pages: list[str] = []
        start = int(spec.page_start or 1)
        end = int(spec.page_end or start)
        step = max(int(spec.page_step or 1), 1)
        template = spec.page_template or spec.location
        if not template:
            raise ValueError("paginated_html 需要 page_template 或 location")
        for page in range(start, end + 1, step):
            url = template.format(page=page)
            try:
                html_text = _read_text(url, timeout_sec=spec.timeout_sec, user_agent=spec.user_agent)
            except Exception:
                if pages:
                    break
                raise
            pages.extend(_extract_html_article_records(html_text, spec, source_url=url))
        return pages
    raise ValueError(f"不支持的事件源 kind: {spec.kind}")


def _read_bytes(location: str, timeout_sec: float = 30.0, user_agent: str = _DEFAULT_USER_AGENT) -> bytes:
    if _is_http_location(location):
        request = Request(location, headers={"User-Agent": user_agent})
        try:
            with _open_url(request, timeout_sec) as response:
                return response.read()
        except URLError as exc:
            raise RuntimeError(f"抓取失败: {location}") from exc
    path = Path(location)
    if not path.exists():
        raise FileNotFoundError(f"找不到事件源: {location}")
    return path.read_bytes()


def _load_zip_csv_records(zf: zipfile.ZipFile) -> list[dict[str, Any]]:
    csv_members = [name for name in zf.namelist() if name.lower().endswith(".csv") or name.lower().endswith(".txt")]
    if not csv_members:
        raise ValueError("压缩包里没有 CSV/TXT")
    member = csv_members[0]
    with zf.open(member) as fp:
        frame = pd.read_csv(fp, sep=None, engine="python")
    return frame.to_dict(orient="records")


def _load_gdelt_zip_records(zf: zipfile.ZipFile) -> list[dict[str, Any]]:
    csv_members = [name for name in zf.namelist() if name.lower().endswith(".csv")]
    if not csv_members:
        raise ValueError("GDELT 压缩包里没有 CSV")
    member = csv_members[0]
    with zf.open(member) as fp:
        frame = pd.read_csv(fp, sep="\t", header=None, names=GDELT_EVENT_COLUMNS, low_memory=False)
    return frame.to_dict(orient="records")


def _load_rss_records(xml_text: str) -> list[dict[str, Any]]:
    root = ET.fromstring(xml_text)
    records: list[dict[str, Any]] = []
    for item in root.findall(".//item"):
        link = ""
        link_node = item.find("link")
        if link_node is not None and link_node.text:
            link = link_node.text.strip()
        records.append(
            {
                "title": (item.findtext("title") or "").strip(),
                "link": link,
                "pubDate": (item.findtext("pubDate") or item.findtext("published") or item.findtext("updated") or "").strip(),
                "description": (item.findtext("description") or item.findtext("summary") or "").strip(),
            }
        )
    if records:
        return records

    ns_items = root.findall(".//{http://www.w3.org/2005/Atom}entry")
    for item in ns_items:
        link = ""
        for link_node in item.findall("{http://www.w3.org/2005/Atom}link"):
            href = link_node.attrib.get("href")
            if href:
                link = href.strip()
                break
        records.append(
            {
                "title": (item.findtext("{http://www.w3.org/2005/Atom}title") or "").strip(),
                "link": link,
                "pubDate": (
                    item.findtext("{http://www.w3.org/2005/Atom}updated")
                    or item.findtext("{http://www.w3.org/2005/Atom}published")
                    or ""
                ).strip(),
                "description": (item.findtext("{http://www.w3.org/2005/Atom}summary") or "").strip(),
            }
        )
    return records


def _strip_html_tags(text: str) -> str:
    return re.sub(r"<[^>]+>", " ", text)


def _compile_optional(pattern: str | None) -> re.Pattern[str] | None:
    if not pattern:
        return None
    return re.compile(pattern, re.I | re.S)


def _extract_html_date_from_context(
    html_text: str,
    start: int,
    end: int,
    date_re: re.Pattern[str],
) -> str:
    left = max(0, start - 320)
    right = min(len(html_text), end + 520)
    context = html_text[left:right]
    anchor_start = start - left
    anchor_end = end - left

    best_match: re.Match[str] | None = None
    best_distance: int | None = None
    for match in date_re.finditer(context):
        if match.end() <= anchor_start:
            distance = anchor_start - match.end()
        elif match.start() >= anchor_end:
            distance = match.start() - anchor_end
        else:
            distance = 0

        if best_match is None or distance < (best_distance or 10**9):
            best_match = match
            best_distance = distance

    if best_match is not None:
        return best_match.group(0)
    return ""


def _extract_html_article_records(html_text: str, spec: EventSourceSpec, source_url: str) -> list[dict[str, Any]]:
    include_re = _compile_optional(spec.link_include_regex)
    exclude_re = _compile_optional(spec.link_exclude_regex)
    title_exclude_re = _compile_optional(spec.title_exclude_regex)
    date_re = re.compile(
        spec.date_regex
        or r"(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s+\d{4}|\d{4}-\d{2}-\d{2}",
        re.I,
    )

    records: list[dict[str, Any]] = []
    for match in re.finditer(r'<a\s+[^>]*href="([^"]+)"[^>]*>(.*?)</a>', html_text, flags=re.I | re.S):
        href = html_lib.unescape(match.group(1)).strip()
        title = html_lib.unescape(_strip_html_tags(match.group(2))).strip()
        if not title or len(title) < 5:
            continue
        if title_exclude_re and title_exclude_re.search(title):
            continue
        if include_re and not include_re.search(href):
            continue
        if exclude_re and exclude_re.search(href):
            continue
        if title.lower() in {"next", "previous", "read more", "view more", "home"}:
            continue

        pub_date = _extract_html_date_from_context(html_text, match.start(), match.end(), date_re)
        window = html_text[max(0, match.start() - 160) : min(len(html_text), match.end() + 480)]
        description = _strip_html_tags(window)
        description = re.sub(r"\s+", " ", html_lib.unescape(description)).strip()
        if len(description) > 300:
            description = description[:300].rstrip()

        records.append(
            {
                "title": title,
                "link": urljoin(source_url, href),
                "pubDate": pub_date,
                "description": description,
            }
        )

    return records


def normalize_source_records(spec: EventSourceSpec, records: list[dict[str, Any]]) -> pd.DataFrame:
    normalized: list[dict[str, Any]] = []
    for raw in records:
        if not isinstance(raw, dict):
            continue
        field_map = spec.field_map
        event_ts = _value_from_row(
            raw,
            field_map,
            "event_ts",
            aliases=("timestamp", "time", "date", "datetime", "published", "pubDate", "updated", "DATEADDED", "Day"),
        )
        event_ts = _utc_string(event_ts)
        if not event_ts:
            if spec.kind.lower() in {"html", "paginated_html"}:
                context_ts = _utc_string(
                    _value_from_row(raw, field_map, "pubDate", aliases=("published", "updated", "date"))
                )
                if context_ts:
                    event_ts = context_ts
        if not event_ts:
            if spec.kind.lower() in {"html", "paginated_html"}:
                fallback_text = " ".join(
                    [
                        _as_str(_value_from_row(raw, field_map, "headline", aliases=("title", "name", "headline_text", "summary")), ""),
                        _as_str(_value_from_row(raw, field_map, "notes", aliases=("description", "summary", "body", "detail", "text")), ""),
                        _as_str(_value_from_row(raw, field_map, "url", aliases=("link", "href", "source_url")), ""),
                    ]
                ).strip()
                event_ts = _utc_string(fallback_text)
        if not event_ts:
            continue

        if spec.kind.lower() == "gdelt_events_zip":
            actor1 = _as_str(raw.get("Actor1Name"), "")
            actor2 = _as_str(raw.get("Actor2Name"), "")
            event_code = _as_str(raw.get("EventCode"), "")
            event_root = _as_str(raw.get("EventRootCode"), "")
            headline = " ".join([x for x in [actor1, "->", actor2, f"({event_code or event_root})"] if x]).strip()
            notes = (
                f"Goldstein={_as_str(raw.get('GoldsteinScale'), '')}; "
                f"Tone={_as_str(raw.get('AvgTone'), '')}; "
                f"Mentions={_as_str(raw.get('NumMentions'), '')}; "
                f"QuadClass={_as_str(raw.get('QuadClass'), '')}; "
                f"URL={_as_str(raw.get('SOURCEURL'), '')}"
            )
            event_type = event_code or event_root or spec.event_type
            event_group = spec.event_group
            impact_type = spec.impact_type
            confidence = _as_float(raw.get("NumMentions"), spec.confidence)
            if confidence > 1.0:
                confidence = min(1.0, math.log1p(confidence) / 5.0)
            source = spec.source
            url = _as_str(raw.get("SOURCEURL"), "")
            event_ts = _utc_string(raw.get("DATEADDED") or raw.get("Day") or event_ts)
        else:
            headline = _as_str(
                _value_from_row(raw, field_map, "headline", aliases=("title", "name", "headline_text", "summary")),
                "",
            )
            notes = _as_str(
                _value_from_row(raw, field_map, "notes", aliases=("description", "summary", "body", "detail", "text")),
                "",
            )
            event_type = _as_str(_value_from_row(raw, field_map, "event_type"), spec.event_type)
            event_group = _as_str(_value_from_row(raw, field_map, "event_group"), spec.event_group)
            impact_type = _as_str(_value_from_row(raw, field_map, "impact_type"), spec.impact_type)
            source = _as_str(_value_from_row(raw, field_map, "source"), spec.source)
            confidence = _as_float(_value_from_row(raw, field_map, "confidence"), spec.confidence)
            url = _as_str(_value_from_row(raw, field_map, "url", aliases=("link", "href", "source_url")), "")

        payload = {
            "event_ts": event_ts,
            "event_type": event_type,
            "event_group": event_group,
            "source": source,
            "impact_type": impact_type,
            "confidence": confidence,
            "headline": headline,
            "url": url,
            "notes": notes,
            "raw_kind": spec.kind,
            "raw_location": spec.location,
            "source_priority": int(spec.source_priority),
            "raw_payload_json": json.dumps(raw, ensure_ascii=False, default=str),
        }
        payload["event_key"] = _hash_event_key(payload)
        payload["event_canonical_key"] = _canonical_event_key(payload)
        normalized.append(payload)

    if not normalized:
        return pd.DataFrame(
            columns=[
                "event_ts",
                "event_type",
                "event_group",
                "source",
                "impact_type",
                "confidence",
                "headline",
                "url",
                "notes",
                "raw_kind",
                "raw_location",
                "source_priority",
                "raw_payload_json",
                "event_key",
                "event_canonical_key",
            ]
        )

    df = pd.DataFrame(normalized)
    df["event_ts"] = pd.to_datetime(df["event_ts"], utc=True, errors="coerce")
    df = df.dropna(subset=["event_ts"])
    df["headline_key"] = df["headline"].map(_canonical_headline)
    df = df.sort_values(
        ["event_canonical_key", "source_priority", "confidence", "event_ts", "source", "headline_key"]
    ).drop_duplicates(
        subset=["event_canonical_key"], keep="last"
    )
    df = df.sort_values("event_ts").reset_index(drop=True)
    df["event_ts"] = df["event_ts"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return df.drop(columns=["headline_key"], errors="ignore")


def crawl_events(specs: list[EventSourceSpec]) -> tuple[pd.DataFrame, dict[str, Any]]:
    frames: list[pd.DataFrame] = []
    source_stats: list[dict[str, Any]] = []
    for spec in specs:
        try:
            records = load_source_records(spec)
            normalized = normalize_source_records(spec, records)
            frames.append(normalized)
            source_stats.append(
                {
                    "name": spec.name,
                    "kind": spec.kind,
                    "location": spec.location,
                    "records": len(records),
                    "events": len(normalized),
                    "error": "",
                }
            )
        except Exception as exc:
            source_stats.append(
                {
                    "name": spec.name,
                    "kind": spec.kind,
                    "location": spec.location,
                    "records": 0,
                    "events": 0,
                    "error": str(exc),
                }
            )

    if frames:
        events = pd.concat(frames, ignore_index=True)
        if "event_canonical_key" not in events.columns:
            events["event_canonical_key"] = events["headline"].map(_canonical_event_key)
        events["headline_key"] = events["headline"].map(_canonical_headline)
        events = events.sort_values(
            ["event_canonical_key", "source_priority", "confidence", "event_ts", "source", "headline_key"]
        ).drop_duplicates(
            subset=["event_canonical_key"], keep="last"
        )
        events = events.drop(columns=["headline_key"], errors="ignore").reset_index(drop=True)
    else:
        events = pd.DataFrame()

    manifest = {
        "sources": source_stats,
        "total_events": int(len(events)),
    }
    return events, manifest


def _event_timestamps_to_series(events: pd.DataFrame) -> pd.Series:
    if events.empty:
        return pd.Series(dtype="datetime64[ns]")
    ts = pd.to_datetime(events["event_ts"], utc=True, errors="coerce")
    ts = ts.dropna()
    return ts.dt.tz_convert("UTC").dt.tz_localize(None).astype("datetime64[ns]")


def build_event_signal_frame(
    events: pd.DataFrame,
    bar_timestamps: pd.Series | pd.Index | list[Any],
    signal_prefix: str = "event",
    active_window_hours: float = 12.0,
    long_window_hours: float = 72.0,
    decay_half_life_hours: float = 6.0,
) -> pd.DataFrame:
    if events is None or events.empty:
        bars = pd.to_datetime(pd.Index(bar_timestamps), utc=True, errors="coerce")
        bars = bars.dropna().drop_duplicates().sort_values()
        out = pd.DataFrame({"timestamp": bars.tz_convert("UTC").tz_localize(None)})
        feature_cols = [
            f"{signal_prefix}_last_event_gap_hours",
            f"{signal_prefix}_next_event_gap_hours",
            f"{signal_prefix}_event_active",
            f"{signal_prefix}_event_active_long",
            f"{signal_prefix}_event_decay",
            f"{signal_prefix}_event_decay_long",
            f"{signal_prefix}_event_count_24h",
            f"{signal_prefix}_event_count_72h",
            f"{signal_prefix}_event_weight_24h",
            f"{signal_prefix}_event_weight_72h",
            f"{signal_prefix}_event_shock_strength",
        ]
        for col in feature_cols:
            out[col] = 0.0
        return out

    event_times = _event_timestamps_to_series(events)
    if event_times.empty:
        return build_event_signal_frame(
            None,
            bar_timestamps,
            signal_prefix=signal_prefix,
            active_window_hours=active_window_hours,
            long_window_hours=long_window_hours,
            decay_half_life_hours=decay_half_life_hours,
        )

    bar_times = pd.to_datetime(pd.Index(bar_timestamps), utc=True, errors="coerce")
    bar_times = bar_times.dropna().drop_duplicates().sort_values()
    bar_ns = bar_times.tz_convert("UTC").tz_localize(None).astype("datetime64[ns]").view("int64")
    event_ns = event_times.view("int64")

    if "confidence" in events.columns:
        confidence = pd.to_numeric(events["confidence"], errors="coerce").fillna(0.0).clip(lower=0.0, upper=1.0)
    else:
        confidence = pd.Series(np.ones(len(events), dtype=float))
    impact_factor = events.get("impact_type", pd.Series(["medium"] * len(events))).map(_impact_to_factor)
    event_weights = (confidence * impact_factor).fillna(0.0).to_numpy(dtype=float)
    weight_prefix = np.concatenate([[0.0], np.cumsum(event_weights)])

    active_window_ns = int(float(active_window_hours) * 3600.0 * 1e9)
    long_window_ns = int(float(long_window_hours) * 3600.0 * 1e9)
    day_ns = int(24.0 * 3600.0 * 1e9)
    three_day_ns = int(72.0 * 3600.0 * 1e9)

    last_pos = np.searchsorted(event_ns, bar_ns, side="right") - 1
    next_pos = np.searchsorted(event_ns, bar_ns, side="left")
    left_24 = np.searchsorted(event_ns, bar_ns - day_ns, side="left")
    left_72 = np.searchsorted(event_ns, bar_ns - three_day_ns, side="left")
    right = np.searchsorted(event_ns, bar_ns, side="right")

    last_gap_hours = np.where(last_pos >= 0, (bar_ns - event_ns[last_pos]) / 1e9 / 3600.0, np.nan)
    next_gap_hours = np.where(next_pos < len(event_ns), (event_ns[next_pos] - bar_ns) / 1e9 / 3600.0, np.nan)
    last_weight = np.where(last_pos >= 0, event_weights[last_pos], 0.0)
    count_24h = right - left_24
    count_72h = right - left_72
    weight_24h = weight_prefix[right] - weight_prefix[left_24]
    weight_72h = weight_prefix[right] - weight_prefix[left_72]

    decay = np.where(
        np.isfinite(last_gap_hours),
        np.exp(-np.maximum(last_gap_hours, 0.0) / max(float(decay_half_life_hours), 1e-6)),
        0.0,
    )
    decay_long = np.where(
        np.isfinite(last_gap_hours),
        np.exp(-np.maximum(last_gap_hours, 0.0) / max(float(decay_half_life_hours) * 2.0, 1e-6)),
        0.0,
    )
    shock_strength = last_weight * decay
    event_active = np.where(np.isfinite(last_gap_hours), (last_gap_hours <= float(active_window_hours)).astype(int), 0)
    event_active_long = np.where(np.isfinite(last_gap_hours), (last_gap_hours <= float(long_window_hours)).astype(int), 0)

    out = pd.DataFrame(
        {
            "timestamp": bar_times.tz_convert("UTC").tz_localize(None),
            f"{signal_prefix}_last_event_gap_hours": last_gap_hours,
            f"{signal_prefix}_next_event_gap_hours": next_gap_hours,
            f"{signal_prefix}_event_active": event_active.astype(int),
            f"{signal_prefix}_event_active_long": event_active_long.astype(int),
            f"{signal_prefix}_event_decay": decay,
            f"{signal_prefix}_event_decay_long": decay_long,
            f"{signal_prefix}_event_count_24h": count_24h.astype(int),
            f"{signal_prefix}_event_count_72h": count_72h.astype(int),
            f"{signal_prefix}_event_weight_24h": weight_24h,
            f"{signal_prefix}_event_weight_72h": weight_72h,
            f"{signal_prefix}_event_shock_strength": shock_strength,
        }
    )
    return out.reset_index(drop=True)


def build_event_signal_frame_from_file(
    events_path: str,
    bar_timestamps: pd.Series | pd.Index | list[Any],
    signal_prefix: str = "event",
    active_window_hours: float = 12.0,
    long_window_hours: float = 72.0,
    decay_half_life_hours: float = 6.0,
) -> pd.DataFrame:
    events = pd.read_csv(events_path) if Path(events_path).exists() else pd.DataFrame()
    return build_event_signal_frame(
        events=events,
        bar_timestamps=bar_timestamps,
        signal_prefix=signal_prefix,
        active_window_hours=active_window_hours,
        long_window_hours=long_window_hours,
        decay_half_life_hours=decay_half_life_hours,
    )


def export_event_artifacts(
    config_path: str,
    bars_path: str | None = None,
    bars_timestamp_col: str = "timestamp",
) -> tuple[pd.DataFrame, pd.DataFrame | None, dict[str, Any]]:
    cfg = EventCrawlConfig.from_yaml(config_path)
    events, manifest = crawl_events(cfg.sources)

    events_path = Path(cfg.output_events_path)
    events_path.parent.mkdir(parents=True, exist_ok=True)
    events.to_csv(events_path, index=False)

    signals = None
    if cfg.output_signals_path:
        bar_path = None
        raw = _load_yaml(config_path)
        signal_cfg = raw.get("signal") or {}
        bars_source = _as_str(bars_path) or _as_str(signal_cfg.get("bars_path"))
        if bars_source:
            bar_path = Path(_resolve_relative_path(config_path, bars_source) or bars_source)
        if bar_path and bar_path.exists():
            bar_df = pd.read_csv(bar_path)
            bar_ts_col = _as_str(bars_timestamp_col) or _as_str(signal_cfg.get("bars_timestamp_col"), "timestamp")
            if bar_ts_col not in bar_df.columns:
                raise ValueError(f"bars_path 缺少列: {bar_ts_col}")
            signals = build_event_signal_frame(
                events=events,
                bar_timestamps=bar_df[bar_ts_col],
                signal_prefix=cfg.signal_prefix,
                active_window_hours=cfg.active_window_hours,
                long_window_hours=cfg.long_window_hours,
                decay_half_life_hours=cfg.decay_half_life_hours,
            )
            signal_path = Path(cfg.output_signals_path)
            signal_path.parent.mkdir(parents=True, exist_ok=True)
            signals.to_csv(signal_path, index=False)

    manifest_path = events_path.with_suffix(".manifest.json")
    manifest_payload = {
        "config_path": str(Path(config_path).resolve()),
        "events_path": str(events_path.resolve()),
        "signals_path": str(Path(cfg.output_signals_path).resolve()) if cfg.output_signals_path else None,
        **manifest,
    }
    manifest_path.write_text(json.dumps(manifest_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return events, signals, manifest_payload
