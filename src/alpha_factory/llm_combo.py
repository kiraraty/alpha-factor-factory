from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass

import pandas as pd


@dataclass
class ComboLeg:
    name: str
    weight: float


@dataclass
class ComboProposal:
    name: str
    legs: list[ComboLeg]
    style: str
    entry_z: float
    exit_z: float
    hold_bars: int
    allow_short: bool


@dataclass
class LLMComboConfig:
    enabled: bool
    base_url: str
    model: str
    fallback_models: list[str]
    api_key_env: str
    fallback_base_url: str | None
    fallback_model: str | None
    fallback_api_key_env: str | None
    max_combos: int
    top_factor_pool: int
    temperature: float
    timeout_sec: float
    max_retries: int
    combo_zscore_window: int
    disable_env_proxy: bool = False


def _strip_json_fence(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        lines = t.splitlines()
        if len(lines) >= 3 and lines[0].startswith("```") and lines[-1].startswith("```"):
            return "\n".join(lines[1:-1]).strip()
    return t


def _normalize_style(style: str) -> str:
    return style if style in {"trend_follow", "mean_revert"} else "mean_revert"


def _parse_proposals(raw_text: str, allowed_factors: set[str], max_combos: int) -> list[ComboProposal]:
    text = _strip_json_fence(raw_text)
    payload = json.loads(text)
    combos = payload.get("combos", [])
    if not isinstance(combos, list):
        return []

    proposals: list[ComboProposal] = []
    for item in combos:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name", "")).strip()
        legs_raw = item.get("factors", [])
        if not name or not isinstance(legs_raw, list) or len(legs_raw) < 2:
            continue

        legs: list[ComboLeg] = []
        for leg in legs_raw:
            if not isinstance(leg, dict):
                continue
            factor_name = str(leg.get("name", "")).strip()
            if factor_name not in allowed_factors:
                continue
            try:
                weight = float(leg.get("weight", 0.0))
            except (TypeError, ValueError):
                continue
            if weight == 0.0:
                continue
            legs.append(ComboLeg(name=factor_name, weight=weight))

        # 最少2个可用腿，最多3个腿，避免过度复杂。
        if len(legs) < 2:
            continue
        legs = legs[:3]

        try:
            entry_z = float(item.get("entry_z", 1.2))
            exit_z = float(item.get("exit_z", 0.4))
            hold_bars = int(item.get("hold_bars", 12))
            allow_short = bool(item.get("allow_short", True))
        except (TypeError, ValueError):
            continue

        if entry_z <= 0 or exit_z < 0 or exit_z >= entry_z or hold_bars <= 0:
            continue

        proposals.append(
            ComboProposal(
                name=name,
                legs=legs,
                style=_normalize_style(str(item.get("style", "mean_revert"))),
                entry_z=entry_z,
                exit_z=exit_z,
                hold_bars=hold_bars,
                allow_short=allow_short,
            )
        )
        if len(proposals) >= max_combos:
            break

    return proposals


def _build_prompt(
    allowed_factors: list[str],
    candidate_factors: list[str],
    max_combos: int,
    context_note: str | None = None,
) -> str:
    base = (
        "你是量化研究员。请基于给定候选因子，设计少量可交易的因子组合策略提案。"
        "必须只使用给定因子名，不允许新增因子。\n"
        "输出严格 JSON，不要解释：\n"
        "{\n"
        '  "combos": [\n'
        "    {\n"
        '      "name": "string",\n'
        '      "factors": [{"name":"factor_name","weight":0.7},{"name":"factor_name","weight":-0.5}],\n'
        '      "style": "trend_follow or mean_revert",\n'
        '      "entry_z": 1.2,\n'
        '      "exit_z": 0.4,\n'
        '      "hold_bars": 12,\n'
        '      "allow_short": true\n'
        "    }\n"
        "  ]\n"
        "}\n"
        f"要求：最多 {max_combos} 个组合；每个组合2-3个因子；不要重复高度相似组合；"
        "entry_z>exit_z>=0，hold_bars>0。\n"
        f"优先候选因子: {candidate_factors}\n"
        f"可用因子全集: {allowed_factors}\n"
    )
    if context_note:
        base += f"上一轮反馈（用于改进）: {context_note}\n"
    return base


def generate_llm_combo_proposals(
    leaderboard: pd.DataFrame,
    candidates: pd.DataFrame,
    cfg: LLMComboConfig,
    context_note: str | None = None,
) -> tuple[list[ComboProposal], str | None]:
    if not cfg.enabled:
        return [], None

    api_key = os.getenv(cfg.api_key_env, "").strip()
    if not api_key:
        return [], f"missing_api_key_env:{cfg.api_key_env}"

    try:
        from openai import OpenAI
    except ModuleNotFoundError:
        return [], "openai_sdk_not_installed"

    allowed_factors = (
        leaderboard["factor"].dropna().astype(str).drop_duplicates().head(cfg.top_factor_pool).tolist()
    )
    if not allowed_factors:
        return [], "no_factors_available"

    candidate_factors = candidates["factor"].dropna().astype(str).drop_duplicates().head(12).tolist()
    if not candidate_factors:
        candidate_factors = allowed_factors[:8]

    prompt = _build_prompt(
        allowed_factors=allowed_factors,
        candidate_factors=candidate_factors,
        max_combos=cfg.max_combos,
        context_note=context_note,
    )

    def dedupe_models(models: list[str]) -> list[str]:
        seen: set[str] = set()
        return [m for m in models if m and not (m in seen or seen.add(m))]

    def _openai_client(base_url: str, endpoint_api_key: str):
        kwargs = {
            "base_url": base_url,
            "api_key": endpoint_api_key,
            "timeout": cfg.timeout_sec,
            "max_retries": cfg.max_retries,
        }
        if cfg.disable_env_proxy:
            try:
                import httpx

                kwargs["http_client"] = httpx.Client(trust_env=False, timeout=cfg.timeout_sec)
            except Exception:
                pass
        return OpenAI(**kwargs)

    def try_endpoint(base_url: str, endpoint_api_key: str, model_chain: list[str], tag: str) -> tuple[list[ComboProposal], list[str]]:
        client = _openai_client(base_url=base_url, endpoint_api_key=endpoint_api_key)
        errors: list[str] = []
        chain = dedupe_models(model_chain)
        for i, model_name in enumerate(chain):
            try:
                resp = client.chat.completions.create(
                    model=model_name,
                    temperature=cfg.temperature,
                    max_tokens=1600,
                    messages=[
                        {
                            "role": "system",
                            "content": "你是谨慎的量化研究助手。只输出合法 JSON。",
                        },
                        {
                            "role": "user",
                            "content": prompt,
                        },
                    ],
                )
                content = (resp.choices[0].message.content or "").strip()
                proposals = _parse_proposals(
                    raw_text=content,
                    allowed_factors=set(allowed_factors),
                    max_combos=cfg.max_combos,
                )
                if proposals:
                    return proposals, errors
                errors.append(f"{tag}:{model_name}:empty_or_invalid_json")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{tag}:{model_name}:{type(exc).__name__}:{exc}")
                if i < len(chain) - 1:
                    time.sleep(1.2)
        return [], errors

    all_errors: list[str] = []

    # 主端点：同端点多模型回退
    primary_models = [cfg.model, *cfg.fallback_models]
    primary_props, primary_errors = try_endpoint(
        base_url=cfg.base_url,
        endpoint_api_key=api_key,
        model_chain=primary_models,
        tag="primary",
    )
    all_errors.extend(primary_errors)
    if primary_props:
        return primary_props, None

    # 次端点兜底：例如备用 OpenAI-compatible endpoint
    if cfg.fallback_base_url and cfg.fallback_model and cfg.fallback_api_key_env:
        fallback_key = os.getenv(cfg.fallback_api_key_env, "").strip()
        if fallback_key:
            secondary_props, secondary_errors = try_endpoint(
                base_url=cfg.fallback_base_url,
                endpoint_api_key=fallback_key,
                model_chain=[cfg.fallback_model],
                tag="secondary",
            )
            all_errors.extend(secondary_errors)
            if secondary_props:
                return secondary_props, None
        else:
            all_errors.append(f"secondary:missing_api_key_env:{cfg.fallback_api_key_env}")

    return [], "llm_request_failed_all_models:" + " | ".join(all_errors)
