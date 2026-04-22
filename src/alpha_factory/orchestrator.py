from __future__ import annotations

import json
import re
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

from .backtest import BacktestConfig, ValidationConfig, backtest_many
from .combo_features import append_llm_combo_factors
from .evaluator import evaluate_all_factors
from .llm_combo import LLMComboConfig, ComboProposal, generate_llm_combo_proposals
from .lock import LockBusyError, file_lock
from .models import StrategySpec
from .pipeline import FactoryConfig, run_pipeline_with_frame
from .state_store import RunSummary, finish_run, init_db, insert_strategy_results, start_run
from .strategy_generator import StrategyGenConfig, generate_strategy_specs
from .walk_forward import WalkForwardConfig, run_walk_forward


@dataclass
class AutomationConfig:
    interval_minutes: int
    lock_path: str
    db_path: str
    run_manifest_path: str
    results_dir: str
    strategy_pool_path: str


@dataclass
class RuntimeConfig:
    config_path: str
    automation: AutomationConfig
    strategy_gen: StrategyGenConfig
    llm_combo: LLMComboConfig
    backtest: BacktestConfig
    validation: ValidationConfig
    walk_forward: WalkForwardConfig


def _now_tag() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _save_run_artifacts(
    results_dir: str,
    run_id: int,
    leaderboard: pd.DataFrame,
    candidates: pd.DataFrame,
    strategy_results: pd.DataFrame,
) -> dict:
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = _now_tag()
    lb_path = out_dir / f"run_{run_id}_{tag}_factor_leaderboard.csv"
    c_path = out_dir / f"run_{run_id}_{tag}_factor_candidates.csv"
    s_path = out_dir / f"run_{run_id}_{tag}_strategy_results.csv"

    leaderboard.to_csv(lb_path, index=False)
    candidates.to_csv(c_path, index=False)
    strategy_results.to_csv(s_path, index=False)
    return {
        "leaderboard": str(lb_path),
        "candidates": str(c_path),
        "strategy_results": str(s_path),
    }


def _update_strategy_pool(pool_path: str, run_id: int, passed: pd.DataFrame) -> int:
    if passed.empty:
        return 0
    path = Path(pool_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    work = passed.copy()
    work["run_id"] = run_id
    work["selected_at_utc"] = datetime.now(timezone.utc).isoformat()

    if path.exists():
        hist = pd.read_csv(path)
        merged = pd.concat([hist, work], ignore_index=True)
        # 用策略名 + 因子去重，保留最新记录。
        merged = merged.drop_duplicates(subset=["name", "factor"], keep="last")
    else:
        merged = work
    merged.to_csv(path, index=False)
    return int(len(work))


def _slug_name(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_]+", "_", text).strip("_").lower()
    return slug[:48] if slug else "combo"


def _combo_proposals_to_specs(proposals: list[ComboProposal], combo_cols: list[str]) -> list[StrategySpec]:
    specs: list[StrategySpec] = []
    for i, (proposal, col) in enumerate(zip(proposals, combo_cols)):
        specs.append(
            StrategySpec(
                name=f"llm_combo_{_slug_name(proposal.name)}_{i}",
                factor=col,
                style=proposal.style,
                entry_z=proposal.entry_z,
                exit_z=proposal.exit_z,
                hold_bars=proposal.hold_bars,
                allow_short=proposal.allow_short,
            )
        )
    return specs


def _merge_specs(
    primary_specs: list[StrategySpec],
    secondary_specs: list[StrategySpec],
    max_total: int,
) -> list[StrategySpec]:
    out: list[StrategySpec] = []
    seen_names: set[str] = set()
    seen_factor_sig: set[tuple[str, str, float, float, int, bool]] = set()

    for spec in [*primary_specs, *secondary_specs]:
        sig = (
            spec.factor,
            spec.style,
            float(spec.entry_z),
            float(spec.exit_z),
            int(spec.hold_bars),
            bool(spec.allow_short),
        )
        if spec.name in seen_names or sig in seen_factor_sig:
            continue
        out.append(spec)
        seen_names.add(spec.name)
        seen_factor_sig.add(sig)
        if len(out) >= max_total:
            break
    return out


def load_runtime_config(config_path: str) -> RuntimeConfig:
    config_file = Path(config_path).resolve()
    base_dir = config_file.parent
    project_root = base_dir.parent if base_dir.name.lower() in {"config", "configs"} else base_dir

    def resolve_path(raw_path: str | None) -> str | None:
        if raw_path is None:
            return None
        p = Path(raw_path)
        if p.is_absolute():
            return str(p)
        return str((project_root / p).resolve())

    with config_file.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    auto = raw.get("automation", {})
    sg = raw.get("strategy_generation", {})
    lc = raw.get("llm_combo", {})
    bt = raw.get("strategy_backtest", {})
    val = raw.get("strategy_validation", {})
    wf = raw.get("walk_forward", {})

    return RuntimeConfig(
        config_path=str(config_file),
        automation=AutomationConfig(
            interval_minutes=int(auto.get("interval_minutes", 30)),
            lock_path=str(resolve_path(str(auto.get("lock_path", "outputs/.factory.lock")))),
            db_path=str(resolve_path(str(auto.get("db_path", "outputs/factory_runs.sqlite3")))),
            run_manifest_path=str(
                resolve_path(str(auto.get("run_manifest_path", "outputs/last_run_manifest.json")))
            ),
            results_dir=str(resolve_path(str(auto.get("results_dir", "outputs/runs")))),
            strategy_pool_path=str(resolve_path(str(auto.get("strategy_pool_path", "outputs/strategy_pool.csv")))),
        ),
        strategy_gen=StrategyGenConfig(
            seed=int(sg.get("seed", 42)),
            base_factors_n=int(sg.get("base_factors_n", 10)),
            strategies_per_factor=int(sg.get("strategies_per_factor", 5)),
            max_total_strategies=int(sg.get("max_total_strategies", 200)),
            fallback_top_leaderboard=bool(sg.get("fallback_top_leaderboard", True)),
            allow_short=bool(sg.get("allow_short", True)),
            hold_bars_choices=[int(x) for x in sg.get("hold_bars_choices", [3, 6, 12])],
            entry_z_choices=[float(x) for x in sg.get("entry_z_choices", [0.8, 1.2, 1.6])],
            exit_z_choices=[float(x) for x in sg.get("exit_z_choices", [0.2, 0.4, 0.6])],
            styles=[str(x) for x in sg.get("styles", ["trend_follow", "mean_revert"])],
            llm_override_path=resolve_path(sg.get("llm_override_path")),
        ),
        llm_combo=LLMComboConfig(
            enabled=bool(lc.get("enabled", False)),
            base_url=str(lc.get("base_url", "https://api.openai.com/v1")),
            model=str(lc.get("model", "gpt-5.4")),
            fallback_models=[str(x) for x in lc.get("fallback_models", [])],
            api_key_env=str(lc.get("api_key_env", "OPENAI_API_KEY")),
            fallback_base_url=str(lc.get("fallback_base_url")) if lc.get("fallback_base_url") else None,
            fallback_model=str(lc.get("fallback_model")) if lc.get("fallback_model") else None,
            fallback_api_key_env=(
                str(lc.get("fallback_api_key_env")) if lc.get("fallback_api_key_env") else None
            ),
            max_combos=int(lc.get("max_combos", 8)),
            top_factor_pool=int(lc.get("top_factor_pool", 24)),
            temperature=float(lc.get("temperature", 0.2)),
            timeout_sec=float(lc.get("timeout_sec", 90)),
            max_retries=int(lc.get("max_retries", 1)),
            combo_zscore_window=int(lc.get("combo_zscore_window", 120)),
        ),
        backtest=BacktestConfig(
            zscore_window=int(bt.get("zscore_window", 120)),
            fee_bps=float(raw.get("cost", {}).get("fee_bps", 0.0)),
            slippage_bps=float(raw.get("cost", {}).get("slippage_bps", 0.0)),
            bars_per_year=float(raw.get("cost", {}).get("bars_per_year", 365.0)),
        ),
        validation=ValidationConfig(
            min_total_return=float(val.get("min_total_return", 0.0)),
            min_sharpe=float(val.get("min_sharpe", 0.2)),
            max_drawdown=float(val.get("max_drawdown", 0.25)),
            min_trades=int(val.get("min_trades", 10)),
            max_turnover=float(val.get("max_turnover", 1.5)),
        ),
        walk_forward=WalkForwardConfig(
            enabled=bool(wf.get("enabled", True)),
            n_splits=int(wf.get("n_splits", 3)),
            test_ratio=float(wf.get("test_ratio", 0.20)),
            min_train_bars=int(wf.get("min_train_bars", 500)),
            min_test_bars=int(wf.get("min_test_bars", 200)),
            aggregate=str(wf.get("aggregate", "strict")),
        ),
    )


def _write_manifest(path: str, payload: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def run_cycle(runtime_cfg: RuntimeConfig, trigger_type: str = "manual") -> dict:
    init_db(runtime_cfg.automation.db_path)

    with file_lock(runtime_cfg.automation.lock_path):
        run_id = start_run(runtime_cfg.automation.db_path, trigger_type=trigger_type)
        try:
            leaderboard, candidates, frame, target_col = run_pipeline_with_frame(runtime_cfg.config_path)
            llm_combo_error: str | None = None
            llm_combo_cols: list[str] = []
            llm_combo_specs: list[StrategySpec] = []

            # 可选：调用大模型生成组合因子提案，并落地为可回测的组合因子列。
            llm_proposals, llm_combo_error = generate_llm_combo_proposals(
                leaderboard=leaderboard,
                candidates=candidates,
                cfg=runtime_cfg.llm_combo,
            )
            if llm_proposals:
                frame, accepted_props, llm_combo_cols = append_llm_combo_factors(
                    df=frame,
                    proposals=llm_proposals,
                    zscore_window=runtime_cfg.llm_combo.combo_zscore_window,
                )
                llm_combo_specs = _combo_proposals_to_specs(accepted_props, llm_combo_cols)

                if llm_combo_cols:
                    combo_scores = evaluate_all_factors(
                        df=frame,
                        factor_cols=llm_combo_cols,
                        target_col=target_col,
                        rolling_ic_window=runtime_cfg.backtest.zscore_window,
                        fee_bps=runtime_cfg.backtest.fee_bps,
                        slippage_bps=runtime_cfg.backtest.slippage_bps,
                        bars_per_year=runtime_cfg.backtest.bars_per_year,
                    )
                    combo_scores["source"] = "llm_combo"
                    leaderboard = pd.concat([leaderboard, combo_scores], ignore_index=True)

                    combo_candidates = combo_scores.sort_values("total_score", ascending=False).head(
                        runtime_cfg.llm_combo.max_combos
                    )
                    candidates = (
                        pd.concat([candidates, combo_candidates], ignore_index=True)
                        .drop_duplicates(subset=["factor"], keep="first")
                        .reset_index(drop=True)
                    )

            # --- Walk-Forward 或单次回测 ---
            wf_cfg = runtime_cfg.walk_forward
            factory_cfg = FactoryConfig.from_yaml(runtime_cfg.config_path)

            if wf_cfg.enabled:
                # Walk-forward 模式：在 train 上发现因子，在 test 上验证策略
                wf_results, wf_candidates, split_details = run_walk_forward(
                    df=frame,
                    factory_cfg=factory_cfg,
                    wf_cfg=wf_cfg,
                    strategy_gen_cfg=runtime_cfg.strategy_gen,
                    bt_cfg=runtime_cfg.backtest,
                    val_cfg=runtime_cfg.validation,
                )
                if not wf_results.empty:
                    strategy_results = wf_results
                else:
                    # Walk-forward 无结果时回退到全量回测
                    rule_specs = generate_strategy_specs(
                        candidates=candidates,
                        leaderboard=leaderboard,
                        cfg=runtime_cfg.strategy_gen,
                    )
                    specs = _merge_specs(
                        primary_specs=llm_combo_specs,
                        secondary_specs=rule_specs,
                        max_total=runtime_cfg.strategy_gen.max_total_strategies,
                    )
                    strategy_results = backtest_many(
                        df=frame,
                        specs=specs,
                        target_col=target_col,
                        bt_cfg=runtime_cfg.backtest,
                        val_cfg=runtime_cfg.validation,
                    )
            else:
                # 原始模式：全量数据回测
                rule_specs = generate_strategy_specs(
                    candidates=candidates,
                    leaderboard=leaderboard,
                    cfg=runtime_cfg.strategy_gen,
                )
                specs = _merge_specs(
                    primary_specs=llm_combo_specs,
                    secondary_specs=rule_specs,
                    max_total=runtime_cfg.strategy_gen.max_total_strategies,
                )
                strategy_results = backtest_many(
                    df=frame,
                    specs=specs,
                    target_col=target_col,
                    bt_cfg=runtime_cfg.backtest,
                    val_cfg=runtime_cfg.validation,
                )

            insert_strategy_results(runtime_cfg.automation.db_path, run_id, strategy_results)
            passed = strategy_results[strategy_results["pass_gate"] == True].copy()  # noqa: E712
            selected_count = _update_strategy_pool(
                pool_path=runtime_cfg.automation.strategy_pool_path,
                run_id=run_id,
                passed=passed,
            )
            artifacts = _save_run_artifacts(
                results_dir=runtime_cfg.automation.results_dir,
                run_id=run_id,
                leaderboard=leaderboard,
                candidates=candidates,
                strategy_results=strategy_results,
            )

            summary = RunSummary(
                run_id=run_id,
                status="success",
                factors_total=int(len(leaderboard)),
                factor_candidates=int(len(candidates)),
                strategies_total=int(len(strategy_results)),
                strategies_passed=int(selected_count),
            )
            finish_run(runtime_cfg.automation.db_path, summary)

            payload = {
                "run_id": run_id,
                "status": "success",
                "trigger_type": trigger_type,
                "factors_total": int(len(leaderboard)),
                "factor_candidates": int(len(candidates)),
                "strategies_total": int(len(strategy_results)),
                "strategies_passed": int(selected_count),
                "walk_forward_enabled": wf_cfg.enabled,
                "walk_forward_splits": wf_cfg.n_splits if wf_cfg.enabled else 0,
                "llm_combo_enabled": bool(runtime_cfg.llm_combo.enabled),
                "llm_combo_generated": int(len(llm_proposals) if "llm_proposals" in locals() else 0),
                "llm_combo_accepted": int(len(llm_combo_cols)),
                "llm_combo_error": llm_combo_error,
                "artifacts": artifacts,
            }
            _write_manifest(runtime_cfg.automation.run_manifest_path, payload)
            return payload
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            finish_run(
                runtime_cfg.automation.db_path,
                RunSummary(
                    run_id=run_id,
                    status="failed",
                    factors_total=0,
                    factor_candidates=0,
                    strategies_total=0,
                    strategies_passed=0,
                    error=err,
                ),
            )
            payload = {
                "run_id": run_id,
                "status": "failed",
                "trigger_type": trigger_type,
                "error": err,
                "traceback": traceback.format_exc(),
            }
            _write_manifest(runtime_cfg.automation.run_manifest_path, payload)
            raise


def safe_run_cycle(runtime_cfg: RuntimeConfig, trigger_type: str = "manual") -> dict:
    try:
        return run_cycle(runtime_cfg=runtime_cfg, trigger_type=trigger_type)
    except LockBusyError:
        payload = {
            "status": "skipped",
            "reason": "lock_busy",
            "trigger_type": trigger_type,
        }
        _write_manifest(runtime_cfg.automation.run_manifest_path, payload)
        return payload
