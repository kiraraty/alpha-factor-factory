from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build daily report for ReAct autopilot outputs.")
    parser.add_argument("--outputs-dir", type=str, default="outputs")
    parser.add_argument("--date", type=str, default="", help="Date in YYYYMMDD. Default is today (local).")
    parser.add_argument("--top-n", type=int, default=12)
    return parser.parse_args()


def _parse_run_stamp(name: str) -> tuple[str, str] | None:
    # react_autopilot_YYYYMMDD_HHMMSS
    prefix = "react_autopilot_"
    if not name.startswith(prefix):
        return None
    payload = name[len(prefix) :]
    parts = payload.split("_")
    if len(parts) != 2:
        return None
    d, t = parts
    if len(d) != 8 or len(t) != 6 or not d.isdigit() or not t.isdigit():
        return None
    return d, t


def _fmt(v) -> str:
    if pd.isna(v):
        return "-"
    if isinstance(v, float):
        return f"{v:.6f}"
    return str(v)


def main() -> None:
    args = parse_args()
    outputs_dir = Path(args.outputs_dir)
    if not outputs_dir.is_absolute():
        outputs_dir = (ROOT / outputs_dir).resolve()
    outputs_dir.mkdir(parents=True, exist_ok=True)

    target_date = args.date.strip() or datetime.now().strftime("%Y%m%d")
    run_dirs = []
    for p in outputs_dir.iterdir():
        if not p.is_dir():
            continue
        stamp = _parse_run_stamp(p.name)
        if stamp is None:
            continue
        d, t = stamp
        if d != target_date:
            continue
        run_dirs.append((p, t))
    run_dirs.sort(key=lambda x: x[1])

    report_dir = outputs_dir / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    md_path = report_dir / f"react_daily_{target_date}.md"
    json_path = report_dir / f"react_daily_{target_date}.json"

    if not run_dirs:
        text = f"# ReAct Daily Report {target_date}\n\n当天没有找到 react_autopilot 运行目录。\n"
        md_path.write_text(text, encoding="utf-8")
        json_path.write_text(
            json.dumps({"date": target_date, "runs": 0, "message": "no_run_found"}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"report={md_path}")
        return

    run_rows: list[dict] = []
    all_frames: list[pd.DataFrame] = []

    for run_dir, t in run_dirs:
        manifest_path = run_dir / "manifest.json"
        bt_path = run_dir / "react_all_rounds_backtest.csv"
        if not bt_path.exists():
            continue
        try:
            bt = pd.read_csv(bt_path)
        except Exception:
            continue
        if bt.empty:
            continue
        bt["run_dir"] = str(run_dir)
        bt["run_time"] = t
        all_frames.append(bt)

        manifest = {}
        if manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception:
                manifest = {}

        tested = int(len(bt))
        passed = int((bt["pass_gate"] == True).sum())  # noqa: E712
        run_rows.append(
            {
                "run_dir": str(run_dir),
                "run_time": t,
                "timeframe": manifest.get("timeframe_minutes"),
                "symbols": ",".join(manifest.get("symbols", [])) if isinstance(manifest.get("symbols"), list) else "",
                "tested": tested,
                "passed": passed,
                "pass_rate": float(passed / max(tested, 1)),
            }
        )

    if not all_frames:
        text = f"# ReAct Daily Report {target_date}\n\n当天目录存在，但没有可用回测结果。\n"
        md_path.write_text(text, encoding="utf-8")
        json_path.write_text(
            json.dumps({"date": target_date, "runs": 0, "message": "no_backtest_rows"}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"report={md_path}")
        return

    all_df = pd.concat(all_frames, ignore_index=True)
    pass_df = all_df[all_df["pass_gate"] == True].copy()  # noqa: E712
    fail_df = all_df[all_df["pass_gate"] != True].copy()  # noqa: E712
    fail_reason = fail_df["reason"].value_counts().to_dict() if len(fail_df) else {}

    tested_total = int(len(all_df))
    passed_total = int(len(pass_df))
    pass_rate = float(passed_total / max(tested_total, 1))

    top_cols = [
        "run_time",
        "run_dir",
        "name",
        "proposal_name",
        "symbol",
        "style",
        "total_return",
        "sharpe",
        "max_drawdown",
        "turnover",
        "trades",
        "reason",
    ]
    for c in top_cols:
        if c not in all_df.columns:
            all_df[c] = pd.NA
            if c in pass_df.columns:
                continue
    top_pass = (
        pass_df.sort_values(["sharpe", "total_return"], ascending=[False, False]).head(args.top_n).copy()
        if len(pass_df)
        else pd.DataFrame(columns=top_cols)
    )

    lines: list[str] = []
    lines.append(f"# ReAct Daily Report {target_date}")
    lines.append("")
    lines.append(f"- 运行轮次数: {len(run_rows)}")
    lines.append(f"- 总测试策略数: {tested_total}")
    lines.append(f"- 总通过策略数: {passed_total}")
    lines.append(f"- 通过率: {pass_rate:.2%}")
    lines.append("")
    lines.append("## 每轮摘要")
    lines.append("")
    lines.append("| 时间 | 周期 | 币种 | tested | passed | pass_rate | 目录 |")
    lines.append("|---|---:|---|---:|---:|---:|---|")
    for r in sorted(run_rows, key=lambda x: x["run_time"]):
        lines.append(
            f"| {r['run_time']} | {r.get('timeframe', '-')} | {r.get('symbols', '-')} | {r['tested']} | {r['passed']} | {r['pass_rate']:.2%} | {r['run_dir']} |"
        )
    lines.append("")
    lines.append("## 失败原因分布")
    lines.append("")
    if fail_reason:
        lines.append("| reason | count |")
        lines.append("|---|---:|")
        for k, v in fail_reason.items():
            lines.append(f"| {k} | {v} |")
    else:
        lines.append("无失败样本。")
    lines.append("")
    lines.append(f"## Top {args.top_n} 通过策略")
    lines.append("")
    if len(top_pass):
        lines.append("| run_time | symbol | style | name | return | sharpe | max_drawdown | turnover | trades |")
        lines.append("|---|---|---|---|---:|---:|---:|---:|---:|")
        for _, r in top_pass.iterrows():
            lines.append(
                f"| {r.get('run_time','-')} | {r.get('symbol','-')} | {r.get('style','-')} | {r.get('name','-')} | "
                f"{_fmt(r.get('total_return'))} | {_fmt(r.get('sharpe'))} | {_fmt(r.get('max_drawdown'))} | "
                f"{_fmt(r.get('turnover'))} | {_fmt(r.get('trades'))} |"
            )
    else:
        lines.append("当天无通过策略。")
    lines.append("")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    json_payload = {
        "date": target_date,
        "runs": len(run_rows),
        "tested_total": tested_total,
        "passed_total": passed_total,
        "pass_rate": pass_rate,
        "failure_reason_counts": fail_reason,
        "top_pass": top_pass[top_cols].to_dict(orient="records") if len(top_pass) else [],
        "run_summary": run_rows,
        "report_markdown": str(md_path),
    }
    json_path.write_text(json.dumps(json_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"report={md_path}")


if __name__ == "__main__":
    main()
