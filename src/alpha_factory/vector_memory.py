from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from pathlib import Path

import numpy as np


def _scope_key(symbols: list[str], timeframe_minutes: int, horizon_bars: int) -> str:
    symbols_key = ",".join(sorted([str(x).upper() for x in symbols if str(x).strip()]))
    return f"{symbols_key}|tf={int(timeframe_minutes)}|h={int(horizon_bars)}"


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[A-Za-z0-9_.:+-]+", text.lower())
    return [t for t in tokens if t]


def _hash_embedding(text: str, dim: int) -> np.ndarray:
    d = max(int(dim), 16)
    vec = np.zeros(d, dtype=np.float32)
    tokens = _tokenize(text)
    if not tokens:
        return vec
    for tok in tokens:
        h = hashlib.blake2b(tok.encode("utf-8"), digest_size=16).digest()
        i1 = int.from_bytes(h[0:4], byteorder="little", signed=False) % d
        i2 = int.from_bytes(h[4:8], byteorder="little", signed=False) % d
        s1 = 1.0 if (h[8] & 1) == 0 else -1.0
        s2 = 1.0 if (h[9] & 1) == 0 else -1.0
        vec[i1] += s1
        vec[i2] += 0.5 * s2
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec


def _record_text(record: dict) -> str:
    symbols = ",".join(sorted([str(x).upper() for x in record.get("symbols", [])]))
    timeframe = record.get("timeframe_minutes")
    horizon = record.get("horizon_bars")
    tested = record.get("tested")
    passed = record.get("passed")
    pass_rate = record.get("pass_rate")
    reason_counts = record.get("reason_counts") or {}
    style_counts = record.get("style_counts") or {}
    top_pass = record.get("top_pass") or []

    reason_txt = ",".join([f"{k}:{int(v)}" for k, v in sorted(reason_counts.items(), key=lambda x: x[1], reverse=True)])
    style_txt = ",".join([f"{k}:{int(v)}" for k, v in sorted(style_counts.items(), key=lambda x: x[1], reverse=True)])
    top_txt_rows: list[str] = []
    for x in top_pass[:8]:
        top_txt_rows.append(
            f"{x.get('proposal_name') or x.get('name') or ''}:{x.get('style') or ''}:{x.get('symbol') or ''}:"
            f"ret={float(x.get('total_return', 0.0)):.4f}:sh={float(x.get('sharpe', 0.0)):.4f}"
        )
    top_txt = "|".join(top_txt_rows)
    return (
        f"scope symbols={symbols} timeframe={timeframe} horizon={horizon} "
        f"tested={tested} passed={passed} pass_rate={pass_rate} "
        f"reasons={reason_txt} styles={style_txt} top={top_txt}"
    )


def init_vector_memory_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        cur = conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL;")
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS vector_memory (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at_utc TEXT NOT NULL,
                scope_key TEXT NOT NULL,
                symbols_key TEXT NOT NULL,
                timeframe_minutes INTEGER NOT NULL,
                horizon_bars INTEGER NOT NULL,
                output_dir TEXT NOT NULL,
                tested INTEGER NOT NULL,
                passed INTEGER NOT NULL,
                pass_rate REAL NOT NULL,
                summary_text TEXT NOT NULL,
                embedding BLOB NOT NULL,
                embedding_dim INTEGER NOT NULL,
                payload_json TEXT NOT NULL
            );
            """
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_vector_memory_scope ON vector_memory(scope_key, id DESC);")
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_vector_memory_tf_h ON vector_memory(timeframe_minutes, horizon_bars, id DESC);"
        )
        conn.commit()
    finally:
        conn.close()


def append_vector_memory_record(
    db_path: Path,
    record: dict,
    output_dir: Path,
    embedding_dim: int = 384,
) -> None:
    init_vector_memory_db(db_path)
    symbols = [str(x).upper() for x in record.get("symbols", []) if str(x).strip()]
    timeframe = int(record.get("timeframe_minutes", 0))
    horizon = int(record.get("horizon_bars", 0))
    text = _record_text(record)
    emb = _hash_embedding(text, embedding_dim)
    scope = _scope_key(symbols, timeframe, horizon)
    symbols_key = ",".join(sorted(symbols))

    conn = sqlite3.connect(str(db_path))
    try:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO vector_memory (
                created_at_utc,
                scope_key,
                symbols_key,
                timeframe_minutes,
                horizon_bars,
                output_dir,
                tested,
                passed,
                pass_rate,
                summary_text,
                embedding,
                embedding_dim,
                payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(record.get("created_at_utc", "")),
                scope,
                symbols_key,
                timeframe,
                horizon,
                str(output_dir),
                int(record.get("tested", 0)),
                int(record.get("passed", 0)),
                float(record.get("pass_rate", 0.0)),
                text,
                emb.astype(np.float32).tobytes(),
                int(embedding_dim),
                json.dumps(record, ensure_ascii=False),
            ),
        )
        conn.commit()
    finally:
        conn.close()


def _decode_embedding(blob: bytes, dim: int) -> np.ndarray:
    if not blob:
        return np.zeros(max(dim, 16), dtype=np.float32)
    arr = np.frombuffer(blob, dtype=np.float32)
    if dim > 0 and len(arr) != dim:
        return np.zeros(max(dim, 16), dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0:
        arr = arr / norm
    return arr.astype(np.float32, copy=False)


def build_vector_memory_note(
    db_path: Path,
    symbols: list[str],
    timeframe_minutes: int,
    horizon_bars: int,
    query_text: str,
    top_k: int = 6,
    lookback_rows: int = 500,
    min_similarity: float = 0.05,
    embedding_dim: int = 384,
) -> str | None:
    if not db_path.exists():
        return None
    init_vector_memory_db(db_path)
    scope = _scope_key(symbols, timeframe_minutes, horizon_bars)
    query_vec = _hash_embedding(query_text, embedding_dim)
    if float(np.linalg.norm(query_vec)) <= 0:
        return None

    conn = sqlite3.connect(str(db_path))
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT created_at_utc, output_dir, tested, passed, pass_rate, summary_text, embedding, embedding_dim, payload_json
            FROM vector_memory
            WHERE scope_key = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (scope, int(max(lookback_rows, 1))),
        )
        rows = cur.fetchall()
    finally:
        conn.close()

    if not rows:
        return None

    hits: list[dict] = []
    for created_at_utc, output_dir, tested, passed, pass_rate, summary_text, emb_blob, emb_dim, payload_json in rows:
        vec = _decode_embedding(emb_blob, int(emb_dim))
        if len(vec) != len(query_vec):
            continue
        sim = float(np.dot(query_vec, vec))
        if sim < min_similarity:
            continue
        payload = {}
        try:
            payload = json.loads(payload_json)
        except Exception:
            payload = {}
        hits.append(
            {
                "sim": sim,
                "created_at_utc": str(created_at_utc),
                "output_dir": str(output_dir),
                "tested": int(tested),
                "passed": int(passed),
                "pass_rate": float(pass_rate),
                "summary_text": str(summary_text),
                "payload": payload,
            }
        )
    if not hits:
        return None

    hits = sorted(hits, key=lambda x: x["sim"], reverse=True)[: max(top_k, 1)]
    reason_scores: dict[str, float] = {}
    style_scores: dict[str, float] = {}
    top_names: dict[str, float] = {}
    for h in hits:
        w = max(0.0, float(h["sim"]))
        reason_counts = (h["payload"].get("reason_counts") or {}) if isinstance(h["payload"], dict) else {}
        style_counts = (h["payload"].get("style_counts") or {}) if isinstance(h["payload"], dict) else {}
        for k, v in reason_counts.items():
            reason_scores[str(k)] = reason_scores.get(str(k), 0.0) + w * float(v)
        for k, v in style_counts.items():
            style_scores[str(k)] = style_scores.get(str(k), 0.0) + w * float(v)
        for x in (h["payload"].get("top_pass") or [])[:5]:
            name = str(x.get("proposal_name") or x.get("name") or "").strip()
            if name:
                top_names[name] = top_names.get(name, 0.0) + w

    payload = {
        "hits": len(hits),
        "top_k": [
            {
                "sim": round(float(h["sim"]), 6),
                "created_at_utc": h["created_at_utc"],
                "pass_rate": round(float(h["pass_rate"]), 6),
                "tested": int(h["tested"]),
                "passed": int(h["passed"]),
                "output_dir": h["output_dir"],
            }
            for h in hits
        ],
        "reason_bias_top": sorted([(k, round(v, 4)) for k, v in reason_scores.items()], key=lambda x: x[1], reverse=True)[:6],
        "style_bias_top": sorted([(k, round(v, 4)) for k, v in style_scores.items()], key=lambda x: x[1], reverse=True)[:4],
        "similar_top_strategy_names": sorted([(k, round(v, 4)) for k, v in top_names.items()], key=lambda x: x[1], reverse=True)[:6],
    }
    return "向量记忆检索（同市场/同周期）: " + json.dumps(payload, ensure_ascii=False)
