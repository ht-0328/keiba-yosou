"""枠連・枠単（馬連・馬単）の期待値: 当たる確率（予想から）× 当たったときに受け取る確定オッズの見込み。

- 見込みの式: log(確定オッズ) = c ＋ a × (−log qc) ＋ b × (−log qp) ＋ d × log(枠連から見たオッズ)。当たった組だけで学ぶ（当たる組ほど締め切りまでに売れる分を、先に引くため）。
  qc = 締め切りの見立ての単勝の市場から作った組の確率、qp = 予想の組の確率。
- 枠連は、買う時刻に見えている枠連のオッズを使う。枠単は、その枠連のオッズを qc の表裏の比で分けて使う（枠単の途中のオッズは過去に無い）。馬連・馬単は枠連を使わない。
- 係数の学び方: 「選ぶ」に使う係数は「作る」で決める。「作る」の中は、半年を入れ替えて（後半で決めて前半に当て、前半で決めて後半に当てて）数える。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import setup

SPLIT = "2025-01-01"          # 「作る」を2つに分ける日
P_FLOOR = 0.01                # 当たる確率がこれより低い組は買わない（確率の読みが荒い）
NAMES = {"枠連": ["lqc", "lqp", "ll"], "枠単": ["lqc", "lqp", "ll"], "馬連": ["lqc", "lqp"], "馬単": ["lqc", "lqp"]}


def with_terms(pairs: pd.DataFrame) -> pd.DataFrame:
    """式の材料（lqc・lqp・ll）を付ける。``pairs`` は pair_table.py の表（枠連と枠単は、同じレースの両方の組が入っていること）。"""
    out = pairs.reset_index(drop=True).copy()
    out["lqc"], out["lqp"] = -np.log(out["qc"].clip(lower=1e-9)), -np.log(out["qp"].clip(lower=1e-9))
    low, high = np.minimum(out["a"], out["b"]), np.maximum(out["a"], out["b"])
    index = pd.MultiIndex.from_arrays([out["race_id"], low, high])
    bracket = out[out["ticket"] == "枠連"].set_index(["race_id", "a", "b"])
    seen, total = np.log(bracket["live"]).reindex(index).to_numpy(), bracket["qc"].reindex(index).to_numpy(dtype=float)
    split = np.where(out["ticket"] == "枠単", np.log(np.clip(total, 1e-9, None) / out["qc"].clip(lower=1e-9)), 0.0)
    out["ll"] = np.where(out["ticket"].isin(["枠連", "枠単"]), seen + split, np.nan)
    return out


def design(rows: pd.DataFrame, kind: str) -> np.ndarray:
    return np.column_stack([np.ones(len(rows)), rows[NAMES[kind]].to_numpy(float)])


def fit(rows: pd.DataFrame, kind: str) -> tuple[np.ndarray, float]:
    """当たった組だけで決めた係数と、残りの広がりの分の足し（平均の値にするため）。"""
    won = rows[(rows["paid"] > 0) & rows["final"].notna() & np.isfinite(rows[NAMES[kind]]).all(axis=1)]
    x, y = design(won, kind), np.log(won["final"].to_numpy(float))
    weights = np.linalg.lstsq(x, y, rcond=None)[0]
    return weights, float(0.5 * (y - x @ weights).var())


def expected(rows: pd.DataFrame, kind: str, plan: tuple[np.ndarray, float]) -> np.ndarray:
    weights, extra = plan
    return rows["qp"].to_numpy(float) * np.exp(design(rows, kind) @ weights + extra)


def values(pairs: pd.DataFrame) -> pd.DataFrame:
    """作る・選ぶの全部の組に、期待値 ev を付ける。"""
    table, parts = with_terms(pairs), []
    build_end = setup.PERIODS["作る"][1]
    for kind in [name for name in NAMES if (table["ticket"] == name).any()]:
        some = table[table["ticket"] == kind].copy()
        date = some["race_date"]
        folds = [(date < SPLIT, (date >= SPLIT) & (date < build_end)), ((date >= SPLIT) & (date < build_end), date < SPLIT), (date >= build_end, date < build_end)]
        some["ev"] = np.nan
        for use, learn in folds:
            some.loc[use, "ev"] = expected(some[use], kind, fit(some[learn], kind))
        parts.append(some)
    return pd.concat(parts, ignore_index=True)
