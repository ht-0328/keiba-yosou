"""買う時刻に見えているオッズから、9券種の組ごとの「確定オッズの見込み」と「当たったときの払戻の見込み」を出す。ほかの担当が読み込む部品。

    import pool_payout
    table = pool_payout.expected_payout(live_horses, live_frames, frames, target="南関東", minutes=14, date="2025-08-01", live_quinella=None, sold=(...))
    # → ticket・a・b・c・odds_hat（確定オッズの見込み）・payout_hat（当たったときの払戻の見込み。100 円あたりの倍率）

- live_horses … odds.live の馬の表の1レース分（horse_no・win・place_low・place_high）。live_frames … 枠連の表の1レース分（a・b・odds。発売が無ければ空）。
- frames … 走る馬の 馬番 → 枠番。live_quinella … 馬連（a・b・odds。無ければ None）。
- 期待値は 当たる確率 × payout_hat。odds_hat を使うと、当たる組ほど最後に売れる分だけ高く見積もる。
- 係数は四半期ごとに、その四半期より前のレースだけで学んだもの（c02_payout_fit.py）。date から選ぶ。最後の評価の期間は、2026-03-31 までで学んだものを使い続ける。
- 学びの形: 確定オッズの割合を、レースの中の softmax（材料の足し算）で当てる → 払戻率を掛けてオッズにする → 実際に当たった組の払戻に合うように、log の足し算で直す。
"""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping
from functools import lru_cache

import numpy as np
import pandas as pd

import pool_paths
import base
import pool_features as features
import pool_order

EMPTY = pd.DataFrame({"a": [], "b": [], "odds": []})
LOWEST = 1.0


def model_path(target: str, minutes: int):
    return pool_paths.MODELS / f"payout-{target}-K{minutes}.json"


@lru_cache(maxsize=None)
def models(target: str, minutes: int) -> dict:
    return json.loads(model_path(target, minutes).read_text(encoding="utf-8"))


def quarter(date: str) -> str:
    """その日に使う係数の名前（四半期の初日）。最後の評価の期間は、いちばん新しい係数で止める。"""
    first = f"{date[:4]}-{(int(date[5:7]) - 1) // 3 * 3 + 1:02d}-01"
    return min(first, base.FINAL_FROM)


def model_for(target: str, minutes: int, date: str) -> dict:
    """その日より前だけで学んだ係数。学ぶレースがまだ無い日（発走前のオッズの最初の四半期）はエラーにする。"""
    saved = models(target, minutes)
    name = quarter(date)
    if name not in saved:
        raise KeyError(f"{target} の {date} に使える係数がありません（あるのは {min(saved)} から）")
    return saved[name]


def score(x: np.ndarray, weights: np.ndarray, race: np.ndarray, count: int) -> np.ndarray:
    """材料の足し算を、レースの中で合計 1 の割合にする。"""
    value = x @ weights
    top = np.full(count, -np.inf)
    np.maximum.at(top, race, value)
    share = np.exp(value - top[race])
    return share / np.bincount(race, weights=share, minlength=count)[race]


def hit_columns(log_odds: np.ndarray, x: np.ndarray) -> np.ndarray:
    """払戻の直しの材料: 定数・log(確定オッズの見込み)・その2乗・券種の間の差。"""
    return np.column_stack([np.ones(len(x)), log_odds - 3.0, (log_odds - 3.0) ** 2 / 10.0, np.clip(x[:, 1:4], -1.5, 1.5)])


def estimate(ticket: str, x: np.ndarray, paid: np.ndarray, known: np.ndarray, fitted: Mapping, race: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """材料 → 確定オッズの見込みと払戻の見込み。``paid``（複勝の対象の着順）と ``known``（馬連があるか）はレースごと。

    係数は、馬連が無いレース用と、馬連があるレース用（``馬連あり``。学べるだけのレースがあるときだけ）の2組。
    """
    hat, payout = _estimate(features.without_quinella(ticket, x), paid, fitted, race)
    if "馬連あり" in fitted and known[race].any():
        rows = np.flatnonzero(known[race])
        hat[rows], payout[rows] = _estimate(x[rows], paid, fitted["馬連あり"], race[rows])
    return hat, payout


def _estimate(x: np.ndarray, paid: np.ndarray, fitted: Mapping, race: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    share = score(x, np.array(fitted["weights"]), race, len(paid))
    hat = np.maximum(np.array(fitted["rate"])[paid[race] - 2] / np.clip(share, 1e-12, None), LOWEST)
    fixed = hat * np.exp(np.clip(hit_columns(np.log(hat), x) @ np.array(fitted["hit"]), -2.0, 1.0))
    return hat, np.maximum(fixed, LOWEST)


def apply(ticket: str, use: features.Board, power: Mapping[str, float], fitted: Mapping, race: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """1つの券種の組（レースの全部の組を渡す）の、確定オッズの見込みと払戻の見込み。"""
    return estimate(ticket, features.rows(ticket, use, power, race, a, b, c), use.paid, use.has_quinella(), fitted, race)


def combinations(ticket: str, numbers: np.ndarray, frames: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """1レースの、その券種の全部の組（a・b・c）。"""
    if ticket in ("単勝", "複勝"):
        zero = np.zeros(len(numbers), dtype=int)
        return numbers, zero, zero
    if ticket in base.FRAME_TICKETS:
        size = np.bincount(frames, minlength=9)[1:]
        live = (size[:, None] > 0) & (size[None, :] > 0) & (~np.eye(8, dtype=bool) | (size >= 2)[:, None])
        first, second = np.nonzero(np.triu(live) if ticket == "枠連" else live)
        return first + 1, second + 1, np.zeros(len(first), dtype=int)
    grids = np.meshgrid(*[numbers] * base.SIZE[ticket], indexing="ij")
    flat = [grid.ravel() for grid in grids]
    if ticket in base.UNORDERED:
        keep = np.all([flat[at] < flat[at + 1] for at in range(len(flat) - 1)], axis=0)
    else:
        keep = np.all([flat[i] != flat[j] for i in range(len(flat)) for j in range(i)], axis=0)
    flat = [one[keep] for one in flat]
    return flat[0], flat[1], flat[2] if len(flat) == 3 else np.zeros(len(flat[0]), dtype=int)


def board_of_race(live_horses: pd.DataFrame, live_frames: pd.DataFrame | None, frames: Mapping[int, int], live_quinella: pd.DataFrame | None) -> tuple[features.Board, np.ndarray]:
    """1レースの、券種ごとの強さと、走る馬の馬番（小さい順）。単勝オッズの無い馬は除く。"""
    horses = live_horses[np.isfinite(live_horses["win"]) & live_horses["horse_no"].isin(list(frames))].sort_values("horse_no")
    numbers = horses["horse_no"].to_numpy(int)
    at = numbers - 1
    grids = {name: np.full((1, features.HORSES), np.nan) for name in ("win", "place_low", "place_high")}
    for name, grid in grids.items():
        grid[0, at] = horses[name].to_numpy(float)
    frame_of = np.zeros((1, features.HORSES), dtype=int)
    frame_of[0, at] = [frames[int(number)] for number in numbers]
    bracket = _pairs(live_frames if live_frames is not None else EMPTY, features.FRAMES)
    quinella = _pairs(live_quinella, features.HORSES) if live_quinella is not None and len(live_quinella) else None
    return features.board(grids["win"], grids["place_low"], grids["place_high"], bracket, quinella, frame_of), numbers


def expected_payout(live_horses: pd.DataFrame, live_frames: pd.DataFrame | None, frames: Mapping[int, int], target: str, minutes: int, date: str,
                    live_quinella: pd.DataFrame | None = None, sold: Collection[str] = base.TICKETS) -> pd.DataFrame:
    """1レースの、売られている券種の全部の組の見込み。単勝オッズの無い馬（取消など）は組に入れない。"""
    use, numbers = board_of_race(live_horses, live_frames, frames, live_quinella)
    frame_of = use.frames
    fitted, power = model_for(target, minutes, date), pool_order.powers()[target]
    parts = []
    for ticket in base.TICKETS:
        if ticket not in sold or ticket not in fitted:
            continue
        a, b, c = combinations(ticket, numbers, frame_of[0, numbers - 1])
        hat, payout = apply(ticket, use, power, fitted[ticket], np.zeros(len(a), dtype=int), a, b, c)
        parts.append(pd.DataFrame({"ticket": ticket, "a": a, "b": b, "c": c, "odds_hat": hat, "payout_hat": payout}))
    return pd.concat(parts, ignore_index=True)


def _pairs(table: pd.DataFrame, size: int) -> np.ndarray:
    out = np.full((1, size, size), np.nan)
    if len(table):
        a, b = table["a"].to_numpy(int), table["b"].to_numpy(int)
        out[0, np.minimum(a, b) - 1, np.maximum(a, b) - 1] = table["odds"].to_numpy(float)
    return out
