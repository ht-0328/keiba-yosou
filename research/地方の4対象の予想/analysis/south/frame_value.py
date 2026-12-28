"""枠連の候補の値付け（1レースずつ。本番・バックテスト・最後の評価で同じ関数）。

- 勝つ確率: 自分の予想 p_close に、券種の間の評価の差（単勝・複勝・枠連から読む市場 ÷ 単勝だけの市場）を足す。重み2つは四半期ごとに、それより前のレースだけで決める（``learn``）。
- 当たる確率: 券種の担当の着順の表（pool_order）で枠に足し合わせる。期待値 = 当たる確率 × 払戻の見込み（pool_payout の payout_hat）。
- 最後の評価の期間の重みは、2026-03-31 までのレースで決めたものを使い続ける。
"""

from __future__ import annotations

import sys
from collections.abc import Mapping

import numpy as np
import pandas as pd
import setup

sys.path.insert(0, str(setup.HERE.parent / "pools"))

import base  # noqa: E402
import c02_payout_fit as fit  # noqa: E402
import c07_value as value  # noqa: E402
import odds  # noqa: E402
import pool_deck  # noqa: E402
import pool_market  # noqa: E402
import pool_order  # noqa: E402
import pool_payout  # noqa: E402

TICKET, LOWEST_P, FEWEST = "枠連", 0.01, 60
START = np.array([1.0, 0.0])


def market_gap(x: np.ndarray, race: np.ndarray, count: int, minutes: int, date: str) -> np.ndarray:
    """log(単勝・複勝・枠連から読む市場 ÷ 単勝だけの市場)。``x`` は pool_market.columns の値（馬連の列は使わない）。"""
    saved = pool_market.models(setup.TARGET, minutes)[pool_payout.quarter(date)]
    whole, single = [pool_payout.score(x, np.array(saved[name]), race, count) for name in ("単勝＋複勝＋枠連", "単勝")]
    return np.log(whole) - np.log(single)


def learn(minutes: int, close: pd.DataFrame) -> dict[str, list[float]]:
    """四半期の初日 → 重み2つ。``close`` は作る＋選ぶの予想（race_id・horse_no・p_close）。レースが足りないうちは、予想をそのまま使う。"""
    deck = pool_deck.load(setup.TARGET, minutes)
    p = value.grid_of(deck, close, "p_close")
    keep = ((p > 0) == np.isfinite(deck.win)).all(axis=1) & (p > 0).any(axis=1)          # オッズのある馬の全部に予想があるレース
    deck, p = deck.take(keep), p[keep]
    deck.quinella = np.full_like(deck.quinella, np.nan)          # 馬連は、過去の全レースにそろっていないので使わない
    use, count = fit.board_of(deck), len(p)
    race, horse = np.nonzero(p > 0)
    x, quarter = pool_market.columns(use, race, horse), np.array([pool_payout.quarter(date) for date in deck.date])
    gap = np.zeros(len(race))
    for name in np.unique(quarter):
        rows = quarter[race] == name
        gap[rows] = market_gap(x[rows], race[rows], count, minutes, name)
    x = np.column_stack([np.log(p[race, horse]), gap])
    won = (deck.finish[race, horse] == 1).astype(float)
    single = np.bincount(race, weights=won, minlength=count) == 1
    out = {}
    for first in (*fit.QUARTERS[:-1], base.FINAL_FROM):
        chosen = np.flatnonzero((deck.date < first) & single)
        pick = np.isin(race, chosen)
        out[first] = (fit.fit_share(x[pick], np.searchsorted(chosen, race[pick]), won[pick], np.ones(len(chosen))) if len(chosen) >= FEWEST else START).tolist()
    return out


def win_probability(close: Mapping[int, float], live_horses: pd.DataFrame, live_frames: pd.DataFrame, frames: Mapping[int, int], minutes: int, date: str, weights: Mapping[str, list[float]]) -> dict[int, float]:
    """馬番 → 枠連に使う勝つ確率。オッズのある馬の予想が1頭でも欠けていれば空（そのレースの枠連は買わない）。"""
    use, numbers = pool_payout.board_of_race(live_horses, live_frames, frames, None)
    if not len(numbers) or any(close.get(int(number), 0.0) <= 0 for number in numbers):
        return {}
    race = np.zeros(len(numbers), dtype=int)
    gap = market_gap(pool_market.columns(use, race, numbers - 1), race, 1, minutes, date)
    x = np.column_stack([np.log([close[int(number)] for number in numbers]), gap])
    p = pool_payout.score(x, np.array(weights[pool_payout.quarter(date)]), race, 1)
    return {int(number): float(v) for number, v in zip(numbers, p)}


def options(close: Mapping[int, float], live_horses: pd.DataFrame, live_frames: pd.DataFrame, frames: Mapping[int, int], minutes: int, date: str, weights: Mapping[str, list[float]]) -> pd.DataFrame:
    """1レースの枠連の候補（ticket・a・b・p・ev）。"""
    win = win_probability(close, live_horses, live_frames, frames, minutes, date, weights)
    if not win:
        return pd.DataFrame(columns=["ticket", "a", "b", "p", "ev"])
    numbers = list(win)
    p = pool_order.ticket_probabilities(list(win.values()), numbers, [frames[no] for no in numbers], setup.TARGET, sold=(TICKET,))
    pay = pool_payout.expected_payout(live_horses, live_frames, frames, setup.TARGET, minutes, date, sold=(TICKET,))
    out = p.merge(pay, on=["ticket", "a", "b", "c"])
    return out.assign(ev=out["p"] * out["payout_hat"]).loc[lambda t: t["p"] >= LOWEST_P, ["ticket", "a", "b", "p", "ev"]]


def table(horses: pd.DataFrame, offset: int, period: str, weights: Mapping[str, list[float]]) -> pd.DataFrame:
    """盤の全レースの枠連の候補。枠連の発売が無いレースは出さない。"""
    seen, pairs, _ = odds.live(setup.TARGET, period, offset)
    seen_by, pair_by = dict(list(seen.groupby("race_id"))), dict(list(pairs.groupby("race_id")))
    sold = pd.read_parquet(base.DATA / "sold.parquet")
    sold = set(sold.loc[(sold["ticket"] == TICKET) & (sold["sold"] == 1), "race_id"])
    parts = []
    for race, some in horses.groupby("race_id", sort=False):
        if race not in sold or race not in seen_by:
            continue
        numbers = some["horse_no"].astype(int)
        close, frames = dict(zip(numbers, some["p_close"])), dict(zip(numbers, some["frame_no"].astype(int)))
        parts.append(options(close, seen_by[race], pair_by.get(race), frames, offset, some["race_date"].iloc[0], weights).assign(race_id=race))
    return pd.concat(parts, ignore_index=True)
