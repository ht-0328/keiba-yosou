"""改善研究で、たくさんの形を2通り（実際の払戻・確定オッズでの見込み）で数えるための、1レース分の材料。

- ``paid``: 券種 → 馬の位置で引く払戻の倍率（外れは 0）。同着・特払も入る。
- ``final``: 券種 → 確定オッズ。**予想と買い目の入力には使わない**（見込みの回収率を数えるときの値段と、比べる相手の「締め切りの市場」にだけ使う）。
- ``gone``: 買ったあとに返還になった馬。その馬を含む組は、買った額にも払戻にも入れない。
- 枠連は 8 × 8（枠の番号 − 1）で引く。ほかの券種は馬の位置で引く。順番の無い券種は、どの順で引いても同じ値。
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations

import here  # noqa: F401
import base
import market
import money
import numpy as np
import odds
import pandas as pd
import seen_periods
from race_view import RaceView

TICKETS = ("単勝", "複勝", "枠連", "馬連", "馬単", "ワイド", "3連複", "3連単")
#: 当たりが何組あるか（ワイドは3組。複勝は頭数による）。締め切りの市場の割合を確率に直すときに使う。
WINNERS = {"ワイド": 3.0}


@dataclass
class Case:
    view: RaceView
    period: str
    date: str
    live: bool                              # 買う時刻のオッズがあるか
    final: dict[str, np.ndarray]
    paid: dict[str, np.ndarray]
    gone: np.ndarray
    gone_frames: np.ndarray                 # 8 × 8: 返還になる枠の組
    bracket: np.ndarray                     # 買う時刻の枠連（8 × 8。無ければ NaN）
    finish: tuple[int, int, int] | None     # 1〜3着の馬の位置（同着や、断面に無い馬が来たときは None）


def tables(kind: str, ids: set[str]) -> dict[tuple[str, str], np.ndarray]:
    """（race_id・券種）→ 行の表（a・b・c・値）。``kind`` は 確定 か 払戻。"""
    if kind == "払戻":
        rows = pd.read_parquet(base.DATA / "payouts.parquet")
        rows = rows[rows["race_id"].isin(ids)].rename(columns={"payout": "value"})
        return {key: part[["a", "b", "c", "value"]].fillna(0).to_numpy(dtype=float) for key, part in rows.groupby(["race_id", "ticket"])}
    out = {}
    for ticket in TICKETS:
        rows = pd.read_parquet(base.DATA / f"final-{ticket}.parquet", filters=[("race_id", "in", list(ids))])
        out |= {(race, ticket): part[["a", "b", "c", "odds"]].fillna(0).to_numpy(dtype=float) for race, part in rows.groupby("race_id")}
    return out


def grid(view: RaceView, ticket: str, rows: np.ndarray | None, empty: float, scale: float = 1.0) -> np.ndarray:
    """行の表を、馬（枠）の位置で引く表にする。"""
    size = base.SIZE[ticket]
    count = 8 if ticket == "枠連" else len(view.numbers)
    out = np.full((count,) * size, empty)
    if rows is None:
        return out
    at = {number: number - 1 for number in range(1, 9)} if ticket == "枠連" else {int(number): index for index, number in enumerate(view.numbers)}
    for *combo, value in rows:
        if combo[0] == 0:                                   # 特払: どの組にも払う
            out[...] = value / scale
            continue
        spots = [at.get(int(number)) for number in combo[:size]]
        if None in spots:
            continue
        for order in set(permutations(spots)) if ticket in base.UNORDERED else [tuple(spots)]:
            out[order] = value / scale
    return out


def refunds(view: RaceView, gone: dict[str, set[tuple[str, int]]]) -> tuple[np.ndarray, np.ndarray]:
    horses = np.array([(view.race_id, int(number)) in gone["馬"] for number in view.numbers])
    frames = np.zeros((8, 8), dtype=bool)
    for number in range(1, 9):
        if (view.race_id, number) in gone["枠"]:
            frames[number - 1] = frames[:, number - 1] = True
        if (view.race_id, number) in gone["同枠"]:
            frames[number - 1, number - 1] = True
    return horses, frames


def finish_of(view: RaceView, paid: np.ndarray) -> tuple[int, int, int] | None:
    hits = np.argwhere(paid > 0)
    return tuple(int(v) for v in hits[0]) if len(hits) == 1 else None


def build(minutes: int, scores: pd.DataFrame | None = None, table: pd.DataFrame | None = None) -> list[Case]:
    """3期間の、買う時刻のオッズのあるレース（中止・結果の欠けは除く。日付の順）。"""
    table = seen_periods.horses(minutes) if table is None else table
    dates = table.drop_duplicates("race_id").set_index("race_id")["race_date"].to_dict()
    views = seen_periods.views(minutes, scores, table)
    ids = {view.race_id for view in views}
    book = money.Book.read()
    gone = {kind: set(zip(part["race_id"], part["number"].astype(int))) for kind, part in book.refunds[book.refunds["race_id"].isin(ids)].groupby("kind")}
    gone = {kind: gone.get(kind, set()) for kind in ("馬", "枠", "同枠")}
    paid, final, brackets = tables("払戻", ids), tables("確定", ids), live_brackets(minutes)
    out = []
    for view in views:
        if (view.race_id, "3連単") not in paid:
            continue
        won = {ticket: grid(view, ticket, paid.get((view.race_id, ticket)), 0.0, 100.0) for ticket in TICKETS}
        shut = {ticket: grid(view, ticket, final.get((view.race_id, ticket)), np.nan) for ticket in TICKETS}
        period = seen_periods.period_of(pd.Series([view.race_id]))[0]
        out.append(Case(view, period, dates[view.race_id], True, shut, won, *refunds(view, gone), brackets.get(view.race_id, np.full((8, 8), np.nan)), finish_of(view, won["3連単"])))
    return out


def live_brackets(minutes: int) -> dict[str, np.ndarray]:
    """買う時刻の枠連のオッズ（race_id → 8 × 8）。"""
    seen_periods.read_opened()
    out = {}
    for period in seen_periods.PERIODS:
        _, frames, _ = odds.live(here.TARGET, period, minutes)
        for race, part in frames.groupby("race_id"):
            table = np.full((8, 8), np.nan)
            a, b = part["a"].to_numpy() - 1, part["b"].to_numpy() - 1
            table[a, b] = table[b, a] = part["odds"].to_numpy()
            out[race] = table
    return out


def close_chance(case: Case, ticket: str) -> np.ndarray:
    """締め切りの市場が見ている当たる確率（確定オッズの逆数の割合）。"""
    price = case.final[ticket]
    share = np.where(np.isfinite(price) & (price > 0), 1.0 / np.where(price > 0, price, 1.0), 0.0)
    if ticket in base.UNORDERED:
        many = {2: 2.0, 3: 6.0}[base.SIZE[ticket]]
        total = (share.sum() + np.trace(share)) / 2 if ticket == "枠連" else share.sum() / many
    else:
        total = share.sum()
    winners = WINNERS.get(ticket, 1.0) if ticket != "複勝" else (3.0 if len(case.view.numbers) >= 8 else 2.0)
    return share / total * winners if total > 0 else share


def frame_chance(view: RaceView) -> np.ndarray:
    """枠連の当たる確率（8 × 8。どちらの順で引いても同じ値）。"""
    exacta = view.order.sum(axis=2)
    member = (view.frames[:, None] == np.arange(1, 9)[None, :]).astype(float)
    pairs = member.T @ exacta @ member
    return pairs + pairs.T - np.diag(np.diag(pairs))


LIVE = market.LIVE
