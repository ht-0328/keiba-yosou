"""券種ごとの値段の見立て: 買う時刻の単勝オッズから、締め切りのときの各券種のオッズを見積もる（発走前のオッズが過去に無い券種のため）。

log(1 ÷ オッズ) = α ＋ β × log(q) ＋ γ × log(q)²。q は、市場の勝つ確率を「2着は λ2 乗・3着は λ3 乗」で割り振った、その組の確率。
α・β・γ は券種ごとに、その年より前の交流重賞の確定オッズだけで合わせる（よく売れる組ほど重く見る）。λ も同じ期間で決める。
複勝・ワイドは下限のオッズに合わせるので、低めの見積もりになる。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import g_common as g
from g_common import base

import combo
import odds
import tickets

MARKET_POWERS = (0.90, 0.82)          # 市場が2着・3着に付ける割り振りの初めの値（fit_powers で決め直す）


def race_table(m: np.ndarray, numbers: np.ndarray, frames: np.ndarray, sold: tuple[str, ...], powers: tuple[float, float]) -> pd.DataFrame:
    return tickets.probabilities(tickets.order_table(m, *powers), numbers, frames, sold)


def tables(horses: pd.DataFrame, column: str, sold: dict[str, tuple[str, ...]], powers: tuple[float, float], name: str) -> pd.DataFrame:
    """全レースの、組ごとの確率の表（race_id・ticket・a・b・c・``name``）。``horses`` は race_id・horse_no・frame・``column``。"""
    parts = []
    for race, part in horses.groupby("race_id", sort=True):
        table = race_table(part[column].to_numpy(float), part["horse_no"].to_numpy(int), part["frame"].to_numpy(int), sold[race], powers)
        parts.append(table.assign(race_id=race))
    return pd.concat(parts, ignore_index=True).rename(columns={"p": name})


def final_prices(periods: tuple[str, ...]) -> pd.DataFrame:
    """確定オッズ（9券種）を縦に並べた表。値段の式の答えと、参考の成績にだけ使う。"""
    parts = [odds.final(ticket, base.GRADED, period).assign(ticket=ticket) for ticket in base.TICKETS for period in periods]
    return pd.concat(parts, ignore_index=True)[["race_id", "ticket", "a", "b", "c", "odds"]]


def fit_curve(joined: pd.DataFrame) -> dict[str, np.ndarray]:
    """券種ごとの α・β・γ。``joined`` は q と odds を持つ。"""
    out = {}
    for ticket, part in joined.groupby("ticket"):
        x = np.log(part["q"].clip(1e-7).to_numpy())
        y = -np.log(part["odds"].to_numpy())
        design = np.column_stack([np.ones(len(x)), x, x * x])
        weight = np.sqrt(np.exp(x))
        out[ticket] = np.linalg.lstsq(design * weight[:, None], y * weight, rcond=None)[0]
    return out


def estimate(table: pd.DataFrame, curve: dict[str, np.ndarray]) -> np.ndarray:
    """組の表（ticket・q）の、見積もりのオッズ。1.0 より小さくはしない。"""
    x = np.log(table["q"].clip(1e-7).to_numpy())
    beta = np.stack([curve[ticket] for ticket in table["ticket"]])
    return np.maximum(np.exp(-(beta[:, 0] + beta[:, 1] * x + beta[:, 2] * x * x)), 1.0)


def fit_powers(rows: pd.DataFrame, column: str) -> tuple[float, float]:
    """実際の 2着・3着から決めた λ2・λ3（その期間の交流重賞で、対数尤度がいちばん良い格子の点）。"""
    grid = np.arange(0.5, 1.21, 0.05)
    second, third = np.zeros(len(grid)), np.zeros(len(grid))
    for _, part in rows.groupby("race_id"):
        place = {int(finish): at for at, finish in enumerate(part["finish"].fillna(99))}
        if not {1, 2, 3} <= set(place) or len(part) < 4:
            continue
        p = part[column].to_numpy(float)
        for at, power in enumerate(grid):
            gained = combo.order_log_likelihood(p, place[1], place[2], place[3], power, power)
            second[at] += gained[0]
            third[at] += gained[1]
    return float(grid[second.argmax()]), float(grid[third.argmax()])
