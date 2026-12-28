"""1レースの全部の買い目に、当たる確率 p・見込みの払戻（オッズ）・期待値 ev を付ける純粋な部品（本番と確かめで同じものを使う）。

入力の馬の表: horse_no・waku・m（締め切りの単勝の割合の見込み）・s1・s2・s3（段ごとの点数）・n21〜n33（隣どうしの上乗せ）・win・place_low・place_high（買う時刻のオッズ）。
"""

from __future__ import annotations

from collections.abc import Collection

import numpy as np
import pandas as pd

import base
import market
import stage2
import tickets

#: 複勝の払戻の見込み: 1 +（買う時刻の幅の真ん中 − 1）× この割合。仮の値で、見込みは実際より高めに出る（決めた形は複勝を買わないので、合わせ直していない）。
PLACE_SHRINK = 0.85
#: 組の券種の見込みの払戻の上限（当たる確率のごく小さい組で、見込みだけが大きくなりすぎるのを防ぐ）。
CAP = {"馬連": 500.0, "馬単": 1000.0, "ワイド": 200.0, "3連複": 1500.0, "3連単": 5000.0, "枠連": 300.0}
#: 当たった組の払戻は、見込みより低くなりやすい（当たる組ほど最後に売れる）。その割引（「作る」の的中の、払戻÷見込みの中央）。
HIT_RATIO = {"単勝": 0.96, "枠連": 0.90, "馬連": 0.89, "馬単": 0.88, "ワイド": 0.93, "3連複": 0.86, "3連単": 0.84}


def table_of(horses: pd.DataFrame, sold: Collection[str], bracket: dict[tuple[int, int], float]) -> pd.DataFrame:
    """1レースの組の表（ticket・a・b・c・p・h）。h は、締め切りの単勝の割合の見込みから素直に出した世間の確率。"""
    numbers, frames = horses["horse_no"].to_numpy(dtype=int), horses["waku"].to_numpy(dtype=int)
    order = stage2.order_of(horses)
    mine = tickets.probabilities(order, numbers, frames, sold=sold)
    crowd = tickets.probabilities(market.harville(horses["m"].to_numpy(dtype=float)), numbers, frames, sold=sold)
    mine["h"], mine["heads"] = crowd["p"].to_numpy(), len(numbers)
    odds = np.full(len(mine), np.nan)
    for ticket, column in (("単勝", "m"), ("複勝", None)):
        at = (mine["ticket"] == ticket).to_numpy()
        if not at.any():
            continue
        if column:
            odds[at] = market.RATE[ticket] / horses[column].to_numpy(dtype=float)
        else:
            odds[at] = 1 + PLACE_SHRINK * ((horses["place_low"] + horses["place_high"]).to_numpy(dtype=float) / 2 - 1)
    at = (mine["ticket"] == "枠連").to_numpy()
    if at.any():
        seen = np.array([bracket.get((a, b), np.nan) for a, b in zip(mine.loc[at, "a"], mine.loc[at, "b"])], dtype=float)
        share = mine.loc[at, "h"].to_numpy()
        live = np.where(seen > 0, market.RATE["枠連"] / seen, share)
        odds[at] = market.RATE["枠連"] / np.sqrt(np.clip(share, 1e-6, None) * np.clip(live, 1e-6, None))
    mine["odds_hat"] = odds
    return mine


def fill_pools(table: pd.DataFrame, share: dict[str, np.ndarray], models: dict) -> pd.DataFrame:
    """馬連・馬単・ワイド・3連複・3連単の見込みの払戻を、世間の買い方の見積もり（market.py）から入れ、期待値を付ける。``table`` は何レース分でもよい。"""
    parts = [table[table["odds_hat"].notna()]]
    for ticket, model in models.items():
        part = table[(table["ticket"] == ticket)].copy()
        if part.empty:
            continue
        guess = np.exp(model.predict(market.inputs(part, share, ticket)))
        guess = guess / pd.Series(guess).groupby(part["race_id"].to_numpy()).transform("sum").to_numpy()
        part["odds_hat"] = market.RATE[ticket] / market.WINNERS.get(ticket, 1) / guess
        parts.append(part)
    out = pd.concat(parts, ignore_index=True)
    out["odds_hat"] = np.minimum(np.maximum(out["odds_hat"], 1.0), out["ticket"].map(CAP).fillna(np.inf))
    out["odds_hat"] = np.maximum(out["odds_hat"] * out["ticket"].map(HIT_RATIO).fillna(1.0), 1.0)
    out["ev"] = out["p"] * out["odds_hat"]
    return out


def pool_models() -> dict:
    import runs

    return {ticket: market.load(runs.DATA / f"pool-{ticket}.txt") for ticket in ("馬連", "馬単", "ワイド", "3連複", "3連単")}


def share_of(horses: pd.DataFrame) -> np.ndarray:
    out = np.zeros(20)
    out[horses["horse_no"].to_numpy(dtype=int)] = horses["m"].to_numpy(dtype=float)
    return out


def tickets_sold(sold: pd.DataFrame, race_id: str) -> list[str]:
    return [ticket for ticket in base.TICKETS if (race_id, ticket) in sold.index]
