"""券種どうしの評価の違いで、割安な組が買えるか。勝つ確率（市場だけ／材料も入れた予想）× 払戻の見込み で、9券種の期待値の高い組を買ったときの成績。

    uv run python "research/地方の4対象の予想/analysis/pools/c07_value.py" 南関東 14

- 勝つ確率:
  ・市場 … 買う時刻の単勝・複勝・枠連（・馬連）から読んだもの（c05）。材料は使わない。
  ・材料＋市場 … 前の研究の「学びを移した予想」（材料を全部。平地だけ。2024-07〜）に、券種の間の差（市場 ÷ 単勝だけ）を足したもの。足す重みは、四半期ごとにそれより前だけで決める。
- 払戻の見込み: c02 の payout_hat（その日より前だけで学んだもの）。9券種の当たる確率は、着順の指数と馬番の近さを入れて作る。
- 買い方: 期待値の線ごとに、線を超えた組を全部買う／レースごとに期待値がいちばん高い1点だけ買う。払戻は確定の値。返還になった組は、選んだあとで外す（買う時刻には分からないので、次の組へ移さない）。
- 参考（買えない）: 同じ確率で、確定オッズで期待値を計算した場合。
出力: data/value-<対象>-K<分>.parquet（成績の表）。c09 がまとめる。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pool_paths  # noqa: E402
import base  # noqa: E402
import c02_payout_fit as fit  # noqa: E402
import common  # noqa: E402
import pool_deck  # noqa: E402
import pool_features as features  # noqa: E402
import pool_market  # noqa: E402
import pool_order  # noqa: E402
import pool_payout  # noqa: E402

LINES = (0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5, 2.0)
#: 期待値の計算に入れる組の、当たる確率の下限（これより小さい組は、確率の誤差のほうが大きい）。
LOWEST_P = {"単勝": 0.02, "複勝": 0.05, "枠連": 0.01, "枠単": 0.005, "馬連": 0.005, "馬単": 0.003, "ワイド": 0.02, "3連複": 0.003, "3連単": 0.0007}


def grid_of(deck: pool_deck.Deck, table: pd.DataFrame, name: str) -> np.ndarray:
    return np.nan_to_num(pool_deck.grid(deck.race_id, table, name))


def materials(deck: pool_deck.Deck, minutes: int, live: np.ndarray, market: np.ndarray) -> np.ndarray | None:
    """学びを移した予想に、券種の間の差を足した確率（レース × 18）。無いレースは 0。"""
    path = common.DATA / f"transfer-K{pool_deck.OLD_MINUTES.get(minutes, minutes)}-b5.parquet"          # 14 分前の版は無いので、1分早い 15 分前の予想
    table = pd.read_parquet(path, columns=["race_id", "horse_no", "p_close"], filters=[("race_id", "in", list(deck.race_id))])
    if table.empty:
        return None
    close = grid_of(deck, table, "p_close")
    good = (close > 0) & (market > 0) & (live > 0)
    whole = good.sum(axis=1) == (market > 0).sum(axis=1)
    race, horse = np.nonzero(good & whole[:, None])
    x = np.column_stack([np.log(close[race, horse]), np.log(market[race, horse] / live[race, horse])])
    won = (deck.finish[race, horse] == 1).astype(float)
    single = np.bincount(race, weights=won, minlength=len(deck.race_id)) == 1
    quarter, out = np.array([pool_payout.quarter(date) for date in deck.date]), np.zeros_like(close)
    for first in fit.QUARTERS:
        rows = quarter[race] == first
        if not rows.any():
            continue
        chosen = np.flatnonzero((deck.date < first) & single)
        beta = np.array([1.0, 0.0])
        if len(chosen) >= 60:
            pick = np.isin(race, chosen)
            beta = fit.fit_share(x[pick], np.searchsorted(chosen, race[pick]), won[pick], np.ones(len(chosen)))
        out[race[rows], horse[rows]] = pool_payout.score(x[rows], beta, race[rows], len(deck.race_id))
    return out


def probability(ticket: str, table: pd.DataFrame, win: np.ndarray, deck: pool_deck.Deck, power: dict) -> np.ndarray:
    """組ごとの当たる確率。table は race（deck の行）の順。"""
    power, race, size = {**power, "first": 1.0}, table["race"].to_numpy(), fit.BATCH.get(ticket, 1000)
    paid, out = features.paid_places((win > 0).sum(axis=1)), np.empty(len(table))
    for first in range(0, len(win), size):
        low, high = np.searchsorted(race, [first, first + size])
        if high > low:
            part = table.iloc[low:high]
            place = (race[low:high] - first, *[part[name].to_numpy(int) - 1 for name in "abc"[:base.SIZE[ticket]]])
            out[low:high] = features.market(ticket, win[first:first + size], deck.frames[first:first + size], paid[first:first + size], power, lanes=True)[place]
    return out


def score(paid: np.ndarray, race: np.ndarray, days: np.ndarray, universe: int) -> dict[str, float]:
    count = len(paid)
    top = np.sort(paid)[::-1][:5].sum()
    # 幅は、開催日ごとの収支のばらつきから出す
    day = pd.DataFrame({"day": days, "paid": paid, "n": 1}).groupby("day").sum()
    rate = paid.sum() / count
    error = np.sqrt(((day["paid"] - rate * day["n"]) ** 2).sum()) / count
    return {"点数": count, "レース": len(np.unique(race)), "購入率": len(np.unique(race)) / universe, "当たり": int((paid > 0).sum()), "回収率": rate, "標準誤差": error, "上位5件を除く": (paid.sum() - top) / count}


def results(table: pd.DataFrame, value: np.ndarray, deck: pool_deck.Deck, target: str) -> list[dict]:
    out, race, paid, stays = [], table["race"].to_numpy(), table["payout"].to_numpy(), ~table["refund"].to_numpy(bool)
    date = deck.date[race]
    best = np.zeros(len(table), dtype=bool)
    order = np.lexsort((-value, race))
    best[order[np.r_[True, race[order][1:] != race[order][:-1]]]] = True
    for period in ("作る", "選ぶ"):
        first, end = base.PERIODS[target][period]
        inside = (date >= first) & (date < end)
        universe = len(np.unique(race[inside]))
        for line in LINES:
            for rule, keep in (("線を超えた組を全部", inside & stays & (value >= line)), ("レースで1点", inside & stays & best & (value >= line))):
                if keep.sum() >= 10:
                    out.append({"期間": period, "買い方": rule, "線": line, **score(paid[keep], race[keep], date[keep], universe)})
    return out


def main() -> None:
    common.lower_priority()
    target, minutes = sys.argv[1], int(sys.argv[2])
    deck = pool_deck.load(target, minutes)
    power, saved = pool_order.powers()[target], pool_market.table(target, minutes)
    live, market = grid_of(deck, saved, "p_live"), grid_of(deck, saved, "p_market")
    wins = {"市場": market}
    if target != base.BANEI:
        wins["材料＋市場"] = materials(deck, minutes, live, market)
    rows = []
    for ticket in base.TICKETS:
        path = pool_paths.DATA / f"payout-{target}-K{minutes}-{ticket}.parquet"
        if not path.exists():
            continue
        whole = pd.read_parquet(path)
        whole["race"] = pd.Index(deck.race_id).get_indexer(whole["race_id"])
        whole = whole.sort_values("race", kind="stable").reset_index(drop=True)
        for name, win in wins.items():
            table = whole[(win[whole["race"].to_numpy()] > 0).any(axis=1)].reset_index(drop=True)
            p = probability(ticket, table, win, deck, power)
            keep = p >= LOWEST_P[ticket]
            table, p = table[keep].reset_index(drop=True), p[keep]
            for kind, odds in (("買う時刻の見込み", table["payout_hat"]), ("確定オッズ（参考）", table["odds"])):
                rows += [{"対象": target, "分前": minutes, "確率": name, "券種": ticket, "オッズ": kind, **row} for row in results(table, p * np.nan_to_num(odds.to_numpy(float)), deck, target)]
        print(ticket, flush=True)
    pd.DataFrame(rows).to_parquet(pool_paths.DATA / f"value-{target}-K{minutes}.parquet", index=False)


if __name__ == "__main__":
    main()
