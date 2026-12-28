"""1レースの「買う時刻に見えている表」（Card）と、そこから作る馬の表。strategy.py とバックテストが同じこれを使う（ファイルや時計を読まない）。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import g_price as price
import tickets

MIN_PRICED = 3          # 単勝のオッズがこの頭数より少なければ「オッズが無い」と見る


@dataclass(frozen=True)
class Card:
    race_id: str
    horses: pd.DataFrame                       # horse_no・frame・is_jra・p_own（専用の予想。当日のオッズを使わない）・win・place_low（買う時刻の単勝と複勝の下限。見えなければ NaN）
    sold: tuple[str, ...]                      # 発売している券種
    params: dict[str, object]                  # その年より前だけで決めた係数（params-<年>.json の powers・market_powers・curve）
    has_odds: bool = True                      # 買う時刻の断面があり、20 分より古くない


def place_probability(win: np.ndarray, powers: tuple[float, float]) -> np.ndarray:
    """勝つ確率から、複勝の対象（8 頭以上は 3 着まで・7 頭以下は 2 着まで）に入る確率。"""
    order = tickets.order_table(win, *powers)
    top2 = order.sum(axis=(1, 2)) + order.sum(axis=(0, 2))
    return top2 + (order.sum(axis=(0, 1)) if len(win) >= tickets.PLACE_THREE_FROM else 0.0)


def runners(card: Card) -> tuple[pd.DataFrame, bool]:
    """走る馬の表（m = 勝つ確率・place = 複勝の確率・price = 複勝のオッズ・value = 期待値・pop = 人気・own_rank = 専用の予想の順位）と、オッズが使えたか。

    オッズが使えないときは、m を専用の予想に差し替え、price と value は NaN にする（仮のオッズを作らない）。
    """
    horses = card.horses.sort_values("horse_no").reset_index(drop=True)
    priced = (horses["win"] > 0).to_numpy() if "win" in horses else np.zeros(len(horses), dtype=bool)
    usable = bool(card.has_odds and priced.sum() >= MIN_PRICED)
    out = (horses[priced] if usable else horses).reset_index(drop=True).copy()
    own = out["p_own"].astype(float).fillna(0.0) + 1e-6
    out["own"] = own / own.sum()
    out["m"] = (1 / out["win"]) / (1 / out["win"]).sum() if usable else out["own"]
    out["place"] = place_probability(out["m"].to_numpy(float), tuple(card.params["powers"]))
    if usable:
        seen = out["place_low"].astype(float).where(out["place_low"] > 0)
        share = place_probability(out["m"].to_numpy(float), tuple(card.params["market_powers"]))
        guess = price.estimate(pd.DataFrame({"ticket": "複勝", "q": share}), {"複勝": np.array(card.params["curve"]["複勝"])})
        out["price"] = seen.fillna(pd.Series(guess, index=out.index))
    else:
        out["price"] = np.nan
    out["value"] = out["place"] * out["price"]
    out["pop"] = out["m"].rank(ascending=False, method="first").astype(int)
    out["own_rank"] = out["own"].rank(ascending=False, method="first").astype(int)
    return out, usable
