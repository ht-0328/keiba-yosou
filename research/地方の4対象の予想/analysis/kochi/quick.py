"""たくさんの形を比べるための、軽い精算（money.py と同じ答えになることを tests で確かめる）。"""

from __future__ import annotations

from dataclasses import dataclass

import here  # noqa: F401
import base
import money
import numpy as np
import pandas as pd


@dataclass
class Fast:
    """払戻と返還を、すぐ引ける形にしたもの。"""

    paid: dict[tuple, float]
    special: dict[tuple, float]
    gone: dict[str, set[int]]
    gone_frames: dict[str, set[int]]
    gone_same: dict[str, set[int]]

    @classmethod
    def of(cls, book: money.Book, races: set[str]) -> "Fast":
        hits = book.payouts[book.payouts["race_id"].isin(races)]
        paid = {(race, ticket, a, b, c): float(value) for race, ticket, a, b, c, value in hits[["race_id", "ticket", "a", "b", "c", "payout"]].itertuples(index=False)}
        special = {key[:2]: value for key, value in paid.items() if key[2] == 0}
        gone = {kind: {} for kind in ("馬", "枠", "同枠")}
        for race, kind, number in book.refunds.loc[book.refunds["race_id"].isin(races), ["race_id", "kind", "number"]].itertuples(index=False):
            gone[kind].setdefault(race, set()).add(int(number))
        return cls(paid, special, gone["馬"], gone["枠"], gone["同枠"])

    def one(self, race: str, bets: list[tuple[str, int, int, int, int]]) -> tuple[float, float, int]:
        """1レースの（買った額・払戻・点数）。返還の分は買った額に入れない。"""
        stake = back = 0.0
        points = 0
        for ticket, a, b, c, yen in bets:
            used = [number for number in (a, b, c) if number]
            if ticket in base.FRAME_TICKETS:
                if set(used) & self.gone_frames.get(race, set()) or (a == b and a in self.gone_same.get(race, set())):
                    continue
            elif set(used) & self.gone.get(race, set()):
                continue
            key = tuple(sorted(used)) if ticket in base.UNORDERED else tuple(used)
            stake += yen
            points += 1
            back += yen / 100.0 * (self.paid.get((race, ticket, *key, *(0,) * (3 - len(key))), 0.0) + self.special.get((race, ticket), 0.0))
        return stake, back, points


def score(races: pd.DataFrame) -> dict[str, float]:
    """レースごとの表（stake・back・points）→ 点数・的中率・回収率・上位5件（レース）を除いた回収率・幅。"""
    stake, back = races["stake"].to_numpy(), races["back"].to_numpy()
    total = stake.sum()
    if total <= 0:
        return {"レース": 0}
    draws = np.random.default_rng(1228).integers(0, len(races), size=(1000, len(races)))
    rates = back[draws].sum(axis=1) / stake[draws].sum(axis=1)
    top = np.sort(back)[::-1]
    return {"レース": int((stake > 0).sum()), "点数": float(races["points"].mean()), "円": float(stake.mean()), "的中率": float((back > 0).mean()), "回収率": float(back.sum() / total),
            "上位1除く": float((back.sum() - top[:1].sum()) / total), "上位5除く": float((back.sum() - top[:5].sum()) / total),
            "下": float(np.quantile(rates, 0.025)), "上": float(np.quantile(rates, 0.975))}
