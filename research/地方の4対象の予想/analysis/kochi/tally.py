"""改善研究で、たくさんの形を同じ物差しで数える部品。

形は ``Case -> [（券種, 組の並び, 1点の円）]`` の関数。組は馬の位置（枠連だけ、枠番 − 1）。数えるのは2通り:

- 実際: 払戻の実績。返還の組は、買った額にも払戻にも入れない。
- 見込み: 「当たる確率 × 確定オッズ」。当たる確率は、締め切りの市場（確定オッズの逆数の割合）q と予想 p を混ぜた q + w × (p − q)。
  ふだんの p は、締め切りのオッズまで知っている予想（informed.py。w は券種ごとに「作る」の当たり外れで決めた値）。買う時刻の予想を p にして w = 1 とすれば、その予想がそのまま正しいときの見込みになる。
  当たりの運に左右されにくいので、数本の大きな当たりで形を選んでしまうのを防ぐために使う。買う時刻には分からない値なので、買い目を決める入力には使わない。
"""

from __future__ import annotations

import pickle
from collections.abc import Callable, Iterable

import cases as case_table
import here  # noqa: F401
import numpy as np
import pandas as pd
import seen_periods
from cases import Case

Line = tuple[str, list[tuple[int, ...]], int]
Form = Callable[[Case], list[Line]]
#: 払戻は、確定オッズの表の値（複勝・ワイドは下限）より少し高い。中央の倍率。
OVER_LOW = {"複勝": 1.12, "ワイド": 1.02}
DRAWS, TOP = 4000, 5


def load(minutes: int) -> list[Case]:
    """3期間の Case（1回作ったら保存して使い回す）。"""
    path = seen_periods.WORK / f"cases-K{minutes}.pkl"
    if path.exists():
        with path.open("rb") as handle:
            return pickle.load(handle)
    made = case_table.build(minutes)
    with path.open("wb") as handle:
        pickle.dump(made, handle)
    return made


def forecast(case: Case, ticket: str) -> np.ndarray:
    return case_table.frame_chance(case.view) if ticket == "枠連" else case.view.chance(ticket)


def worth(case: Case, ticket: str, weight: float) -> np.ndarray:
    """1円あたりの見込みの払戻の表（組の位置で引く）。売られていない組は 0。"""
    chance, price = case_table.close_chance(case, ticket), np.nan_to_num(case.final[ticket], nan=0.0)
    return (chance + weight * (forecast(case, ticket) - chance)) * price * OVER_LOW.get(ticket, 1.0)


class Scale:
    """見込みの表を、Case ごとに1回だけ作って覚えておく。``known`` を渡すと、同じレースのそちらの Case の予想で数える（買い目は元の Case で組んだまま）。"""

    def __init__(self, weights: dict[str, float], known: Iterable[Case] = ()) -> None:
        self.weights = weights
        self._known = {case.view.race_id: case for case in known}
        self._kept: dict[tuple[str, str], np.ndarray] = {}

    def of(self, case: Case, ticket: str) -> np.ndarray:
        key = (case.view.race_id, ticket)
        if key not in self._kept:
            self._kept[key] = worth(self._known.get(case.view.race_id, case), ticket, self.weights[ticket])
        return self._kept[key]


def one(case: Case, lines: list[Line], scales: Iterable[Scale]) -> dict:
    """1レースの、買った額・戻った額・見込みの額・点数・いちばん大きい払戻。"""
    stake = back = points = top = 0.0
    hopes = [0.0 for _ in scales]
    for ticket, combos, yen in lines:
        if not combos or yen <= 0:
            continue
        at = tuple(np.array(combos).T)
        alive = ~(case.gone_frames[at] if ticket == "枠連" else np.any([case.gone[part] for part in at], axis=0))
        paid = case.paid[ticket][at] * alive * yen
        stake += yen * alive.sum()
        back += paid.sum()
        points += alive.sum()
        top = max(top, paid.max(initial=0.0))
        hopes = [hope + float((scale.of(case, ticket)[at] * alive).sum() * yen) for hope, scale in zip(hopes, scales)]
    return {"race_id": case.view.race_id, "date": case.date, "period": case.period, "stake": stake, "back": back, "points": points, "top": top, **{f"hope{index}": hope for index, hope in enumerate(hopes)}}


def run(table: list[Case], form: Form, scales: Iterable[Scale] = ()) -> pd.DataFrame:
    return pd.DataFrame([one(case, form(case), scales) for case in table])


def swing(stake: np.ndarray, back: np.ndarray, seed: int = 0) -> tuple[float, float]:
    """レースを引き直したときの、回収率の95%の幅。"""
    if len(stake) < 2 or stake.sum() == 0:
        return float("nan"), float("nan")
    pick = np.random.default_rng(seed).integers(0, len(stake), (DRAWS, len(stake)))
    rate = back[pick].sum(axis=1) / np.clip(stake[pick].sum(axis=1), 1, None)
    return tuple(float(value) for value in np.quantile(rate, [0.025, 0.975]))


def worst_run(hit: np.ndarray) -> int:
    longest = now = 0
    for one_hit in hit:
        now = 0 if one_hit else now + 1
        longest = max(longest, now)
    return longest


def deepest(gain: np.ndarray) -> float:
    total = np.concatenate([[0.0], np.cumsum(gain)])
    return float((np.maximum.accumulate(total) - total).max())


def figures(rows: pd.DataFrame) -> dict[str, float]:
    """1つの期間（または全部）の数字。"""
    rows = rows[rows["stake"] > 0].sort_values(["date", "race_id"])
    stake, back = rows["stake"].to_numpy(), rows["back"].to_numpy()
    low, high = swing(stake, back)
    whole = max(stake.sum(), 1.0)
    return {"レース": len(rows), "点数": rows["points"].mean(), "1レースの円": stake.mean() if len(rows) else 0.0, "的中": int((back > 0).sum()), "的中率": float((back > 0).mean()), "回収率": back.sum() / whole, "下": low, "上": high,
            "5件除く": (back.sum() - np.sort(rows["top"].to_numpy())[::-1][:TOP].sum()) / whole, "見込み": rows["hope0"].sum() / whole if "hope0" in rows else float("nan"),
            "予想どおりなら": rows["hope1"].sum() / whole if "hope1" in rows else float("nan"), "最大連敗": worst_run(back > 0), "最大の落ち込み": deepest(back - stake), "赤字の的中": float(((back > 0) & (back < stake)).sum() / max((back > 0).sum(), 1))}


def by_period(rows: pd.DataFrame) -> dict[str, dict[str, float]]:
    parts = {name: rows[rows["period"] == name] for name in seen_periods.PERIODS}
    return {name: figures(part) for name, part in {**parts, "全部": rows}.items()}


def worst(found: dict[str, dict[str, float]], name: str = "回収率") -> float:
    """3つの期間のうち、いちばん悪い値。"""
    return min(found[period][name] for period in seen_periods.PERIODS)


def flat(name: str, found: dict[str, dict[str, float]], **extra: object) -> dict:
    """試した方式の表の1行。"""
    keep = ("的中率", "回収率", "下", "上", "5件除く", "見込み", "予想どおりなら")
    out = {"方式": name, **extra, "点数": round(found["全部"]["点数"], 1), "1レースの円": round(found["全部"]["1レースの円"])}
    out |= {f"{period}の{key}": round(found[period][key], 4) for period in (*seen_periods.PERIODS, "全部") for key in keep}
    return out | {"いちばん悪い期間の回収率": round(worst(found), 4)}


def short(name: str, found: dict[str, dict[str, float]]) -> str:
    """途中の比べ用の1行（作る／選ぶ／最後／全部）。"""
    def line(key: str) -> str:
        return "/".join(f"{found[period][key]:.0%}" for period in (*seen_periods.PERIODS, "全部"))
    whole = found["全部"]
    return f"{name}: {whole['点数']:.1f}点 的中 {line('的中率')} 回収 {line('回収率')} ({whole['下']:.0%}〜{whole['上']:.0%}) 5件除く {line('5件除く')} 見込み {line('見込み')} 予想どおり {whole['予想どおりなら']:.0%}"
