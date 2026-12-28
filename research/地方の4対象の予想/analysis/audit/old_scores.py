"""版ごとの買い目（old_bets）を、共通の精算と報告（money.py・report.py）で数える部品。対象ごと・4対象の合計・K14 との差・今の届き方の見込み。

どの版も、母数は期間の全レース（オッズが古い・無いレースも入れる）。買い目は決めた方式が出したものを、そのまま精算する。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache

import pandas as pd

import base
import decision
import money
import odds
import old_bets
import report
import settle

WHOLE = "4対象の合計"
THREE = "3期間"
SWAPPED = 5          # 差を見るときに除く、損益の入れ替わりが大きいレースの数
EVER = ("", "9999")


@dataclass(frozen=True)
class Span:
    """数える期間: 作る・選ぶ・最後 か 3期間（全部を足したもの）と、その中の日の範囲（始まり・終わり。終わりの日は入れない）。"""

    name: str
    period: str
    days: tuple[str, str] = EVER


BUILD, CHOOSE, LAST, ALL_THREE = Span("作る", "作る"), Span("選ぶ", "選ぶ"), Span("最後", "最後"), Span("3期間を通して", THREE)
#: 4対象が全部そろう日（南関東の「作る」の初日）から。合計は、これより前だと対象がそろわない。
TOGETHER = Span("4対象がそろう 2024-07〜2026-12", THREE, (base.PERIODS[base.SOUTH]["作る"][0], EVER[1]))
#: 発表が1分おきだった時期だけ。K の違いが、そのまま断面の古さの違いになる。
EVERY_MINUTE = Span("発表が1分おきの 2024-11〜2026-08", THREE, ("2024-11-01", "2026-09-01"))


@cache
def races_of(target: str, period: str) -> pd.DataFrame:
    return odds.races(target, period)


@cache
def book() -> money.Book:
    """精算の表のうち、4対象の3期間のレースだけ（全部のままだと、1回の精算に何秒もかかる）。4対象とも、門を開けた確かめ（opened.confirm）を済ませてから呼ぶ。"""
    whole, ids = money.Book.read(), set(pd.concat([races_of(target, period)["race_id"] for target, period in parts(WHOLE, THREE)]))
    return money.Book(*[table[table["race_id"].isin(ids)].reset_index(drop=True) for table in (whole.payouts, whole.refunds, whole.sold)])


@dataclass(frozen=True)
class Score:
    """1つの版の、1つの対象・期間の成績と、開催日ごとの金額。"""

    result: report.Result
    days: pd.DataFrame
    spare: int          # 代替の買い目に回ったレース

    @property
    def values(self) -> dict[str, float]:
        return self.result.values

    @property
    def points(self) -> int:
        """買った点の数（返還を除く）。"""
        return int((self.result.settled["stake"] > 0).sum())

    @property
    def by_race(self) -> pd.DataFrame:
        """レースごとの、買った額と払戻。"""
        return self.result.settled.groupby("race_id")[["stake", "paid"]].sum()


def parts(target: str, period: str) -> list[tuple[str, str]]:
    """対象と期間の名前 → 足し合わせる（対象, 期間）。"""
    targets = base.TARGETS if target == WHOLE else (target,)
    periods = old_bets.PERIODS if period == THREE else (period,)
    return [(one, name) for one in targets for name in periods]


def loaded(pairs: Sequence[tuple[str, str]], version: str) -> tuple[pd.DataFrame, pd.DataFrame, set[str]]:
    """（全レース, 買い目, 予想できなかったレース）。同じレースが2つの対象に入っていたら止める。"""
    races, bets, missing = [], [], set()
    for target, period in pairs:
        found, gone = old_bets.load(target, period, version)
        races.append(races_of(target, period))
        bets.append(found)
        missing |= set(gone)
    whole = pd.concat(races, ignore_index=True)
    if whole["race_id"].duplicated().any():
        raise ValueError("同じレースが2回入っています")
    return whole, pd.concat(bets, ignore_index=True), missing


def score(target: str, span: Span, version: str) -> Score:
    races, bets, missing = loaded(parts(target, span.period), version)
    first, end = span.days
    races = races[(races["date"] >= first) & (races["date"] < end)]
    bets = bets[bets["race_id"].isin(set(races["race_id"]))]
    result = report.evaluate(f"{target}・{span.name}・{version}", races, bets, book(), missing & set(races["race_id"]))
    days = settle.day_frame(result.settled, universe(result))
    return Score(result, days, bets.loc[bets["kind"] == decision.FALLBACK, "race_id"].nunique())


def universe(result: report.Result) -> settle.Universe:
    held = result.races[result.races["race_id"].isin(set(book().payouts["race_id"]))]
    return settle.Universe(pd.DataFrame({"race_id": held["race_id"], "race_date": held["date"]}))


def gap(days: pd.DataFrame, basis: pd.DataFrame) -> tuple[float, float, float]:
    """回収率の差（この版 − 比べる版）と、その 95% の幅（同じ開催日をそろえて再抽出）。"""
    return settle.difference_interval(days, basis)


def steady_gap(races: pd.DataFrame, basis: pd.DataFrame, top: int = SWAPPED) -> float:
    """損益の違いが大きい ``top`` レースを両方から除いたときの、回収率の差。少数の大きな当たりの入れ替わりでなく、続いて出ている差かどうかの目安。

    損益の変わったレースが ``top`` の2倍以下しか無いときは、除いた残りで言えることが無いので NaN。
    """
    both = races.join(basis, how="outer", lsuffix="_版", rsuffix="_基準").fillna(0.0)
    moved = both["paid_版"] - both["stake_版"] - both["paid_基準"] + both["stake_基準"]
    if int((moved != 0).sum()) <= 2 * top:
        return float("nan")
    rest = both.drop(moved.abs().nlargest(top).index).sum()
    return float(rest["paid_版"] / rest["stake_版"] - rest["paid_基準"] / rest["stake_基準"])


def swapped(new: pd.DataFrame, old: pd.DataFrame) -> tuple[int, int, int]:
    """精算した買い目どうしを比べて、（買い目が変わったレース, その中で ``old`` が当てたレース, ``new`` が当てたレース）。"""
    keys = [*old_bets.KEYS, "stake"]
    both = new[keys].merge(old[keys], on=keys, how="outer", indicator=True)
    races = set(both.loc[both["_merge"] != "both", "race_id"])
    return len(races), *(table.loc[table["race_id"].isin(races) & (table["paid"] > 0), "race_id"].nunique() for table in (old, new))


def mixed(parts: Mapping[str, pd.DataFrame], weights: Mapping[str, float]) -> pd.DataFrame:
    """版を割合で混ぜた、開催日（またはレース）ごとの金額（どのレースも、その割合でどれかの版の買い目になる、としたときの見込み）。片方の版だけにある行も入れる。"""
    return pd.concat([parts[name] * weight for name, weight in weights.items()]).groupby(level=0).sum()


def rate(days: pd.DataFrame) -> float:
    return float(days["paid"].sum() / days["stake"].sum()) if days["stake"].sum() else float("nan")


def shared_points(target: str, span: Span, version: str, basis: str) -> float:
    """``basis`` の版の買い目のうち、この版でも買う点の割合（日の範囲では絞らない）。"""
    old, new = [pd.concat([old_bets.load(one, name, which)[0][old_bets.KEYS] for one, name in parts(target, span.period)]) for which in (basis, version)]
    return len(old.merge(new, on=old_bets.KEYS)) / max(len(old), 1)
