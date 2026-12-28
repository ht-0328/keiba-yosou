"""レースの並べ方: 「どのレースから先に買うか」を決める点の作り方の一覧（購入率の比べ e18_rates.py が使う）。

- 並べ方 = 買う組の選び方（picks）と、レースの点（score。高いレースから先に買う）の組。
- 使うのは、買う時刻に見えているものだけ（期待値・確率・オッズ・断面の新しさ・頭数・2つの予想・見積もりを直した値）。確定オッズと結果は渡さない。
- 向き（多い順・少ない順）が違えば、別の並べ方として数える。
- 発売額（票数）の並べ方は数えられない。地方の発走前のオッズの記録は、票数の欄が全部 0 で入っている。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
import setup

import forms
import frame_fix
import odds
import outcomes
import seen

FIXED = {"p": "p_fix", "pay": "pay_fix", "ev": "ev_fix"}          # 枠連の見積もりを直した値の列（単勝は元のまま）
SEEN = [*seen.KEYS, "p", "ev", "pay", "ev_all", "ev_south", *FIXED.values()]          # 並べ方に渡してよい列（結果の列は入れない）


@dataclass(frozen=True)
class Order:
    """1つの並べ方。"""

    name: str
    picks: Callable[[pd.DataFrame], pd.DataFrame]                          # 候補の全部 → 買う組
    score: Callable[[pd.DataFrame, pd.DataFrame], pd.Series]          # （買う組, レースの表）→ レースごとの点


@lru_cache(maxsize=None)
def table(offset: int) -> pd.DataFrame:
    """候補の全部に、枠連の見積もりを直した値を足した表（直しの係数は、その日を含まない側で決めたもの）。"""
    whole = outcomes.table(offset)
    return whole.merge(frame_fix.walk(whole)[[*seen.KEYS, *FIXED]].rename(columns=FIXED), on=seen.KEYS, how="left")


def race_facts(offset: int) -> pd.DataFrame:
    """レースごとの、買う時刻に見えているもの（断面の新しさ・頭数・1番人気の支持・予想と市場の違い・いちばん高い単勝の期待値）。"""
    seen.opened.confirm(setup.TARGET)          # 親が開けた記録があるときだけ、最後の期間を読める
    heads = pd.concat([odds.live(setup.TARGET, period, offset)[2] for period in ("作る＋選ぶ", seen.LAST)], ignore_index=True).set_index("race_id")
    horses = seen.horses(offset)
    horses = horses[~horses["old"]]
    gap = horses["p_close"] * np.log(horses["p_close"].clip(lower=1e-6) / horses["m_close"].clip(lower=1e-6))
    by_race = horses.assign(gap=gap).groupby("race_id").agg(頭数=("horse_no", "size"), 一番人気=("m_prob", "max"), 違い=("gap", "sum"))
    known = table(offset)[SEEN]
    best = known[known["ticket"] == "単勝"].groupby("race_id")["ev"].max().rename("単勝の期待値")
    return by_race.join(heads["age"].rename("古さ")).join(best)


def now_picks(table: pd.DataFrame) -> pd.DataFrame:
    """決めた方式の買う組（枠連 1.2 以上を5点まで＋単勝 1.10 以上を1頭）。"""
    return outcomes.picked(table)


def single_only(table: pd.DataFrame) -> pd.DataFrame:
    """単勝だけ（期待値がいちばん高い1頭。線は購入率で決まる）。"""
    return outcomes.picked(table[table["ticket"] == "単勝"], single_ev=0.0)


def frames_only(table: pd.DataFrame) -> pd.DataFrame:
    return outcomes.picked(table[table["ticket"] == "枠連"])


def one_frame(table: pd.DataFrame) -> pd.DataFrame:
    return outcomes.picked(table[table["ticket"] == "枠連"], frame_ev=0.0, frame_points=1)


def at_least(p: float) -> Callable[[pd.DataFrame], pd.DataFrame]:
    """当たる確率の下限を ``p`` に上げて、決めた方式の線で選ぶ。"""
    return lambda table: outcomes.picked(table[table["p"] >= p])


def fixed_picks(table: pd.DataFrame) -> pd.DataFrame:
    """見積もりを直した枠連（線 1.10・5点まで）＋単勝。"""
    return outcomes.picked(table, frame_ev=forms.FIXED_LINE, value="ev_fix")


def both_agree(table: pd.DataFrame) -> pd.DataFrame:
    """半分ずつの予想の、どちらで見ても線を超える組だけ。"""
    least = np.where(table["ticket"] == "枠連", 1.20, 1.10)
    return outcomes.picked(table[(table["ev_all"] >= least) & (table["ev_south"] >= least)])


def by(column: str, how: str, sign: int = 1) -> Callable[[pd.DataFrame, pd.DataFrame], pd.Series]:
    return lambda picks, _: sign * picks.groupby("race_id")[column].agg(how)


def fact(column: str, sign: int = 1) -> Callable[[pd.DataFrame, pd.DataFrame], pd.Series]:
    return lambda picks, facts: sign * facts[column].reindex(pd.Index(picks["race_id"].unique(), name="race_id")).astype(float)


def gain_total(picks: pd.DataFrame, _: pd.DataFrame) -> pd.Series:
    return (picks["ev"] - 1.0).groupby(picks["race_id"]).sum()


def gain_over_swing(picks: pd.DataFrame, _: pd.DataFrame) -> pd.Series:
    """期待の利益の合計 ÷ 払戻のばらつき（どの組も同時には当たらないとして、Σ 確率×払戻²の平方根）。"""
    swing = np.sqrt((picks["p"] * picks["pay"] ** 2).groupby(picks["race_id"]).sum())
    return gain_total(picks, _) / swing


def with_fixed(score: Callable[[pd.DataFrame, pd.DataFrame], pd.Series]) -> Callable[[pd.DataFrame, pd.DataFrame], pd.Series]:
    """同じ点を、直した値で数える。"""
    return lambda picks, facts: score(picks[seen.KEYS].assign(**{name: picks[fixed] for name, fixed in FIXED.items()}), facts)


def lower_view(picks: pd.DataFrame, _: pd.DataFrame) -> pd.Series:
    """2つの予想のうち低いほうの期待値の平均。"""
    return picks[["ev_all", "ev_south"]].min(axis=1).groupby(picks["race_id"]).mean()


def closeness(picks: pd.DataFrame, _: pd.DataFrame) -> pd.Series:
    """2つの予想の期待値の差（log）が小さいほど高い。"""
    return -np.log(picks["ev_all"] / picks["ev_south"]).abs().groupby(picks["race_id"]).mean()


def both_tickets(picks: pd.DataFrame, _: pd.DataFrame) -> pd.Series:
    """単勝と枠連の両方が出たレースを先に。同じ中では期待値の平均の順。"""
    some = picks.groupby("race_id").agg(kinds=("ticket", "nunique"), ev=("ev", "mean"))
    return (some["kinds"] == 2) * 100.0 + some["ev"]


NOW = Order("期待値の平均（今の並べ方）", now_picks, by("ev", "mean"))
ORDERS = (
    NOW,
    Order("いちばん高い期待値", now_picks, by("ev", "max")),
    Order("期待の利益の合計", now_picks, gain_total),
    Order("期待の利益 ÷ ばらつき", now_picks, gain_over_swing),
    Order("当たる確率の合計が高い順", now_picks, by("p", "sum")),
    Order("当たる確率の合計が低い順", now_picks, by("p", "sum", -1)),
    Order("2つの予想の低いほうの期待値", now_picks, lower_view),
    Order("2つの予想の食い違いが小さい順", now_picks, closeness),
    Order("オッズの断面が新しい順", now_picks, fact("古さ", -1)),
    Order("頭数が多い順", now_picks, fact("頭数")),
    Order("頭数が少ない順", now_picks, fact("頭数", -1)),
    Order("1番人気の支持が低い順", now_picks, fact("一番人気", -1)),
    Order("1番人気の支持が高い順", now_picks, fact("一番人気")),
    Order("予想と市場の違いが大きい順", now_picks, fact("違い")),
    Order("予想と市場の違いが小さい順", now_picks, fact("違い", -1)),
    Order("単勝と枠連の両方が出たレースから", now_picks, both_tickets),
    Order("いちばん高い単勝の期待値の順（買う組は今と同じ）", now_picks, fact("単勝の期待値")),
    Order("単勝だけ（期待値の順）", single_only, by("ev", "mean")),
    Order("枠連だけ（期待値の平均の順）", frames_only, by("ev", "mean")),
    Order("枠連だけ1点（期待値の順）", one_frame, by("ev", "mean")),
    Order("当たる確率3%以上の組だけ（期待値の平均の順）", at_least(0.03), by("ev", "mean")),
    Order("当たる確率5%以上の組だけ（期待値の平均の順）", at_least(0.05), by("ev", "mean")),
    Order("当たる確率10%以上の組だけ（期待値の平均の順）", at_least(0.10), by("ev", "mean")),
    Order("2つの予想の両方で線を超えた組だけ（期待値の平均の順）", both_agree, by("ev", "mean")),
    Order("枠連の見積もりを直す（直した期待値の平均の順）", fixed_picks, with_fixed(by("ev", "mean"))),
    Order("枠連の見積もりを直す（直した期待の利益の合計の順）", fixed_picks, with_fixed(gain_total)),
    Order("枠連の見積もりを直す（直した期待の利益 ÷ ばらつきの順）", fixed_picks, with_fixed(gain_over_swing)),
    Order("買う組は今と同じ（直した期待値の平均の順）", now_picks, with_fixed(by("ev", "mean"))),
)
