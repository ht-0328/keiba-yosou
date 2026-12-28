"""南関東の1レースの判断（印・買い目・推奨度・理由）。買う時刻に見えている表だけを受け取る純粋な関数で、バックテストも本番もこれを使う。

入力
- horses: 1行1頭（horse_no・frame・p = 混ぜた勝つ確率・market = 締め切りの見立ての市場の確率・odds = 買う時刻の単勝・rank = 買う時刻の人気）
- options: 買う候補（ticket・a・b・p = 当たる確率・ev = 期待値）。単勝は pricing.py、枠連は frame_value.py が作る
- sold: そのレースで売られている券種。stale: オッズの断面が古すぎる（20 分超）か
決まり
- 枠連: 期待値 1.2 以上の組を、期待値の高い順に 5 点まで。単勝: 期待値がいちばん高い1頭を、1.10 以上なら買う。どちらか片方だけのレースもある。当たる確率 1% 未満の組は買わない。
- どちらも無いレースと、オッズが古いレースは見送る。レースの点（1 円あたりの期待の利益 = 期待値の平均 − 1）に線を置けば、買うレースをさらに絞れる（score_min）。
- 賭け金は1点ずつ同じ額（stake）。budget を決めたときは、その額を1点ずつ同じになるように割る（余りは期待値の高い順。入りきらない組は期待値の低い順に外す）。
- ◎ は、単勝を買うならその馬。枠連だけのレースは、買う枠の馬のうち勝つ確率がいちばん高い馬。買う枠には、必ず印の馬がいる。
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import setup

import base
import decision

LONG_ODDS = 20.0             # ☆（大穴）にする単勝オッズ
FADE = 0.80                  # 消: 1〜3番人気で、勝つ確率が市場の見立ての 0.80 倍以下
UNIT = 100


@dataclass(frozen=True)
class Rule:
    frame_ev: float = 1.20
    frame_points: int = 5
    single_ev: float = 1.10
    p_min: float = 0.01                       # 当たる確率がこれ未満の組は、単勝も枠連も買わない（形を比べたときから付けていた足切り）
    score_min: float = 0.0
    stake: int = 100                          # 1点の額（budget が 0 のとき）
    budget: int = 0                           # 1レースの額（0 なら1点の額で買う）
    grades: dict[str, float] = field(default_factory=dict)          # 推奨度 → レースの点の下限（高い順）


def options_for(options: pd.DataFrame, sold: Collection[str], rule: Rule) -> pd.DataFrame:
    """買う組（期待値の高い順）。"""
    table = options[options["ticket"].isin(list(sold)) & (options["p"] >= rule.p_min)].sort_values(["ev", "p"], ascending=False, kind="stable")
    frames = table[(table["ticket"] == "枠連") & (table["ev"] >= rule.frame_ev)].head(rule.frame_points)
    single = table[(table["ticket"] == "単勝") & (table["ev"] >= rule.single_ev)].head(1)
    good = pd.concat([frames, single]).sort_values(["ev", "p"], ascending=False, kind="stable").reset_index(drop=True)
    return good.head(rule.budget // UNIT) if rule.budget else good


def race_score(good: pd.DataFrame) -> float:
    """レースの点: 1 円あたりの期待の利益。"""
    return float(good["ev"].mean() - 1.0) if len(good) else 0.0


def stakes(good: pd.DataFrame, rule: Rule) -> np.ndarray:
    if not rule.budget:
        return np.full(len(good), rule.stake)
    units, count = rule.budget // UNIT, len(good)
    return (np.full(count, units // count) + (np.arange(count) < units % count)) * UNIT


def faces(horses: pd.DataFrame, bought: pd.DataFrame) -> list[int]:
    """買う組を代表する馬（枠なら、その枠で勝つ確率がいちばん高い馬。同じ枠どうしの組なら上位2頭）を、勝つ確率の高い順に。"""
    ranked = horses.sort_values("p", ascending=False)
    found: set[int] = set()
    for ticket, a, b in bought[["ticket", "a", "b"]].itertuples(index=False, name=None):
        if ticket in base.FRAME_TICKETS:
            for frame in {a, b}:
                found |= set(ranked.loc[ranked["frame"] == frame, "horse_no"].head(2 if a == b else 1).astype(int))
        else:
            found |= {int(no) for no in (a, b) if no}
    return [int(no) for no in ranked["horse_no"] if int(no) in found]


def marks_for(horses: pd.DataFrame, bought: pd.DataFrame) -> dict[int, str]:
    """印。買う組の馬から ◎○▲△△（単勝 20 倍以上の最初の1頭は ☆）、残りは 注。買わないときは勝つ確率の順。"""
    table = horses.set_index("horse_no")
    order = faces(horses, bought) if len(bought) else [int(no) for no in horses.sort_values("p", ascending=False)["horse_no"].head(4)]
    single = bought.loc[bought["ticket"] == "単勝", "a"].astype(int).tolist()          # 単勝を買うなら、その馬が ◎（勝つと見て買う馬と印をそろえる）
    order = single[:1] + [no for no in order if no not in single[:1]]
    marks, plain = {order[0]: "◎"}, iter(["○", "▲", "△", "△"])
    for no in order[1:]:
        long_shot = table.loc[no, "odds"] >= LONG_ODDS and "☆" not in marks.values()
        marks[no] = "☆" if long_shot else next(plain, "注")
    frames = {frame for ticket, a, b in bought[["ticket", "a", "b"]].itertuples(index=False, name=None) if ticket in base.FRAME_TICKETS for frame in (a, b)}
    fade = horses[(horses["rank"] <= 3) & (horses["p"] <= FADE * horses["market"]) & ~horses["horse_no"].isin(list(marks)) & ~horses["frame"].isin(frames)]
    return marks | {int(no): "消" for no in fade["horse_no"]}


def skip(race_id: str, horses: pd.DataFrame, options: pd.DataFrame, reason: str) -> decision.Decision:
    return decision.Decision(race_id, setup.TARGET, marks_for(horses, options.head(0)), [], decision.SKIP, "見送り", [reason])


def best_of(options: pd.DataFrame, ticket: str) -> str:
    values = options.loc[options["ticket"] == ticket, "ev"]
    return f"{ticket} {values.max():.2f}" if len(values) else f"{ticket}は発売が無いか予想できない"


def decide(race_id: str, horses: pd.DataFrame, options: pd.DataFrame, sold: Collection[str], rule: Rule, stale: bool = False) -> decision.Decision:
    if stale:
        return skip(race_id, horses, options, "オッズが古い（発表が 20 分より前で止まっている）")
    good = options_for(options, sold, rule)
    score = race_score(good)
    if good.empty:
        options = options[options["p"] >= rule.p_min]
        return skip(race_id, horses, options, f"期待値が線に届く組が無い（いちばん高い組: {best_of(options, '枠連')}・{best_of(options, '単勝')}。線は枠連 {rule.frame_ev:.2f}・単勝 {rule.single_ev:.2f}）")
    if score < rule.score_min:
        return skip(race_id, horses, options, f"期待の利益が線に届かない（{score:+.3f}・線 {rule.score_min:+.3f}）")
    bets = [(ticket, int(a), int(b), 0, int(stake)) for (ticket, a, b), stake in zip(good[["ticket", "a", "b"]].itertuples(index=False, name=None), stakes(good, rule))]
    grade = next((name for name, least in rule.grades.items() if score >= least), "D")
    reasons = [f"期待の利益は 1 円あたり {score:+.3f}（{len(good)} 点）"]
    for ticket, a, b, p, ev in good[["ticket", "a", "b", "p", "ev"]].itertuples(index=False, name=None):
        reasons.append(f"{ticket} {f'{int(a)}-{int(b)}' if b else int(a)}: 当たる確率 {p:.1%}・期待値 {ev:.2f}")
    return decision.Decision(race_id, setup.TARGET, marks_for(horses, good), bets, decision.NORMAL, grade, reasons)
