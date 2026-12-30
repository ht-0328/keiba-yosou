"""ばんえいの1レースの判断（印・買い目・推奨度・理由）。バックテストも本番も、この ``decide`` だけを使う（ファイルや時計を読まない）。

渡すもの:
- ``horses`` … 買う時刻に売っていた馬の表（horse_no・waku・win〔単勝〕・p〔勝つ確率〕・m〔締め切りの単勝の割合の見込み〕・s1〜s3・n21〜n33〔隣どうしの上乗せ〕）。オッズを使わない形では win が欠けていてもよい。
- ``table`` … candidates.py が作った全部の組の表（ticket・a・b・c・p・ev）。
決め方の順: 消（危険な人気馬）→ 印の候補（◎○▲△☆注。勝つ確率の順）→ 印の馬だけの組から、期待値の線を超えたものを買う → 無ければ見送り（理由を書く）。
買うレースでは、買い目を決めたあとで、買う馬が ◎ になるように印を付け替える（印の付く馬の顔ぶれと、買い目は変えない）。
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import base
import decision

MIN_RUNNERS = 5


@dataclass(frozen=True)
class Plan:
    """買い方の線（「作る」で決めた値）。"""

    #: 券種 → (当たる確率の下限, 期待値の下限, 1レースの点数の上限)
    tickets: dict[str, tuple[float, float, int]] = field(default_factory=lambda: {"単勝": (0.05, 1.25, 1), "馬連": (0.05, 1.30, 3), "3連複": (0.03, 1.55, 5)})
    one_kind: bool = False                # レースごとに、いちばん見込みの良い1つの券種だけを買う
    danger_rank: int = 3                  # 消の候補にする人気（買う時刻の単勝の順。オッズが無ければ見込みの順）
    danger_value: float = 0.60            # 消にする割安さ（単勝の期待値）の上限
    longshot_odds: float = 10.0           # ☆ の馬の見込みの単勝の下限
    strong: tuple[float, float] = (0.20, 0.10)   # 推奨度 A・B の線（買い目のどれかが当たる見込み。当たりやすさだけを表し、回収率の高さは表さない）


PLAN = Plan()
UNIT = 100


def win_value(horses: pd.DataFrame) -> np.ndarray:
    """単勝の期待値（勝つ確率 × 払戻率 0.8 ÷ 締め切りの割合の見込み）。"""
    return (horses["p"] * 0.8 / horses["m"]).to_numpy(dtype=float)


def place_rate(horses: pd.DataFrame) -> np.ndarray:
    """3着以内に入る確率。"""
    import stage2

    order = stage2.order_of(horses)
    return order.sum(axis=(1, 2)) + order.sum(axis=(0, 2)) + order.sum(axis=(0, 1))


def dangers(horses: pd.DataFrame, plan: Plan = PLAN) -> list[int]:
    """消: 人気上位なのに、割安さが線より低い馬（独自予想が、世間の見込みよりずっと低い）。◎ が残るように、全部の人気馬は消さない（多くて2頭）。"""
    rank = (horses["win"].rank(method="first") if horses["win"].notna().all() else (-horses["m"]).rank(method="first")).to_numpy()
    value, numbers = win_value(horses), horses["horse_no"].to_numpy(dtype=int)
    found = [at for at in np.argsort(value, kind="stable") if rank[at] <= plan.danger_rank and value[at] < plan.danger_value]
    return [int(numbers[at]) for at in found[:2]]


def marks_of(horses: pd.DataFrame, plan: Plan = PLAN) -> dict[int, str]:
    """買い目を決める前の印（見送りのレースは、これをそのまま出す）。◎○▲ は消でない馬の勝つ確率の順、△ は残りの3着以内の確率の順に3頭、☆ は残りの大穴でいちばん割安な馬、注 はその次に割安な馬。"""
    numbers = horses["horse_no"].to_numpy(dtype=int)
    marks = {number: "消" for number in dangers(horses, plan)}
    p, top3, value = dict(zip(numbers, horses["p"])), dict(zip(numbers, place_rate(horses))), dict(zip(numbers, win_value(horses)))
    rest = [int(number) for number in sorted(numbers, key=lambda number: -p[number]) if number not in marks]
    marks |= dict(zip(rest[:3], "◎○▲"))
    rest = sorted(rest[3:], key=lambda number: -top3[number])
    marks |= {number: "△" for number in rest[:3]}
    rest = sorted(rest[3:], key=lambda number: -value[number])
    odds = dict(zip(numbers, 0.8 / horses["m"]))
    star = next((number for number in rest if odds[number] >= plan.longshot_odds), None)
    if star is not None:
        marks[star] = "☆"
        rest.remove(star)
    if rest and value[rest[0]] >= 1.0:
        marks[rest[0]] = "注"
    return marks


def usable(table: pd.DataFrame, marks: dict[int, str], frames: dict[int, int], plan: Plan) -> pd.DataFrame:
    """印の馬（枠連は印の馬がいる枠）だけの組で、券種ごとの線を超えたもの。"""
    good = {number for number, mark in marks.items() if mark != "消"}
    good_frames = {frames[number] for number in good}
    parts = []
    for ticket, (floor, line, most) in plan.tickets.items():
        part = table[(table["ticket"] == ticket) & (table["p"] >= floor) & (table["ev"] >= line)]
        allowed = good_frames if ticket in base.FRAME_TICKETS else good
        inside = np.ones(len(part), dtype=bool)
        for name in ("a", "b", "c")[:base.SIZE[ticket]]:
            inside &= part[name].isin(allowed).to_numpy()
        parts.append(part[inside].sort_values(["ev", "a", "b", "c"], ascending=[False, True, True, True], kind="stable").head(most))
    return pd.concat(parts, ignore_index=True)


def one_kind(bets: pd.DataFrame) -> pd.DataFrame:
    """当たる確率で重みを付けた期待値の平均が、いちばん高い券種だけを残す。"""
    score = (bets["p"] * bets["ev"]).groupby(bets["ticket"]).sum() / bets["p"].groupby(bets["ticket"]).sum()
    return bets[bets["ticket"] == score.sort_values(kind="stable").index[-1]]


def allocate(bets: pd.DataFrame, budget: int | None) -> list[int]:
    """1点ごとの金額。予算が無ければ1点 100 円。予算があれば、点数で割った 100 円単位と、余りを当たりやすい順に。買い切れない点は 0。"""
    if budget is None:
        return [UNIT] * len(bets)
    units, order = budget // UNIT, np.argsort(-bets["p"].to_numpy(), kind="stable")
    if units < len(bets):
        order = np.argsort(-bets["ev"].to_numpy(), kind="stable")
    each, extra = divmod(units, len(bets))
    money = np.full(len(bets), each * UNIT)
    money[order[:extra]] += UNIT
    return [int(value) for value in money]


def axis_of(rows: list[tuple[str, int, int, int, int]], marks: dict[int, str], p: dict[int, float], frames: dict[int, int]) -> int:
    """買い目の軸の馬: 単勝を買う馬。単勝を買わないレースは、買い目にいちばん多く入る馬（同じなら勝つ確率の高いほう）。"""
    wins = [a for ticket, a, *_ in rows if ticket == "単勝"]
    if wins:
        return max(wins, key=lambda number: p[number])
    good, seen = [number for number, mark in marks.items() if mark != "消"], Counter()
    for ticket, *used, _ in rows:
        seen.update(number for number in good if (frames[number] if ticket in base.FRAME_TICKETS else number) in used)
    return max(seen, key=lambda number: (seen[number], p[number]))


def axis_first(marks: dict[int, str], axis: int, p: dict[int, float]) -> dict[int, str]:
    """軸の馬を ◎ にした印。残りの ◎○▲△ だった馬は、勝つ確率の順に ○▲△… を受け取る。☆・注・消 は動かさない（軸の馬が ☆・注 なら、その印は無くなる）。"""
    if marks[axis] == "◎":
        return marks
    fixed = {number: mark for number, mark in marks.items() if mark in "☆注消" and number != axis}
    rest = sorted((number for number in marks if number != axis and number not in fixed), key=lambda number: -p[number])
    new = fixed | {axis: "◎"} | {number: "○▲"[at] if at < 2 else "△" for at, number in enumerate(rest)}
    return dict(sorted(new.items(), key=lambda item: decision.MARKS.index(item[1])))


def axis_reason(rows: list[tuple[str, int, int, int, int]], marks: dict[int, str], axis: int, p: dict[int, float]) -> str:
    """買う馬（決めた方式の ◎）がどういう馬かの1行。勝つ見込みがいちばん高い馬が別にいるときは、その馬も書く。印の名前は書かない（通知の印は、勝つ確率の順に付け直す）。"""
    role = "単勝を買う馬" if any(ticket == "単勝" for ticket, *_ in rows) else "買い目の軸の馬"
    best = max(p, key=lambda number: p[number])
    if best == axis:
        return f"{axis}番は{role}で、勝つ見込みもいちばん高い（{p[axis]:.0%}）"
    note = "。売れすぎていて割に合わないので買わない" if marks.get(best) == "消" else ""
    return f"{axis}番は{role}（勝つ見込み {p[axis]:.0%}）。勝つ見込みがいちばん高い馬は {best}番（{p[best]:.0%}{note}）"


def value_text(bets: pd.DataFrame) -> str:
    """期待値の幅。1点だけのときや、端が同じ値のときは1つだけ書く。"""
    low, high = f"{bets['ev'].min():.2f}", f"{bets['ev'].max():.2f}"
    return low if low == high else f"{low}〜{high}"


def skip(race_id: str, marks: dict[int, str], reason: str) -> decision.Decision:
    return decision.Decision(race_id, base.BANEI, marks, [], decision.SKIP, "－", [reason])


def decide(race_id: str, horses: pd.DataFrame, table: pd.DataFrame, sold: Collection[str], plan: Plan = PLAN, budget: int | None = None, stale: bool = False) -> decision.Decision:
    """印と買い目。``stale`` は、買う時刻のオッズが古いか無いとき（印は、オッズを使わない形の馬の表で付け、買い目は見送る）。"""
    marks = marks_of(horses, plan)
    if len(horses) < MIN_RUNNERS:
        return skip(race_id, marks, f"走る馬が {len(horses)} 頭で、組の確率を確かめていない頭数")
    if stale:
        return skip(race_id, marks, f"オッズが古いか無い（いちばん新しい発表が、買う時刻より {base.STALE_MINUTES} 分以上前）")
    frames = dict(zip(horses["horse_no"].astype(int), horses["waku"].astype(int)))
    table = table[table["ticket"].isin(list(sold))]
    bets = usable(table, marks, frames, plan)
    if bets.empty:
        watched = table[table["ticket"].isin(list(plan.tickets))]
        watched = watched[watched["p"] >= watched["ticket"].map({ticket: line[0] for ticket, line in plan.tickets.items()})]
        if watched.empty:
            return skip(race_id, marks, "当たる確率の下限を満たす組が無い（力の差が小さい）")
        lines = watched["ticket"].map({ticket: line[1] for ticket, line in plan.tickets.items()})
        best = watched.loc[(watched["ev"] / lines).idxmax()]          # 自分の券種の線に、いちばん近い組
        names = "－".join(str(int(best[name])) for name in ("a", "b", "c") if best[name])
        if best["ev"] >= plan.tickets[best["ticket"]][1]:
            return skip(race_id, marks, f"線を超える組は、消の馬か印の無い馬が入る組だけ（{best['ticket']} {names} の期待値 {best['ev']:.2f}）")
        return skip(race_id, marks, f"割安な組が無い（いちばん線に近い組は {best['ticket']} {names} の期待値 {best['ev']:.2f}。買う線は {plan.tickets[best['ticket']][1]:.2f}）")
    if plan.one_kind:
        bets = one_kind(bets).reset_index(drop=True)
    money = allocate(bets, budget)
    chance = min(float(bets["p"].sum()), 1.0)
    confidence = "A" if chance >= plan.strong[0] else "B" if chance >= plan.strong[1] else "C"
    rows = [(row.ticket, int(row.a), int(row.b), int(row.c), stake) for row, stake in zip(bets.itertuples(), money) if stake]
    p = dict(zip(horses["horse_no"].astype(int), horses["p"].astype(float)))
    axis = axis_of(rows, marks, p, frames)
    marks = axis_first(marks, axis, p)
    reasons = [f"{'・'.join(dict.fromkeys(bets['ticket']))}の期待値 {value_text(bets)}・どれかが当たる見込み {chance:.0%}", axis_reason(rows, marks, axis, p)]
    return decision.Decision(race_id, base.BANEI, marks, rows, decision.NORMAL, confidence, reasons)
