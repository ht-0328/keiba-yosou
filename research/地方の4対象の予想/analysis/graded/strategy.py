"""交流重賞の印と買い目を決める純粋な関数（バックテストも本番も同じこれを使う）。全レースで必ず買い目を出す。

形: **複勝を1点**。複勝の確率が 50% 以上の馬の中で、期待値（確率 × 複勝の下限オッズ）がいちばん高い馬を買う。◎ はその馬。
- 確率は、買う時刻の単勝オッズから見た市場の確率だけで作る。専用の予想を足しても、選ぶ期間で市場だけの形を超えなかったので、買う馬の決定には使わない。
- 専用の予想（オッズを見ない）は、注・消 の印と、オッズが届かないときの代わりの買い目に使う。
代替の買い目（kind = 代替。別に数える）:
  1. 確率 50% 以上の馬がいない → 複勝の確率がいちばん高い馬の複勝。
  2. オッズが無い・20 分より古い → 専用の予想で複勝の確率がいちばん高い馬の複勝（オッズは作らない）。
  3. 複勝の発売が無い → 勝つ確率がいちばん高い馬の単勝。
推奨度は「当たりやすさ」だけを表す: A = 確率 80% 以上・B = 65% 以上・C = それより下・D = 代替の買い目。どの推奨度でも、期待値が 100% を超えるという意味ではない。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

for folder in (Path(__file__).resolve().parents[1], Path(__file__).resolve().parent):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import base  # noqa: E402
import decision  # noqa: E402
from g_card import Card, runners  # noqa: E402

LINE = 0.50                                  # 複勝の確率の線
GRADES = ((0.80, "A"), (0.65, "B"), (0.0, "C"))
FALLBACK_GRADE = "D"
PARTNERS = ("○", "▲", "△", "△")
DANGER_POP, DANGER_OWN = 4, 5                # 消: この人気以内の地方馬で、専用の予想がこの順位以下
WATCH_POP, WATCH_OWN = 4, 4                  # 注: この人気以下で、専用の予想がこの順位以内
LONG_POP = 6                                 # ☆: この人気以下でいちばん売れている馬


class NoTicket(ValueError):
    """有効な買い目を作れない（中止・出走馬の表の欠け・発売の情報の欠け）。理由は文に入れる。"""


def choose(table: pd.DataFrame, usable: bool, sold: tuple[str, ...]) -> tuple[str, pd.Series, str, str]:
    """買う券種と馬、通常か代替か、代替の理由。"""
    if "複勝" not in sold:
        return "単勝", table.loc[table["m"].idxmax()], decision.FALLBACK, "複勝の発売が無いので、勝つ確率がいちばん高い馬の単勝にした"
    best = table.loc[table["place"].idxmax()]
    if not usable:
        return "複勝", best, decision.FALLBACK, "買う時刻のオッズが無いか古いので、オッズを見ない専用の予想で選んだ"
    sure = table[table["place"] >= LINE]
    if sure.empty:
        return "複勝", best, decision.FALLBACK, f"複勝の確率が {LINE:.0%} 以上の馬がいないので、確率がいちばん高い馬にした"
    return "複勝", sure.loc[sure["value"].idxmax()], decision.NORMAL, ""


def marks_of(table: pd.DataFrame, head: int, usable: bool) -> dict[int, str]:
    """◎ = 買う馬、消 = 危ない人気の地方馬、○▲△△ = 複勝の確率の順、注 = 専用の予想が高く見る馬、☆ = 人気薄の1番手。"""
    marks = {head: "◎"}
    rest = table[table["horse_no"] != head].sort_values(["place", "horse_no"], ascending=[False, True])
    if usable:
        danger = rest[(rest["pop"] <= DANGER_POP) & ~rest["is_jra"].astype(bool) & (rest["own_rank"] >= DANGER_OWN)]
        marks.update({int(number): "消" for number in danger["horse_no"]})
    alive = [int(number) for number in rest["horse_no"] if int(number) not in marks]
    marks.update(dict(zip(alive[: len(PARTNERS)], PARTNERS)))
    if not usable:
        return marks
    left = rest[~rest["horse_no"].isin(marks)]
    watch = left[(left["pop"] >= WATCH_POP) & (left["own_rank"] <= WATCH_OWN)].sort_values("own_rank").head(1)
    marks.update({int(number): "注" for number in watch["horse_no"]})
    long = left[(left["pop"] >= LONG_POP) & ~left["horse_no"].isin(marks)].sort_values("pop").head(1)
    marks.update({int(number): "☆" for number in long["horse_no"]})
    return marks


def reasons_of(ticket: str, pick: pd.Series, usable: bool, why: str) -> list[str]:
    chance = pick["place"] if ticket == "複勝" else pick["m"]
    out = [why] if why else []
    out.append(f"{ticket} {int(pick['horse_no'])}番: 当たる確率の見込み {chance:.0%}・専用の予想では {int(pick['own_rank'])} 番手")
    if not usable:
        return out + ["オッズが無いので、期待値は出せない"]
    value = pick["value"] if ticket == "複勝" else pick["m"] * pick["win"]
    text = f"期待値 {value:.2f}（100 円あたり {value * 100:.0f} 円の見込み）"
    return out + [text + ("。1.00 に届かないので、長く続けると減る見込み" if value < 1 else "")]


def decide(card: Card, stake: int = 100) -> decision.Decision:
    """買う時刻に見えている表から、印・買い目・推奨度・理由を決める。出走馬の表が無いときだけ、理由を付けて止まる。"""
    if len(card.horses) < 2 or not {"単勝", "複勝"} & set(card.sold):
        raise NoTicket(f"{card.race_id}: 出走馬の表か発売の情報が無いので、有効な買い目を作れない")
    table, usable = runners(card)
    if not usable and card.horses["p_own"].isna().all():
        raise NoTicket(f"{card.race_id}: オッズも専用の予想も無いので、有効な買い目を作れない")
    ticket, pick, kind, why = choose(table, usable, card.sold)
    head = int(pick["horse_no"])
    chance = pick["place"] if ticket == "複勝" else pick["m"]
    grade = FALLBACK_GRADE if kind == decision.FALLBACK else next(name for line, name in GRADES if chance >= line)
    return decision.Decision(card.race_id, base.GRADED, marks_of(table, head, usable), [(ticket, head, 0, 0, stake)], kind, grade, reasons_of(ticket, pick, usable, why))
