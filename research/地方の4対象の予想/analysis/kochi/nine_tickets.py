"""9項目のうち、買い方の3つ（購入点数・ワイドや馬連や枠連による安定・3連複や3連単の収益）を3期間で数える部品。

どの行も「同じ組み方を、人気順だけでしたら」を横に並べる（馬の選び方の効きと、券種や点数の効きを分けて見るため）。
"""

from __future__ import annotations

import few_horses
import here  # noqa: F401
import seen_periods
import shapes
import tally
from cases import Case
from tally import Form

AXIS, CHEAP, LIKELY, POPULAR = "1番人気", "割安順", "来そうな順", "人気順"
Row = tuple[str, Form, Form | None]


def market_pair(ticket: str, count: int = 6) -> Form:
    """軸を1番人気と2番人気に、相手を3番人気から ``count`` 頭にしたもの（決めた方式と同じ組み方）。"""
    def form(case: Case) -> list[tally.Line]:
        order = shapes.picked(POPULAR, case.view, count + 2)
        one, other, others = order[1], order[0], order[2:]
        combos = {"3連単": few_horses.either_first(one, other, others), "3連複": [(one, other, x) for x in others]}.get(ticket, [(one, other)])
        return [(ticket, shapes.pairs_of(ticket, case.view, combos), 100)]
    return form


def one_axis(ticket: str, count: int) -> Row:
    return f"1番人気 − 割安な順の{count}頭・{ticket}", shapes.axis_form(ticket, AXIS, CHEAP, count), shapes.axis_form(ticket, AXIS, POPULAR, count)


WHOLE, MARKET_WHOLE = shapes.two_form("3連単", LIKELY, 6), market_pair("3連単")


def cut_row(count: int, by: str) -> Row:
    return f"決めた方式の3連単24点を、{by}の順に{count}点", shapes.cut(WHOLE, count, by), shapes.cut(MARKET_WHOLE, count, by)


def points_rows() -> list[Row]:
    """購入点数。決めた方式の3連単を絞る・1頭軸の相手の頭数を変える。"""
    rows = [("決めた方式の3連単24点（全部）", WHOLE, MARKET_WHOLE), *[cut_row(count, by) for by in ("期待値", "確率") for count in (15, 10, 6, 3, 1)]]
    return rows + [one_axis(ticket, count) for ticket in ("ワイド", "馬連", "3連複", "3連単・軸1着") for count in (2, 3, 4, 5)]


def steady_rows() -> list[Row]:
    """ワイド・馬連・枠連（と単勝・複勝）。"""
    box = [(f"割安な順の{count}頭＋1番人気の箱・{ticket}", shapes.box_form(ticket, CHEAP, count, True), shapes.box_form(ticket, POPULAR, count + 1, False)) for ticket in ("ワイド", "馬連", "枠連") for count in (2, 3)]
    single = [(f"割安な順の{count}頭・{ticket}", shapes.single_form(ticket, CHEAP, count), shapes.single_form(ticket, POPULAR, count)) for ticket in ("単勝", "複勝") for count in (1, 2, 3)]
    pair = [(f"◎−○ の1組・{ticket}", shapes.pair_form(ticket), market_pair(ticket)) for ticket in ("ワイド", "馬連", "枠連")]
    return [*pair, *[one_axis(ticket, 3) for ticket in ("ワイド", "馬連", "枠連")], *box, *single]


def profit_rows() -> list[Row]:
    """3連複・3連単。"""
    likely = lambda ticket: shapes.axis_form(ticket, AXIS, LIKELY, 3)
    return [("決めた方式の3連単24点（◎○を軸に、来そうな順の6頭）", WHOLE, MARKET_WHOLE), ("◎○を軸に、来そうな順の6頭・3連複", shapes.two_form("3連複", LIKELY, 6), market_pair("3連複")),
            ("◎○を軸に、割安な順の次の2頭・3連単8点", shapes.two_form("3連単", CHEAP, 2), market_pair("3連単", 2)), one_axis("3連複", 3), one_axis("3連単・軸1着", 3), one_axis("3連単・マルチ", 3),
            ("1番人気 − 来そうな順の3頭・3連複", likely("3連複"), shapes.axis_form("3連複", AXIS, POPULAR, 3)), ("1番人気 − 来そうな順の3頭・3連単・軸1着", likely("3連単・軸1着"), shapes.axis_form("3連単・軸1着", AXIS, POPULAR, 3)),
            ("割安な順の3頭＋1番人気の箱・3連複4点", shapes.box_form("3連複", CHEAP, 3, True), shapes.box_form("3連複", POPULAR, 4, False)), ("割安な順の3頭＋1番人気の箱・3連単24点", shapes.box_form("3連単", CHEAP, 3, True), shapes.box_form("3連単", POPULAR, 4, False)),
            ("割安1位を軸に、1番人気と割安2・3位・3連複", shapes.add(lambda case: with_favorite(case, "3連複")), shapes.axis_form("3連複", "2番人気", POPULAR, 3)),
            ("割安1位を1着に、1番人気と割安2・3位・3連単6点", shapes.add(lambda case: with_favorite(case, "3連単・軸1着")), shapes.axis_form("3連単・軸1着", "2番人気", POPULAR, 3)),
            ("全部の組から期待値の順に10点・3連複", shapes.best_form("3連複", 10, "期待値"), None), ("全部の組から期待値の順に20点・3連単", shapes.best_form("3連単", 20, "期待値"), None)]


def with_favorite(case: Case, ticket: str) -> list[tally.Line]:
    """割安1位を軸に、1番人気と割安2・3位へ。"""
    order = few_horses.cheap_order(case.view)
    return [(ticket.split("・")[0], shapes.flow(ticket, order[0], [case.view.favorite, *order[1:3]], case.view), 100)]


HEAD = ["買い方", "点数", "作る", "選ぶ", "最後", "3期間の合計（95%の幅）", "上位5件を除く", "的中率", "最大連敗", "赤字の的中", "人気順で同じことをしたら（作る／選ぶ／最後｜合計）"]


def percents(found: dict[str, dict[str, float]]) -> str:
    return "／".join(f"{found[period]['回収率']:.0%}" for period in seen_periods.PERIODS) + f"｜{found['全部']['回収率']:.0%}"


def lines(table: list[Case], rows: list[Row]) -> list[list[str]]:
    out = []
    for name, form, market in rows:
        found = tally.by_period(tally.run(table, form))
        whole = found["全部"]
        same = percents(tally.by_period(tally.run(table, market))) if market else "－"
        out.append([name, f"{whole['点数']:.0f}", *[f"{found[period]['回収率']:.0%}" for period in seen_periods.PERIODS], f"{whole['回収率']:.0%}（{whole['下']:.0%}〜{whole['上']:.0%}）", f"{whole['5件除く']:.0%}", f"{whole['的中率']:.0%}", f"{whole['最大連敗']}", f"{whole['赤字の的中']:.0%}", same])
    return out
