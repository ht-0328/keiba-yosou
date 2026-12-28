"""9項目のうち「堅い決着と荒れる決着の判別」を3期間で数える部品。

- 前もって分かるか: 買う時刻の見込みの払戻（予想の並びの確率で平均した、3連単の見積もりのオッズの対数）で3つに分け、実際の払戻を見る。比べる相手は、1番人気の売れ方だけで分けたとき。
- 形を切り替えて得か: 区分ごとに、軸の置き方の違う買い方の回収率を並べる。
- 軸2頭がそろう見込み（決めた方式の推奨度の元）で分けたときも同じ表にする。
"""

from __future__ import annotations

from collections.abc import Callable

import few_horses
import here  # noqa: F401
import nine_axis
import nine_tickets
import numpy as np
import pandas as pd
import plans
import shapes
import strategy
import tally
from cases import Case
from race_view import RaceView

FIRM, WILD = 300.0, 1000.0          # 堅い＝3連単が300倍未満、荒れ＝1,000倍以上
LEVELS = ("堅め", "ふつう", "荒れ気味")


def expected_log(view: RaceView) -> float:
    order, price = view.order, view.price("3連単")
    seen = order > 0
    return float((order[seen] * np.log(np.clip(price[seen], 1, None))).sum())


def race_rows(table: list[Case]) -> pd.DataFrame:
    """1レース1行（見込みの払戻・1番人気の売れ方・軸2頭の見込み・実際の払戻・1番人気が3着以内か）。"""
    rows = [{"race_id": case.view.race_id, "period": case.period, "date": case.date, "見込みの払戻": expected_log(case.view), "1番人気の売れ方": -case.view.share.max(), "軸2頭の見込み": plans.pair_chance(case.view),
             "払戻": case.paid["3連単"].max(), "1番人気が3着内": nine_axis.placed(case, case.view.favorite), "1番人気の市場": nine_axis.market_marginals(case)[1][case.view.favorite],
             "割安1位が3着内": nine_axis.placed(case, few_horses.cheap_order(case.view)[0]), "割安1位の市場": nine_axis.market_marginals(case)[1][few_horses.cheap_order(case.view)[0]]} for case in table]
    return pd.DataFrame(rows).set_index("race_id")


def leveled(rows: pd.DataFrame, by: str) -> pd.Series:
    """「作る」の3等分点で、3つに分ける。"""
    edges = rows.loc[rows["period"] == "作る", by].quantile([1 / 3, 2 / 3]).to_numpy()
    return pd.Series(np.array(LEVELS)[np.digitize(rows[by], edges)], index=rows.index)


def graded(rows: pd.DataFrame) -> pd.Series:
    low, high = strategy.GRADE_EDGES
    chance = rows["軸2頭の見込み"]
    return pd.Series(np.where(chance >= high, "A（そろいやすい）", np.where(chance >= low, "B", "C（そろいにくい）")), index=rows.index)


def told(rows: pd.DataFrame) -> tuple[list[list[str]], list[str]]:
    """前もって分けたとき、実際の決着がどれだけ違ったか。"""
    lines = []
    for by in ("見込みの払戻", "1番人気の売れ方"):
        level = leveled(rows, by)
        for name in LEVELS:
            for scope, part in nine_axis.scoped(rows[level == name]):
                lines.append([f"{'予想と市場の並び' if by == '見込みの払戻' else '1番人気の売れ方だけ'}で「{name}」", scope, f"{len(part)}", f"{(part['払戻'] < FIRM).mean():.0%}", f"{(part['払戻'] >= WILD).mean():.0%}", f"{part['払戻'].median() * 100:,.0f}", f"{part['1番人気が3着内'].mean():.0%}（{part['1番人気の市場'].mean():.0%}）"])
    return lines, ["前もっての分け方", "期間", "レース", "堅い決着（3連単300倍未満）", "荒れた決着（1,000倍以上）", "3連単の払戻の中央（円）", "1番人気の3着以内率（市場の見込み）"]


def relation(rows: pd.DataFrame) -> list[str]:
    """見込みと実際の払戻の、順位の相関。"""
    return [f"- {by}（{'買う時刻の予想と市場から' if by == '見込みの払戻' else '比べる相手: 市場だけ'}）: " + "・".join(f"{scope} {part[by].corr(part['払戻'], method='spearman'):+.2f}" for scope, part in nine_axis.scoped(rows)) for by in ("見込みの払戻", "1番人気の売れ方")]


def outside(ticket: str) -> tally.Form:
    """割安1位を軸に、1番人気を入れず、割安2〜4位へ。"""
    def form(case: Case) -> list[tally.Line]:
        order = few_horses.cheap_order(case.view)
        return [(ticket.split("・")[0], shapes.flow(ticket, order[0], order[1:4], case.view), 100)]
    return form


FORMS: dict[str, tally.Form] = {
    "決めた方式の3連単24点": plans.ALL24, "ワイド ◎−○": shapes.pair_form("ワイド"),
    **{f"1番人気を軸に割安3頭・{ticket}": shapes.axis_form(ticket, "1番人気", "割安順", 3) for ticket in ("ワイド", "馬連", "3連複", "3連単・軸1着")},
    **{f"割安1位を軸に割安2〜4位（1番人気なし）・{ticket}": outside(ticket) for ticket in ("ワイド", "馬連", "3連複", "3連単・軸1着")},
    "割安な順の2頭・単勝": shapes.single_form("単勝", "割安順", 2), "割安な順の2頭・複勝": shapes.single_form("複勝", "割安順", 2),
    "人気順で: 1番人気−2〜4番人気・ワイド": shapes.axis_form("ワイド", "1番人気", "人気順", 3), "人気順で: 1番人気−2〜4番人気・3連複": shapes.axis_form("3連複", "1番人気", "人気順", 3)}


def split(table: list[Case], level: pd.Series, names: tuple[str, ...]) -> tuple[list[list[str]], list[str]]:
    """区分ごとの回収率（作る／選ぶ／最後｜合計）。"""
    lines = []
    for title, form in FORMS.items():
        done = tally.run(table, form).set_index("race_id")
        cells = []
        for name in names:
            part = done[level.loc[done.index] == name]
            rate: Callable[[pd.DataFrame], str] = lambda some: f"{some['back'].sum() / some['stake'].sum():.0%}" if some["stake"].sum() else "－"
            cells.append("／".join(rate(some) for scope, some in nine_axis.scoped(part)[:3]) + f"｜{rate(part)}")
        lines.append([title, *cells])
    return lines, ["買い方", *names]


def by_grade(rows: pd.DataFrame) -> tuple[list[list[str]], list[str]]:
    """軸2頭がそろう見込みの区分ごとの、1番人気と割安1位の3着以内率。"""
    level, lines = graded(rows), []
    for name in ("A（そろいやすい）", "B", "C（そろいにくい）"):
        for scope, part in nine_axis.scoped(rows[level == name]):
            lines.append([name, scope, f"{len(part)}", f"{part['1番人気が3着内'].mean():.0%}（{part['1番人気の市場'].mean():.0%}）", f"{part['割安1位が3着内'].mean():.0%}（{part['割安1位の市場'].mean():.0%}）", f"{(part['1番人気が3着内'] & part['割安1位が3着内']).mean():.0%}"])
    return lines, ["軸2頭がそろう見込み", "期間", "レース", "1番人気の3着以内率（市場の見込み）", "割安1位の3着以内率（市場の見込み）", "2頭とも3着以内"]


def switched(edges: tuple[float, ...] = (0.035, 0.04, 0.045, 0.05, 0.06), minutes: tuple[int, ...] = (14, 12, 20, 30)) -> tuple[list[list[str]], list[str]]:
    """軸2頭がそろう見込みが低いレースで、1番人気を軸にした形と、1番人気を買わない形を比べる。1点は同じ円（ワイド・馬連・3連複 100 円と、3連単2点）。"""
    lines, other = [], plans.no_favorite(100, 100, 100, 100, 2)
    for before in minutes:
        table = tally.load(before)
        chance = np.array([plans.pair_chance(case.view) for case in table])
        with_it, without = tally.run(table, plans.HALF), tally.run(table, other)
        for edge in edges:
            low = chance < edge
            gap = (without["back"] / without["stake"].clip(1) - with_it["back"] / with_it["stake"].clip(1))[low]
            lines.append([f"{before}分前", f"{edge:.1%} 未満", f"{low.sum()}", nine_tickets.percents(tally.by_period(with_it[low])), nine_tickets.percents(tally.by_period(without[low])), f"{gap.mean() * 100:+.0f} ± {1.96 * gap.std() / np.sqrt(low.sum()) * 100:.0f} ポイント"])
    return lines, ["買う時刻", "軸2頭がそろう見込み", "レース", "1番人気を軸に割安3頭へ", "割安1位を軸に割安2〜4位へ（1番人気なし）", "差（1レースの回収率の平均と95%の幅）"]
