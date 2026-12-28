"""9項目のうち、馬の選び方の4つ（本命馬・穴馬・軸が馬券圏外・相手選び）を3期間で数える部品。どれも「人気順で同じことをしたら」を並べる。

締め切りの市場の見込み = 3連単の確定オッズの逆数の割合から出した、その馬の勝つ確率と3着以内の確率（比べる相手として使うだけ）。
"""

from __future__ import annotations

from collections.abc import Callable

import cases as case_table
import few_horses
import forms
import here  # noqa: F401
import numpy as np
import pandas as pd
import seen_periods
from cases import Case

LONGSHOT = 10.0          # 穴馬 = 買う時刻の単勝が10倍以上
SCOPES = (*seen_periods.PERIODS, "全部")


def pair(case: Case) -> tuple[int, int, list[int]]:
    """決めた方式の ◎・○ と、相手の並び（2・3着に来る確率の順）。"""
    view = case.view
    cheap, favorite = forms.cheapest(view, 2, min(9, len(view.numbers))), view.favorite
    return cheap, favorite, forms.partners(view, (cheap, favorite))


def by_rank(case: Case) -> list[int]:
    return [int(at) for at in np.argsort(case.view.rank, kind="stable")]


def market_marginals(case: Case) -> tuple[np.ndarray, np.ndarray]:
    share = case_table.close_chance(case, "3連単")
    return share.sum(axis=(1, 2)), share.sum(axis=(1, 2)) + share.sum(axis=(0, 2)) + share.sum(axis=(0, 1))


def horse_rows(table: list[Case]) -> pd.DataFrame:
    """1頭1行（選び方ごとの印つき）。返還になった馬は入れない。"""
    rows = []
    for case in table:
        view = case.view
        win, place = market_marginals(case)
        cheap, favorite, others = pair(case)
        ranked, values = by_rank(case), few_horses.cheap_order(view)
        roles = {"◎（割安1位）": [cheap], "○（1番人気）": [favorite], "予想の1位": [int(np.argmax(view.p1))], "2番人気": [ranked[1]], "割安2位": values[1:2], "割安3位": values[2:3],
                 "2〜9番人気の全部": [at for at in ranked[1:9]], "相手6頭（来そうな順）": others[:6], "3〜8番人気": ranked[2:8], "◎○と相手6頭": [cheap, favorite, *others[:6]], "1〜8番人気": ranked[:8]}
        for role, spots in roles.items():
            rows += [{"race_id": view.race_id, "period": case.period, "役": role, "人気": view.rank[at], "オッズ": view.win[at], "勝ち": case.paid["単勝"][at] > 0, "3着内": placed(case, at),
                      "市場の勝ち": win[at], "市場の3着内": place[at], "予想の勝ち": view.p1[at], "予想の3着内": view.top3[at], "単勝": case.paid["単勝"][at], "複勝": case.paid["複勝"][at]} for at in spots if not case.gone[at]]
    return pd.DataFrame(rows)


def placed(case: Case, at: int) -> bool:
    paid = case.paid["3連単"]
    return bool((paid[at] > 0).any() or (paid[:, at] > 0).any() or (paid[:, :, at] > 0).any())


def spread(values: np.ndarray) -> float:
    return float(1.96 * values.std() / np.sqrt(max(len(values), 1)))


def scoped(rows: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    return [(scope, rows if scope == "全部" else rows[rows["period"] == scope]) for scope in SCOPES]


def horse_line(part: pd.DataFrame) -> list[str]:
    """頭数・勝率（市場の見込み）・3着以内率（市場の見込み）・比・単勝と複勝の回収率。"""
    if part.empty:
        return ["0", *["－"] * 6]
    ratio = part["3着内"].sum() / max(part["市場の3着内"].sum(), 1e-9)
    return [f"{len(part):,}", f"{part['勝ち'].mean():.1%}（{part['市場の勝ち'].mean():.1%}）", f"{part['3着内'].mean():.1%}（{part['市場の3着内'].mean():.1%}）", f"{part['勝ち'].sum() / max(part['市場の勝ち'].sum(), 1e-9):.2f}・{ratio:.2f}",
            f"{part['単勝'].mean():.0%}±{spread(part['単勝'].to_numpy()):.0%}", f"{part['複勝'].mean():.0%}±{spread(part['複勝'].to_numpy()):.0%}", f"{part['オッズ'].median():.1f}"]


HORSE_HEAD = ["選び方", "期間", "頭数", "勝率（市場の見込み）", "3着以内率（市場の見込み）", "見込みとの比 勝ち・3着内", "単勝の回収率", "複勝の回収率", "単勝オッズの中央"]


def main_table(rows: pd.DataFrame) -> list[list[str]]:
    names = ("◎（割安1位）", "○（1番人気）", "予想の1位", "2番人気", "割安2位", "割安3位", "2〜9番人気の全部")
    return [[name, scope, *horse_line(part)] for name in names for scope, part in scoped(rows[rows["役"] == name])]


def longshot_table(rows: pd.DataFrame) -> list[list[str]]:
    """穴馬（単勝10倍以上）だけを取り出した同じ表。"""
    names = ("◎（割安1位）", "割安2位", "割安3位", "相手6頭（来そうな順）", "3〜8番人気", "2〜9番人気の全部")
    some = rows[rows["オッズ"] >= LONGSHOT]
    return [[f"{name}のうち10倍以上", scope, *horse_line(part)] for name in names for scope, part in scoped(some[some["役"] == name])]


def longshot_caught(table: list[Case]) -> list[list[str]]:
    """3着以内に来た穴馬のうち、選んだ馬の中に入っていた割合。"""
    found = []
    for case in table:
        if case.finish is None:
            continue
        cheap, favorite, others = pair(case)
        came = [at for at in case.finish if case.view.win[at] >= LONGSHOT]
        ranked = by_rank(case)
        groups = {"◎○と相手6頭": [cheap, favorite, *others[:6]], "1〜8番人気": ranked[:8], "◎だけ": [cheap], "2番人気だけ": ranked[1:2], "割安3頭": few_horses.cheap_order(case.view)[:3], "2〜4番人気": ranked[1:4]}
        found.append({"period": case.period, "来た": len(came), **{name: sum(at in group for at in came) for name, group in groups.items()}})
    rows = pd.DataFrame(found)
    names = [name for name in rows.columns if name not in ("period", "来た")]
    return [[scope, f"{part['来た'].sum():,}", *[f"{part[name].sum() / max(part['来た'].sum(), 1):.0%}" for name in names]] for scope, part in scoped(rows)], ["期間", "来た穴馬の頭数", *names]


def axis_rows(table: list[Case]) -> pd.DataFrame:
    """軸2頭が3着以内に来たか。市場の見込みは、締め切りの3連単の割合から。"""
    rows = []
    for case in table:
        ranked, (cheap, favorite, _) = by_rank(case), pair(case)
        share = case_table.close_chance(case, "3連単")
        for name, one, other in (("◎と○（決めた方式）", cheap, favorite), ("1番人気と2番人気", ranked[0], ranked[1]), ("1番人気と割安2位", favorite, few_horses.cheap_order(case.view)[1])):
            if case.gone[one] or case.gone[other]:
                continue
            both = sum(share[combo] for x in range(len(share)) if x not in (one, other) for combo in ((one, other, x), (other, one, x), (one, x, other), (other, x, one), (x, one, other), (x, other, one)))
            here_, there = placed(case, one), placed(case, other)
            rows.append({"period": case.period, "軸": name, "1頭目が圏外": not here_, "2頭目が圏外": not there, "どちらかが圏外": not (here_ and there), "両方が圏外": not here_ and not there, "両方が3着内": here_ and there, "市場の両方": both})
    return pd.DataFrame(rows)


def axis_table(rows: pd.DataFrame) -> tuple[list[list[str]], list[str]]:
    names = ["1頭目が圏外", "2頭目が圏外", "どちらかが圏外", "両方が圏外"]
    lines = [[axis, scope, f"{len(part):,}", *[f"{part[name].mean():.0%}" for name in names], f"{part['両方が3着内'].mean():.1%}（{part['市場の両方'].mean():.1%}）", f"{part['両方が3着内'].sum() / max(part['市場の両方'].sum(), 1e-9):.2f}"]
             for axis, some in rows.groupby("軸", sort=False) for scope, part in scoped(some)]
    return lines, ["軸", "期間", "レース", *names, "両方が3着以内（市場の見込み）", "見込みとの比"]


def partner_table(table: list[Case]) -> tuple[list[list[str]], list[str]]:
    """軸2頭がそろって3着以内に来たレースで、残りの1頭が相手の上から n 頭に入っていた割合。"""
    counts = (1, 2, 3, 4, 5, 6, 8)
    orders: dict[str, Callable[[Case, int, int], list[int]]] = {
        "来そうな順（決めた方式）": lambda case, one, other: forms.partners(case.view, (one, other)),
        "割安な順（2〜9番人気）": lambda case, one, other: [at for at in few_horses.cheap_order(case.view) if at not in (one, other)],
        "人気順": lambda case, one, other: [at for at in by_rank(case) if at not in (one, other)]}
    rows = []
    for case in table:
        if case.finish is None:
            continue
        cheap, favorite, _ = pair(case)
        if not {cheap, favorite} <= set(case.finish):
            continue
        rest = next(at for at in case.finish if at not in (cheap, favorite))
        for name, order in orders.items():
            line = order(case, cheap, favorite)
            rows.append({"period": case.period, "順": name, "位置": line.index(rest) + 1 if rest in line else 99, "人気": case.view.rank[rest]})
    found = pd.DataFrame(rows)
    lines = [[name, scope, f"{len(part):,}", *[f"{(part['位置'] <= count).mean():.0%}" for count in counts], f"{part['人気'].mean():.1f}"] for name, some in found.groupby("順", sort=False) for scope, part in scoped(some)]
    return lines, ["相手の並べ方", "期間", "軸2頭がそろったレース", *[f"上{count}頭" for count in counts], "残りの1頭の平均人気"]
