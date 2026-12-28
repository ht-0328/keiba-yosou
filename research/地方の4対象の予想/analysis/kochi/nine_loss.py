"""9項目のうち「高額配当に依存している原因」と、2025-07〜2026-12 に負けた中身（当たりが少なかったのか、当たっても安かったのか）。"""

from __future__ import annotations

import backtest
import cases as case_table
import here  # noqa: F401
import informed
import nine_axis
import nine_tickets
import numpy as np
import pandas as pd
import seen_boards
import seen_periods
import tally
from cases import Case

#: 期間の切り方（初日・終わりの次の日）。18か月は、いちばん成績の落ちた続きの期間として利用者に示したもの。
SPANS = {"作る（2020-01〜2024-06）": ("2020-01-01", "2024-07-01"), "選ぶの前半（2024-07〜2025-06）": ("2024-07-01", "2025-07-01"), "選ぶの後半（2025-07〜2026-03）": ("2025-07-01", "2026-04-01"),
         "最後（2026-04〜12）": ("2026-04-01", "2026-12-28"), "18か月（2025-07〜2026-12）": ("2025-07-01", "2026-12-28")}
PAY_EDGES = [0, 100, 300, 1000, float("inf")]
FEW = 5          # これより少ないレースには、幅を付けない


def decided_bets(minutes: int) -> pd.DataFrame:
    """決めた方式の全レースの買い目の精算（代替のレースも入る）。"""
    parts = []
    for board in seen_boards.boards(minutes).values():
        bets = backtest.bet_table(board, backtest.decided(board))
        parts.append(seen_boards.settled(board, bets))
    return pd.concat(parts, ignore_index=True)


def by_race(done: pd.DataFrame) -> pd.DataFrame:
    out = done.groupby("race_id").agg(date=("date", "first"), stake=("stake", "sum"), back=("paid", "sum"), top=("paid", "max"), points=("stake", lambda part: (part > 0).sum()), grade=("confidence", "first"))
    return out.assign(period=seen_periods.period_of(out.index.to_series())).reset_index()


def within(rows: pd.DataFrame, span: tuple[str, str]) -> pd.DataFrame:
    return rows[(rows["date"] >= span[0]) & (rows["date"] < span[1])]


def breakdown(table: list[Case], done: pd.DataFrame) -> tuple[list[list[str]], list[str]]:
    """3連単の当たりの本数と1本の払戻を、見込み（買う時刻の予想・締め切りの予想・締め切りの市場）と並べる。点数は、決めた方式の実際の点数（推奨度ごと）。"""
    trio = done[done["ticket"] == "3連単"]
    hope = {case.view.race_id: hopes(case, trio[trio["race_id"] == case.view.race_id]) for case in table}
    lines = []
    for name, span in SPANS.items():
        part, races = within(trio, span), within(done, span)
        some = pd.DataFrame([hope[race] for race in part["race_id"].unique() if race in hope])
        hits, paid = int((part["paid"] > 0).sum()), part["paid"].sum()
        other = races[races["ticket"] != "3連単"]
        lines.append([name, f"{races['race_id'].nunique()}", f"{races['paid'].sum() / races['stake'].sum():.1%}", f"{part['stake'].sum() / races['stake'].sum():.0%}", f"{paid / part['stake'].sum():.1%}", f"{other['paid'].sum() / other['stake'].sum():.1%}",
                      f"{hits}", *[f"{some[f'{world}の本数'].sum():.1f}" for world in ("買う時刻の予想", "締め切りの予想", "市場")], f"{paid / max(hits, 1):,.0f}", *[f"{some[f'{world}の払戻'].sum() / some[f'{world}の本数'].sum():,.0f}" for world in ("買う時刻の予想", "締め切りの予想")]])
    return lines, ["期間", "レース", "全体の回収率", "3連単に置いた金額", "3連単の回収率", "ワイド・馬連の回収率", "3連単の当たり", "見込みの本数: 買う時刻の予想", "締め切りの予想", "市場", "当たり1本の払戻（円）", "見込みの払戻（円）: 買う時刻の予想", "締め切りの予想"]


def hopes(case: Case, bets: pd.DataFrame) -> dict[str, float]:
    at = {int(number): index for index, number in enumerate(case.view.numbers)}
    combos = [(at[a], at[b], at[c]) for a, b, c in bets[["a", "b", "c"]].itertuples(index=False)]
    spots = tuple(np.array(combos).reshape(-1, 3).T)
    worlds = {"買う時刻の予想": case.view.chance("3連単"), "締め切りの予想": informed.blended(case), "市場": case_table.close_chance(case, "3連単")}
    price = np.nan_to_num(case.final["3連単"][spots])
    return {f"{world}の本数": chance[spots].sum() for world, chance in worlds.items()} | {f"{world}の払戻": (chance[spots] * price).sum() * 100 for world, chance in worlds.items()}


def dependence(races: pd.DataFrame) -> tuple[list[list[str]], list[str]]:
    """払戻がどれだけ少ない本数に集まっているか。"""
    lines = []
    for name, span in SPANS.items():
        part = within(races, span)
        back = np.sort(part["back"].to_numpy())[::-1]
        stake, total = part["stake"].sum(), back.sum()
        half = int(np.searchsorted(np.cumsum(back), total / 2) + 1)
        lines.append([name, f"{len(part)}", f"{(back > 0).sum()}（{(back > 0).mean():.1%}）", f"{total / stake:.1%}", f"{back[:1].sum() / total:.0%}", f"{back[:5].sum() / total:.0%}", f"{half} 本", f"{(total - back[:5].sum()) / stake:.1%}",
                      f"{np.median(back[back > 0]):,.0f}", f"{stake / max((back > 0).sum(), 1):,.0f}", f"{((back > 0) & (back < np.sort(part['stake'].to_numpy()).mean())).sum() / max((back > 0).sum(), 1):.0%}"])
    return lines, ["期間", "レース", "当たり", "回収率", "払戻の上位1レースの割合", "上位5レースの割合", "払戻の半分を占めるレース数", "上位5レースを除いた回収率", "当たったレースの払戻の中央（円）", "当たり1回あたりの買った額（円）", "買った額より少ない当たり"]


def payouts(done: pd.DataFrame) -> tuple[list[list[str]], list[str]]:
    """3連単の当たりを、払戻の大きさで分ける。"""
    trio = done[(done["ticket"] == "3連単")]
    hit = trio[trio["paid"] > 0]
    band = pd.cut(hit["payout"] / 100, PAY_EDGES, right=False, labels=["100倍未満", "100〜300倍", "300〜1,000倍", "1,000倍以上"])
    lines = []
    for name, span in SPANS.items():
        inside, stake = within(hit, span), within(trio, span)["stake"].sum()
        kinds = band.loc[inside.index]
        lines.append([name, f"{len(inside)}", *[f"{int((kinds == label).sum())}本・{inside.loc[kinds == label, 'paid'].sum() / stake:.0%}" for label in band.cat.categories]])
    return lines, ["期間", "3連単の当たり", *[f"{label}（本数・3連単の回収率のうち）" for label in band.cat.categories]]


def market_breakdown(table: list[Case]) -> tuple[list[list[str]], list[str]]:
    """人気順で同じこと（1・2番人気を軸に、3〜8番人気への3連単24点）をしたときの、当たりの本数と1本の払戻。"""
    done, lines = tally.run(table, nine_tickets.MARKET_WHOLE), []
    hope = {}
    for case in table:
        spots = tuple(np.array(nine_tickets.MARKET_WHOLE(case)[0][1]).T)
        close, price = case_table.close_chance(case, "3連単")[spots], np.nan_to_num(case.final["3連単"][spots])
        hope[case.view.race_id] = (close.sum(), (close * price).sum() * 100)
    for name, span in SPANS.items():
        part = within(done, span)
        some = np.array([hope[race] for race in part["race_id"]])
        hits = int((part["back"] > 0).sum())
        lines.append([name, f"{len(part)}", f"{part['back'].sum() / part['stake'].sum():.1%}", f"{hits}", f"{some[:, 0].sum():.1f}", f"{part['back'].sum() / max(hits, 1):,.0f}", f"{some[:, 1].sum() / some[:, 0].sum():,.0f}"])
    return lines, ["期間", "レース", "3連単の回収率", "当たり", "市場の見込みの本数", "当たり1本の払戻（円）", "市場の見込みの払戻（円）"]


def grades(races: pd.DataFrame) -> tuple[list[list[str]], list[str]]:
    """推奨度ごとの成績（決めた方式）。"""
    lines = []
    for grade in "ABCD":
        for scope in nine_axis.SCOPES:
            part = races[(races["grade"] == grade) & ((races["period"] == scope) | (scope == "全部"))]
            if part.empty:
                continue
            low, high = tally.swing(part["stake"].to_numpy(), part["back"].to_numpy())
            lines.append([grade, scope, f"{len(part)}", f"{part['stake'].mean():,.0f}", f"{(part['back'] > 0).mean():.1%}", f"{part['back'].sum() / part['stake'].sum():.1%}", f"{low:.0%}〜{high:.0%}" if len(part) >= FEW else "－（少なすぎる）"])
    return lines, ["推奨度", "期間", "レース", "1レースの円", "的中率", "回収率", "95%の幅"]
