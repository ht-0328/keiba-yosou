"""決めた方式と案3つの「見込みの回収率」を、締め切りのオッズまで知っている予想（informed.py）で測る。実際の成績が運のどのあたりだったかと、割安な馬と1番人気のそろいやすさ（k29_pairing.py）が本物ならいくつになるかも出す。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/kochi/k30_outlook.py"

出力は kochi/改善-見込み.md。買い目は買う時刻の材料だけで組み、確定オッズは見込みを数えるときだけに使う。どの期間も、もう見た期間。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import here  # noqa: E402
import cases as case_table  # noqa: E402
import common  # noqa: E402
import informed  # noqa: E402
import mixing  # noqa: E402
import numpy as np  # noqa: E402
import pair_lift  # noqa: E402
import pandas as pd  # noqa: E402
import plan_results as results  # noqa: E402
import plans  # noqa: E402
import seen_periods  # noqa: E402
import tally  # noqa: E402
import year_swing  # noqa: E402
from cases import Case  # noqa: E402
from tally import Form  # noqa: E402

MINUTES = (14, 12)
SCOPES = (*seen_periods.PERIODS, results.LATE, "3期間の合計")
WORLD = "締め切りの予想"


def forms() -> dict[str, Form]:
    return {results.DECIDED: plans.PLANS["決めた方式"], **results.candidate_forms(), "人気順で、決めた方式と同じ形": plans.market_pair()}


def edges(known: list[Case]) -> list[dict[str, float]]:
    """混ぜる重みの、95%の幅の下と上（全部の期間から。上限は1）。"""
    found = {ticket: mixing.best(mixing.logs(known, ticket))[1:] for ticket in case_table.TICKETS}
    return [{ticket: min(pair[at], informed.MOST) for ticket, pair in found.items()} for at in (0, 1)]


def within(table: list[Case], scope: str) -> list[Case]:
    if scope == results.LATE:
        return [case for case in table if case.date >= results.LATE_FROM]
    return table if scope == "3期間の合計" else [case for case in table if case.period == scope]


def rate(rows: pd.DataFrame, column: str) -> float:
    return rows[column].sum() / rows["stake"].sum()


def hope_lines(table: list[Case], known: list[Case]) -> list[list[str]]:
    """見込みの回収率（期間ごと）と、重みの幅・市場が正しいとき・実際。"""
    scales = [tally.Scale(weights, known) for weights in (informed.weights(), *edges(known), dict.fromkeys(case_table.TICKETS, 0.0))]
    out = []
    for name, form in forms().items():
        rows = tally.run(table, form, scales)
        parts = [rows[rows["period"] == period] for period in seen_periods.PERIODS]
        out.append([name, *[f"{rate(part, 'hope0'):.0%}" for part in parts], f"{rate(rows, 'hope0'):.0%}（{rate(rows, 'hope1'):.0%}〜{rate(rows, 'hope2'):.0%}）", f"{rate(rows, 'hope3'):.0%}", " / ".join(f"{rate(part, 'back'):.0%}" for part in parts), f"{rate(rows, 'back'):.0%}"])
    return out


HOPE_HEAD = ["買い方", *[f"見込み: {period}" for period in seen_periods.PERIODS], "見込み: 3期間の合計（重みの幅）", "市場が正しければ", "実際（作る / 選ぶ / 最後）", "実際の合計"]


def ticket_rows(table: list[Case], known: list[Case], form: Form) -> pd.DataFrame:
    """1レース・1券種ごとの、当たりの本数・見込みの本数・買った額・戻った額・見込みの額。"""
    weights, rows = informed.weights(), []
    for case, better in zip(table, known):
        for ticket, combos, yen in form(case):
            if not combos:
                continue
            at = tuple(np.array(combos).T)
            alive = ~(case.gone_frames[at] if ticket == "枠連" else np.any([case.gone[part] for part in at], axis=0))
            close = case_table.close_chance(case, ticket)[at]
            chance = close + weights[ticket] * (tally.forecast(better, ticket)[at] - close)
            price = np.nan_to_num(case.final[ticket][at]) * tally.OVER_LOW.get(ticket, 1.0)
            paid = case.paid[ticket][at] * alive
            rows.append((ticket, (paid > 0).sum(), (chance * alive).sum(), (close * alive).sum(), alive.sum() * yen, paid.sum() * yen, (chance * price * alive).sum() * yen))
    return pd.DataFrame(rows, columns=["券種", "当たり", "見込み", "市場", "stake", "back", "hope"])


def ticket_lines(table: list[Case], known: list[Case]) -> list[list[str]]:
    out = []
    for name, form in forms().items():
        rows = ticket_rows(table, known, form)
        for ticket in [ticket for ticket in case_table.TICKETS if ticket in set(rows["券種"])]:
            part = rows[rows["券種"] == ticket]
            hits, hope = int(part["当たり"].sum()), part["見込み"].sum()
            out.append([name, ticket, f"{hits}", f"{hope:.1f}", f"{part['市場'].sum():.1f}", f"{hits / hope:.2f}", f"{part['back'].sum() / max(hits, 1):,.0f}", f"{part['hope'].sum() / hope:,.0f}", f"{rate(part, 'back'):.0%}", f"{rate(part, 'hope'):.0%}"])
    return out


TICKET_HEAD = ["買い方", "券種", "当たりの本数", "見込みの本数", "市場の見込みの本数", "当たり ÷ 見込み", "当たり1本の払戻（円）", "見込みの払戻（円）", "実際の回収率", "見込みの回収率"]


def luck_lines(table: list[Case]) -> list[list[str]]:
    """実際の成績が、見込みが正しいときのくじ引きの、どのあたりか。"""
    out = []
    for name, form in forms().items():
        for scope in SCOPES:
            part = within(table, scope)
            lottery, rows = year_swing.Lottery(part, form, WORLD), tally.run(part, form)
            drawn, actual = lottery.whole(), rate(rows, "back")
            out.append([name, scope, f"{len(part)}", f"{actual:.0%}", f"{lottery.expected:.0%}", f"{np.quantile(drawn, 0.025):.0%}〜{np.quantile(drawn, 0.975):.0%}", f"{(drawn >= actual).mean():.1%}", f"{(drawn <= actual).mean():.1%}", f"{(drawn > 1).mean():.0%}"])
    return out


LUCK_HEAD = ["買い方", "期間", "レース", "実際の回収率", "見込み", "運だけで動く95%の幅", "実際より良くなる割合", "実際より悪くなる割合", "100%を超える割合"]


def lift_lines(table: list[Case], times: tuple[float, ...]) -> list[list[str]]:
    """割安な馬と1番人気のそろいやすさが、たまたまのとき・本物のときの見込みと、実際。"""
    return [[name, *[f"{pair_lift.expected(table, form, times[:count]):.0%}" for count in (0, 1, len(times))], f"{rate(tally.run(table, form), 'back'):.0%}"] for name, form in forms().items()]


def lift_head(times: tuple[float, ...]) -> list[str]:
    told = "・".join(f"{time:.2f}" for time in times)
    return ["買い方", "たまたまなら（見込みのまま）", f"◎ と1番人気だけ本物なら（{times[0]:.2f} 倍）", f"割安1〜{len(times)}位とも本物なら（{told} 倍）", "実際の3期間の合計"]


def one_time(minutes: int) -> list[str]:
    table = tally.load(minutes)
    known, times = informed.known(table), pair_lift.ratios(table)
    return [f"## 発走 {minutes} 分前に買うとき", "", "### 見込みの回収率", "", "「重みの幅」は、市場と混ぜる重みを、当たり外れから見た95%の幅の下と上にしたときの値。", "", common.table(HOPE_HEAD, hope_lines(table, known)), "",
            "### 券種ごとの、当たりの本数と1本の払戻（3期間の合計）", "", common.table(TICKET_HEAD, ticket_lines(table, known)), "",
            "### 実際の成績は、運のどのあたりだったか", "", "見込みの確率で着順を 4,000 回引き直し、同じレースを同じ買い目で買ったときの回収率を並べた。買い方を選んだときに見た期間なので、良いほうへ外れているのは、選んだせいでもある。",
            f"全部の券種を同じ着順で精算するので、確率は3連単の重み（{informed.weights()['3連単']:.2f}）でそろえてある。ワイドと3連複は、上の表（券種ごとの重み）より控えめな見込みになる。", "", common.table(LUCK_HEAD, luck_lines(table)), "",
            "### 割安な馬と1番人気のそろいやすさが、本物だったら", "", "もう見た期間では、割安な馬と1番人気が、見込みより多くそろって来た（改善-軸のそろい方.md）。同じ倍率でこの先もそろうとしたときの、見込みの回収率。確率は、すぐ上のくじ引きと同じもの。", "", common.table(lift_head(times), lift_lines(table, times)), ""]


def main() -> None:
    common.lower_priority()
    seen_periods.read_opened()
    known = informed.known(tally.load(MINUTES[0]))
    told = "・".join(f"{ticket} {weight:.2f}" for ticket, weight in informed.weights().items())
    text = ["# 高知ファイナルの買い方の、見込みの回収率", "", "回収率は、数本の大きな当たりで何十ポイントも動く。そこで、当たり外れの代わりに「当たる確率 × 確定オッズ」で測った。確率は、**締め切りの単勝オッズまで知っている予想**（決めた方式と同じ材料・同じ学び方。年ごとに、それより前だけで学ぶ）を使う。",
            "買う時刻には分からない値なので、買い目を決めるのには使わない。買い目は、買う時刻の材料だけで組んである。どの期間も、もう見た期間。", "",
            "## この物差しは、締め切りの市場より当たっているか", "", "当たった組に付けていた確率の対数の、1レースあたりの差（物差し − 締め切りの市場）。かっこは、差が誤差の何倍か（2倍を超えると、偶然とは言いにくい）。いちばん合う混ぜ方は、0 が市場だけ・1 が物差しだけ。", "",
            common.table(mixing.HEAD, mixing.against_market(known)), "", f"見込みを数えるときは、市場と混ぜた確率を使う。混ぜる重みは「作る」だけで決めた（1 を上限にした）: {told}。", ""]
    for minutes in MINUTES:
        text += one_time(minutes)
        print(f"K{minutes}: 済み", flush=True)
    (here.OUT / "改善-見込み.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
