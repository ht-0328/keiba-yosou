"""改善の案3つの成績を、決めた方式と並べる（発走 14 分前と 12 分前。3期間の全レース。並行記録が呼ぶのと同じ関数を当てる）。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/kochi/k28_candidates.py"

出力は kochi/改善-案の成績.md。どの期間も「もう見た期間」で、新しいデータでの結果ではない。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import here  # noqa: E402
import base  # noqa: E402
import backtest  # noqa: E402
import candidates_live  # noqa: E402
import catalog  # noqa: E402
import common  # noqa: E402
import decision  # noqa: E402
import k18_results  # noqa: E402
import pandas as pd  # noqa: E402
import plan_results as results  # noqa: E402
import plans  # noqa: E402
import repaired_view  # noqa: E402
import report  # noqa: E402
import seen_boards  # noqa: E402
import seen_periods  # noqa: E402
import signs  # noqa: E402
import snapshot  # noqa: E402
import tally  # noqa: E402
import value_plan  # noqa: E402
import year_swing  # noqa: E402

MINUTES = (14, 12)
LENGTHS = (100, 148, 500)
KEYS = ["race_id", "ticket", "a", "b", "c"]


def contents() -> str:
    """案の中身（1点の円。推奨度 A・B のとき / C のとき）。"""
    names = {"win": "単勝 ◎▲", "wide": "ワイド", "quinella": "馬連", "trio": "3連複", "trifecta": "3連単"}
    rows = [[name, "◎と○の2頭" if plan.two_axis else "○の1頭", *[f"{getattr(plan.likely, key)} / {getattr(plan.unlikely, key)}" for key in names], f"{8 if plan.two_axis else 6}点 / {plan.unlikely.points}点"] for name, plan in candidates_live.PLANS.items()]
    value = {ticket: f"{yen}（{count}点）" for ticket, (count, yen) in value_plan.POINTS.items()}
    rows.append([candidates_live.BY_VALUE, "なし（期待値の順）", *[value.get(name, "0") for name in names.values()], f"{value_plan.POINTS['3連単'][0]}点"])
    return common.table(["案", "軸", *names.values(), "3連単の点数"], rows)


def compared(races: dict[str, pd.DataFrame]) -> list[list[str]]:
    """決めた方式との、同じレースでの差（ポイント）。"""
    out = []
    for name, mine in races.items():
        if name == results.DECIDED:
            continue
        cells = [name]
        for scope in results.SCOPES:
            middle, low, high = results.gap(results.within(mine, scope), results.within(races[results.DECIDED], scope))
            cells.append(f"{middle * 100:+.0f}（{low * 100:+.0f}〜{high * 100:+.0f}）")
        out.append(cells)
    return out


def popular(table: list) -> list[list[str]]:
    forms = {results.DECIDED: plans.market_pair()} | results.popular_forms()
    out = []
    for name, form in forms.items():
        found = tally.by_period(tally.run(table, form))
        out.append([name, *[f"{found[period]['回収率']:.0%}" for period in seen_periods.PERIODS], f"{found['全部']['回収率']:.0%}（{found['全部']['下']:.0%}〜{found['全部']['上']:.0%}）", f"{found['全部']['的中率']:.0%}", f"{found['全部']['5件除く']:.0%}"])
    return out


def swings(table: list) -> list[list[str]]:
    forms = {results.DECIDED: plans.PLANS["決めた方式"]} | results.candidate_forms()
    found = year_swing.table_of(table, forms, LENGTHS)
    out = []
    for (name, world), part in found.groupby(["買い方", "正しいのは"], sort=False):
        out.append([name, year_swing.WORLDS[world], f"{part['見込み'].iloc[0]:.0%}", *[f"{row['下']:.0%}〜{row['上']:.0%}・{row['100%を割る割合']:.0%}・{row['80%以下の割合']:.0%}" for _, row in part.iterrows()]])
    return out


def sliced(done: dict[str, pd.DataFrame], key) -> list[list[str]]:
    """切り口ごとの回収率（的中したレースの数 / レースの数）を、方式を横に並べて出す。"""
    parts = {name: some.assign(切り口=key(some)) for name, some in done.items()}
    labels = sorted({label for some in parts.values() for label in some["切り口"].unique()})
    out = []
    for label in labels:
        cells = [str(label)]
        for some in parts.values():
            part = some[some["切り口"] == label]
            race = part.groupby("race_id")["paid"].sum()
            cells.append(f"{part['paid'].sum() / part['stake'].sum():.0%}（{(race > 0).sum()}/{len(race)}）" if part["stake"].sum() else "－")
        out.append(cells)
    return out


def quarter(done: pd.DataFrame) -> pd.Series:
    return done["date"].str[:4] + "-" + ((done["date"].str[5:7].astype(int) + 2) // 3).astype(str) + "期"


def returned(done: pd.DataFrame) -> dict[str, float]:
    return done.groupby("race_id")["paid"].sum().to_dict()


def added(minutes: int, boards: dict[str, backtest.Board], done: dict[str, pd.DataFrame]) -> list[list[str]]:
    """あとで除外になった馬を足し戻したレース（買う時刻には見えていた馬）。"""
    back, out = {name: returned(some) for name, some in done.items()}, []
    for period, board in boards.items():
        seen = snapshot.read(minutes, board.races)
        for view in board.normal:
            now = repaired_view.with_missing(view, seen[view.race_id])
            extra = sorted(set(now.numbers.tolist()) - set(view.numbers.tolist()))
            if extra:
                out.append([period, view.race_id, "・".join(f"{number}番（{now.rank[list(now.numbers).index(number)]}番人気）" for number in extra), *[f"{back[name].get(view.race_id, 0.0):,.0f}" for name in done]])
    return out


def spares(done: dict[str, pd.DataFrame]) -> list[list[str]]:
    """代替の買い目になったレースの、買った額 → 戻った額。"""
    races = {name: results.by_race(some[some["kind"] == decision.FALLBACK]).set_index("race_id") for name, some in done.items()}
    return [[race, *[f"{int(some.loc[race, 'stake']):,} → {some.loc[race, 'back']:,.0f}" for some in races.values()]] for race in races[results.DECIDED].index]


def unchanged(minutes: int) -> list[list[str]]:
    """決めた方式のコードが変わっていないか: 最後の評価までに保存した点数から買い目を作り直し、保存した買い目と1点ずつ突き合わせる。"""
    made = {"作る": k18_results.boards((minutes,))[minutes], "最後": seen_boards.boards(minutes)["最後"]}
    now = {period: backtest.bet_table(table, backtest.decided(table)) for period, table in made.items()}
    day = now["作る"]["race_id"].str[:8]
    split = here.CHOOSE_FROM.replace("-", "")
    parts = {"作る": now["作る"][day < split], "選ぶ": now["作る"][day >= split], "最後": now["最後"]}
    out = []
    for period, bets in parts.items():
        saved = pd.read_parquet(base.DATA / f"bets-{here.TARGET}-{period}-K{minutes}.parquet")[[*KEYS, "stake"]]
        both = bets[[*KEYS, "stake"]].merge(saved, on=[*KEYS, "stake"], how="outer", indicator=True)
        different = sorted(both.loc[both["_merge"] != "both", "race_id"].unique())
        out.append([f"{minutes}分前", period, f"{bets['race_id'].nunique()}", f"{len(bets):,}", f"{len(saved):,}", f"{len(different)}" + (f"（{different[0][:6]}〜{different[-1][:6]}）" if different else "")])
    return out


def one_time(minutes: int) -> tuple[list[str], list[list[str]]]:
    boards = seen_boards.boards(minutes)
    made = results.decisions(minutes, boards)
    done = {name: results.settled(boards, some) for name, some in made.items()}
    races, table = {name: results.by_race(some) for name, some in done.items()}, tally.load(minutes)
    lines = [[name, *results.line(some, scope)] for name, some in races.items() for scope in results.SCOPES]
    text = [f"## 発走 {minutes} 分前", "", "### 全レースに当てた成績", "", common.table(results.LINE_HEAD, lines), "", "### 決めた方式との差（同じレースどうし。回収率の差、ポイント。かっこは95%の幅）", "", common.table(["案", *results.SCOPES], compared(races)), "",
            "### 同じ組み方を、人気順でしたら（軸のある形は2〜4番人気の3頭、期待値の順の案は売れている組の順）", "", common.table(["案", *seen_periods.PERIODS, "3期間の合計（95%の幅）", "的中率", "上位5件を除く"], popular(table)), "",
            "### 運だけで、続く n レースの回収率がどれだけぶれるか", "", "着順を2万回引き直した。各欄は「95%の幅・100%を割る割合・80%以下になる割合」。", "", common.table(["方式", "こうだとしたら", "見込みの回収率", *[f"{length} レース" for length in LENGTHS]], swings(table)), ""]
    for scope in ("3期間の合計", results.LATE):
        text += [f"### {scope}（■16 の項目）", "", report.markdown([results.full(name, boards, some, scope) for name, some in made.items()], detail=False)]
    for title, key in (("年ごと", lambda some: some["date"].str[:4]), ("四半期ごと", quarter), ("券種ごと", lambda some: some["ticket"]), ("推奨度ごと", lambda some: some["confidence"])):
        text += [f"### {title}の回収率（当たったレース / レース）", "", common.table([title[:-2], *done], sliced(done, key)), ""]
    text += ["### 除外馬を足し戻したレース（戻った額、円）", "", "決めた方式の材料の表は、あとで除外になった馬を先に落としている。案は、買う時刻に見えていた馬なので足し戻す。", "", common.table(["期間", "レース", "足した馬", *done], added(minutes, boards, done)), "",
             "### 買う時刻のオッズが無かったレース（買った額 → 戻った額、円）", "", common.table(["レース", *done], spares(done)), "",
             "### 並行記録で、何を見れば早く分かるか", "", "回収率は、当たりの払戻のぶれが大きいので、レースが少ないと決まらない。割安3頭が市場の見込みより多く来ているかのほうが、先に分かる。", "",
             common.table(signs.HEAD, [*signs.horse_lines(table), *signs.rate_lines(races)]), ""]
    return text, unchanged(minutes)


def main() -> None:
    common.lower_priority()
    text = ["# 高知ファイナルの改善の案3つの成績", "", f"作る（2020-01〜2024-06）・選ぶ（2024-07〜2026-03）・最後（2026-04〜12）の全レースに、並行記録が呼ぶのと同じ関数を当てた。**どれも、もう見た期間**で、新しいデータでの結果ではない（形は {len(catalog.everything())} 個を見比べて選んだ）。", "",
            "## 案の中身（1点の円。推奨度 A・B のとき / C のとき）", "", contents(), "", "買う時刻のオッズが無いとき（D）は、どの案も 複勝 ◎▲ 各 200 円と 3連単 1点。馬は、もっと前に発表されたオッズがあれば（買う時刻から 120 分前まで）それで、無ければ材料から見込んだ売れ方で選ぶ。", ""]
    checks = []
    for minutes in MINUTES:
        part, same = one_time(minutes)
        text += part
        checks += same
        print(f"K{minutes}: 済み", flush=True)
    text += ["## 決めた方式の買い目が変わっていないことの確かめ", "", "最後の評価までに保存した予想の点数を、いまのコードに入れて買い目を作り直し、保存した買い目の表と1点ずつ突き合わせた。「作る」の違いは 2020 年1月のレースだけで、親が発走前のオッズを取り直して、代替から通常に変わった分。買い方のコードは変わっていない。", "", "上の成績の表は、取り直したオッズで学び直した点数を使っているので、「作る」の決めた方式の回収率は、最後の評価までに報告した値と少し違う（「最後」は同じ）。", "",
             common.table(["買う時刻", "期間", "レース", "いまの点数", "保存した点数", "違いのあるレース"], checks), ""]
    (here.OUT / "改善-案の成績.md").write_text("\n".join(text), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
