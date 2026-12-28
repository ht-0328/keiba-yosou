"""有力候補の成績の中身を分ける: なぜその回収率になったか・利益のもと・どの券種と条件が利益を出したか・月別などの内訳・連敗と落ち込み。 n31_analysis.py

3期間（作る・選ぶ・最後）を別々に並べる。どれも「もう見た期間」で、ここで見つけた条件は、これからの記録で確かめるまで買い方に使わない。
読むのは有力候補の写しだけ（締め切りのオッズは、初めの1回だけ研究の表から取り出して、写しに残す）。1段目の残したモデルが要る（n30_replay.py 重い が残す）。
出力: banei/13-有力候補の付表.md（読み方と結論は、手で書いた 13-有力候補の分析.md）・banei/13-条件ごとの成績-K<分>.csv・banei/13-先に決めた確かめ-K<分>.csv・banei/data/per-race-K<分>.parquet（買ったレースごとの金額）
"""

from __future__ import annotations

import sys
from collections.abc import Callable

import numpy as np
import pandas as pd

import runs
import base
import bought
import chance
import checks
import closing
import common
import evaluate_final as last
import factors
import kept
import outlook
import outsiders
import reasons
import relation
import settle
import slices
import swings

PERIODS = slices.PERIODS
TICKETS = tuple(last.strategy.PLAN.tickets)
YEN = "{:+,.0f}".format
MONTHS_A_YEAR = 12


def pct(value: float, digits: int = 1) -> str:
    return common.pct(float(value), digits)


def three(row: pd.Series, name: str, show) -> str:
    """「作る / 選ぶ / 最後」の形。"""
    return " / ".join("－" if pd.isna(row[f"{name} {period}"]) else show(row[f"{name} {period}"]) for period in PERIODS)


def span(low: float, high: float) -> str:
    return f"{pct(low, 0)}〜{pct(high, 0)}"


def block(title: str, head: list[str], rows: list[list[object]]) -> list[str]:
    return [f"### {title}", "", common.table(head, rows), ""]


def by_period(bets: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """返還を除いた買った組を、期間ごとと3期間まとめに分ける。"""
    some = bets[bets["stake"] > 0]
    return {**{period: some[some["期間"] == period] for period in PERIODS}, "3期間": some}


# ---- 全体の成績と、差の分解 ----


def whole(tables: dict[int, pd.DataFrame]) -> list[str]:
    """期間ごとの成績。"""
    held = pd.read_parquet(base.DATA / "races.parquet")
    paid = set(pd.read_parquet(base.DATA / "payouts.parquet", columns=["race_id"])["race_id"])
    held = held[(held["target"] == base.BANEI) & held["race_id"].isin(paid)]
    rows = []
    for minutes, bets in tables.items():
        for period, some in by_period(bets).items():
            first, end = base.PERIODS[base.BANEI].get(period, ("2024-01-01", base.PERIODS[base.BANEI]["最後"][1]))
            count, races, found = int(((held["date"] >= first) & (held["date"] < end)).sum()), bought.per_race(some), slices.row_of(some)
            month = races.groupby(races["date"].str[:7])["gain"].sum()
            rows.append([f"{period}・{minutes}分前", f"{len(races):,} / {count:,}（{pct(len(races) / count)}）", f"{len(some):,}", pct(found["的中率"]), pct(found["回収率"]), span(*slices.interval(some)), *[pct(settle.without_top(some, top)) for top in (1, 5, 10)], YEN(found["利益"]),
                         int(swings.longest(~races["hit"].to_numpy()[None, :])[0]), f"{swings.falls(races, 1)[0]['落ち込み']:,.0f}", f"{int((month > 0).sum())} / {len(month)}"])
    return [common.table(["期間", "買ったレース / 全レース", "点", "的中率", "回収率", "95%の幅", "上位1件を除く", "上位5件を除く", "上位10件を除く", "利益（円）", "最大連敗", "最大の落ち込み（円）", "黒字の月"], rows), ""]


def why(bets: pd.DataFrame) -> list[str]:
    """最後の期間が、前の2期間より高かった分の内訳。"""
    parts = by_period(bets)
    old, new = pd.concat([parts["作る"], parts["選ぶ"]]), parts["最後"]
    gap = factors.difference(old, new) * 100
    rows = [[ticket, *[f"{gap.loc[ticket, name]:+.1f}" for name in factors.NAMES], f"{gap.loc[ticket].sum():+.1f}"] for ticket in TICKETS]
    rows.append(["合計", *[f"{gap[name].sum():+.1f}" for name in factors.NAMES], f"{gap.to_numpy().sum():+.1f}"])
    values = []
    for title, part in (("作る", parts["作る"]), ("選ぶ", parts["選ぶ"]), ("作る＋選ぶ", old), ("最後", new)):
        for ticket, mine in [*[(ticket, part[part["ticket"] == ticket]) for ticket in TICKETS], ("合計", part)]:
            hit = mine[mine["hit"]]
            values.append([title, ticket, len(mine), pct(len(mine) / len(part), 0), f"{len(hit)} / {mine['p'].sum():.1f}", f"{len(hit) / mine['p'].sum():.2f}", f"{hit['odds'].mean():.1f}倍", f"{hit['back'].mean():.1f}倍", f"{hit['back'].mean() / hit['odds'].mean():.2f}", pct(mine["back"].mean())])
    return [*block(f"前の2期間（{pct(old['back'].mean())}）から最後（{pct(new['back'].mean())}）への差の内訳（点。全部を足すと差になる）", ["券種", *factors.NAMES, "計"], rows),
            *block("分けたもとの値", ["期間", "券種", "点", "券種の割合", "当たり / 見込み", "当たりの数の比", "当たった組の見積もりの平均", "実際の払戻の平均", "払戻の比", "回収率"], values)]


def sizes(bets: pd.DataFrame) -> list[str]:
    """払戻の大きさごとの当たりの数と、回収率のうち何点がその当たりから来たか。"""
    rows, edges = [], [0, 5, 10, 20, 50, np.inf]
    for low, high in zip(edges, edges[1:]):
        cells: list[object] = [f"{low}倍以上" if high == np.inf else f"{high}倍未満" if not low else f"{low}倍以上{high}倍未満"]
        for part in by_period(bets).values():
            hit = part[part["hit"] & (part["back"] >= low) & (part["back"] < high)]
            cells += [len(hit), f"{hit['paid'].sum() / part['stake'].sum() * 100:.1f}"]
        rows.append(cells)
    return block("払戻の大きさごとの、当たりの数と、回収率のうちその当たりから来た分（点。縦に足すと回収率になる）", ["払戻", *[f"{period} {name}" for period in (*PERIODS, "3期間") for name in ("当たり", "点")]], rows)


def closed(bets: pd.DataFrame) -> list[str]:
    """買う時刻に見込んだ払戻が、締め切りまでにどれだけ動いたか。当たりの数が、締め切りの市場の見込みの何倍か。"""
    fresh = bets[bets["date"] >= base.UNSEEN_FROM[base.BANEI]]
    rows = []
    for title, part in [*by_period(bets).items(), (f"最後のうち {base.UNSEEN_FROM[base.BANEI]} から", fresh[fresh["stake"] > 0])]:
        for ticket, mine in [*[(ticket, part[part["ticket"] == ticket]) for ticket in TICKETS], ("合計", part)]:
            found = closing.moved(mine)
            rows.append([title, ticket, found["点"], *["－" if pd.isna(found[name]) else f"{found[name]:.2f}" for name in ("買った組", "当たった組", "外れた組")], f"{found['当たり']} / {found['市場の見込み']:.1f}", f"{found['当たり'] / found['市場の見込み']:.2f}", f"{found['当たり'] / found['予想の見込み']:.2f}"])
    return block("締め切りまでの払戻の動きと、当たりの数（締め切りのオッズ ÷ 買う時刻の見積もり。平均どうしの比）", ["期間", "券種", "点", "買った組の全部", "当たった組", "外れた組", "当たり / 締め切りの市場の見込み", "市場の何倍か", "予想の見込みの何倍か"], rows)


def biggest(bets: pd.DataFrame, top: int = 10) -> list[str]:
    """最後の期間の、払戻の大きい順。"""
    some = by_period(bets)["最後"].sort_values("paid", ascending=False, kind="stable")
    stake, left, rows = some["stake"].sum(), some["paid"].sum(), []
    for at, row in enumerate(some.head(top).itertuples(), 1):
        left -= row.paid
        rows.append([at, row.date, f"{row.race_no}R", row.クラス, f"{row.水分:.1f}%", row.ticket, f"{row.back:.1f}倍", f"{row.odds:.1f}倍", pct(row.p), row.confidence, pct(left / stake)])
    return block(f"最後の期間の、払戻の大きい {top} 件", ["順", "日", "レース", "クラス", "水分", "券種", "払戻", "買うときの見積もり", "当たる見込み", "推奨度", "ここまでを除いた回収率"], rows)


def luck(bets: pd.DataFrame) -> list[str]:
    """前の2期間と同じ力のまま、最後と同じ数のレースを買ったときの、回収率の散らばり。"""
    old, new = bought.per_race(bets[bets["期間"] != "最後"]), bought.per_race(bets[bets["期間"] == "最後"])
    real, rows = new["paid"].sum() / new["stake"].sum(), []
    for title, source in (("作る＋選ぶの成績と同じ力", old), ("選ぶの成績と同じ力", old[old["期間"] == "選ぶ"]), ("作るの成績と同じ力", old[old["期間"] == "作る"])):
        world = outlook.paybacks(source, len(new))
        rows.append([title, pct(source["paid"].sum() / source["stake"].sum()), span(*np.quantile(world, [.025, .975])), pct((world >= real).mean()), pct((world < 1).mean())])
    return block(f"同じ力のまま {len(new)} レースを買い直したら（買ったレースを引き直して 5,000 回）", ["もとにした力", "もとの回収率", "回収率の95%の幅", f"{pct(real)} 以上になる割合", "100%を切る割合"], rows)


# ---- 利益のもと ----


def everything(minutes: int) -> pd.DataFrame:
    """買わなかった組も入れた全部の組に、いちばん人気の無い馬の人気と、1番人気のオッズを付けた表。"""
    horses, table = bought.main_tables(minutes)
    some = outsiders.marked(relation.whole(table), horses)
    return some.assign(**{checks.ODDS: some["race_id"].map(horses.groupby("race_id")["win"].min())})


def source(some: pd.DataFrame, bets: pd.DataFrame, minutes: int) -> list[str]:
    """買う・買わないに関係なく、期待値の帯ごとの全部の組の回収率と、期待値と払戻の関係の当てはめ。"""
    table = relation.bands(some)
    rows = [[name, " / ".join(f"{table.loc[name, ('点', period)]:,.0f}" for period in PERIODS), *[pct(table.loc[name, ("回収率", period)]) for period in PERIODS]] for name in relation.NAMES]
    fits = [[title, name, f"{found['組']:,}", "－" if bend else f"{found['傾き']:.2f}", pct(found["見積もり"]), span(found["幅の下"], found["幅の上"])] for title, bend in (("まっすぐな線", False), ("曲がってもよい線", True)) for name, found in relation.by_period(some, bets, bend).items()]
    return [*block(f"期待値の帯ごとの、全部の組の回収率（単勝・馬連・3連複。当たる確率の下限を満たす組を全部。発走 {minutes} 分前）", ["見込みの期待値", "組の数（作る / 選ぶ / 最後）", *PERIODS], rows),
            *block(f"全部の組に線を当てはめて、買った組の期待値の所での回収率を見積もると（発走 {minutes} 分前）", ["当てはめ方", "期間", "組", "期待値が1上がると、払戻が上がる分", "見積もった回収率", "95%の幅"], fits)]


def unpopular(some: pd.DataFrame, minutes: int) -> list[str]:
    """同じ期待値の帯の中で、人気の無い馬を含む組と、含まない組を比べる。"""
    rows = [[row.帯, row.期間, f"{row.含む組:,}", pct(row.含む, 0), f"{row.含まない組:,}", pct(row.含まない, 0), f"{row.差 * 100:+.0f}", f"{row.幅の下 * 100:+.0f}〜{row.幅の上 * 100:+.0f}"] for row in outsiders.table_of(some).itertuples()]
    return block(f"{outsiders.FROM}番人気以下の馬を含む組と、含まない組（買わなかった組も入れた全部の組。発走 {minutes} 分前）", ["見込みの期待値", "期間", "含む組", "回収率", "含まない組", "回収率", "差（点）", "差の95%の幅"], rows)


def favourites(some: pd.DataFrame, minutes: int) -> list[str]:
    """1番人気のオッズごとの、期待値 1.0 以上の全部の組の回収率（買った組で見えた違いが、数を増やしても残るか）。"""
    cut, high = slices.RACE[checks.ODDS], some[some["ev"] >= 1.0]
    parts, rows = {period: high[high["期間"] == period] for period in PERIODS} | {"3期間": high}, []
    for name in cut.names:
        inside = [part[cut.label(part) == name] for part in parts.values()]
        rows.append([name, " / ".join(f"{len(part):,}" for part in inside[:-1]), *[pct(part["back"].mean(), 0) for part in inside]])
    return block(f"1番人気のオッズごとの、期待値 1.0 以上の全部の組の回収率（買わなかった組も入れる。発走 {minutes} 分前）", [checks.ODDS, "組の数（作る / 選ぶ / 最後）", *parts], rows)


def raised(bets: pd.DataFrame, minutes: int) -> list[str]:
    """期待値の線を上げたとき（1レースの上限は期待値の順なので、線を上げた形の買い目は、いまの買い目の一部になる）。"""
    lines, rows = bets["ticket"].map({ticket: line for ticket, (_, line, _) in last.strategy.PLAN.tickets.items()}), []
    for step in (0.0, 0.05, 0.10, 0.15, 0.20, 0.30):
        parts = by_period(bets[bets["ev"] >= lines + step])
        rows.append(["そのまま" if not step else f"+{step:.2f}", " / ".join(f"{parts[period]['race_id'].nunique()}" for period in PERIODS), *[f"{pct(checks.rate(part))}（{pct(settle.without_top(part, 5))}）" for part in parts.values()], YEN((parts["3期間"]["paid"] - parts["3期間"]["stake"]).sum())])
    return block(f"期待値の線を上げたとき（発走 {minutes} 分前。カッコは上位5件を除いた回収率）", ["線", "買ったレース（作る / 選ぶ / 最後）", *PERIODS, "3期間", "3期間の利益（円）"], rows)


def reason(bets: pd.DataFrame) -> list[str]:
    """◎の馬を、世間より高く見た理由。"""
    table = reasons.table_of(reasons.of_top(bets, reasons.differences(set(bets["race_id"]), last.SEEDS)), bought.per_race(bets))
    rows = [[name, *[f"{row[period]:+.2f}" for period in (*PERIODS, "3期間")], pct(row["高く見た割合"], 0), three(row, "レース", "{:.0f}".format), three(row, "回収率", lambda value: pct(value, 0))] for name, row in table.iterrows()]
    return block("◎の馬を、世間より高く見た理由（発走 14 分前。点。+0.1 は、勝ち目をおよそ1割高く見た）", ["材料の組", *PERIODS, "3期間", "世間より高く見た◎の割合", "いちばん大きな理由だったレース（作る / 選ぶ / 最後）", "そのレースの回収率"], rows)


# ---- 券種・条件・内訳 ----


def kinds(bets: pd.DataFrame) -> list[str]:
    """券種ごとの利益と、その券種だけ・その券種を外したときの成績。"""
    rows = []
    for period, part in by_period(bets).items():
        for title, inside in [(name, part[part["ticket"] == name]) for name in TICKETS] + [(f"{name}を外す", part[part["ticket"] != name]) for name in TICKETS] + [("全部", part)]:
            found, races = slices.row_of(inside), bought.per_race(inside)
            rows.append([period, title, found["レース"], found["点"], int(inside["hit"].sum()), pct(found["的中率"]), pct(found["回収率"]), span(*slices.interval(inside)), pct(found["上位5件を除く"]), YEN(found["利益"]), f"{swings.falls(races, 1)[0]['落ち込み']:,.0f}"])
    return block("その券種だけを買ったとき・外したとき（発走 14 分前）", ["期間", "券種", "レース", "点", "当たり", "レースの的中率", "回収率", "95%の幅", "上位5件を除く", "利益（円）", "最大の落ち込み（円）"], rows)


def conditions(bets: pd.DataFrame, minutes: int) -> list[str]:
    """条件ごとの成績と向き。"""
    race = pd.concat([slices.table_of(bets, name, cut) for name, cut in slices.RACE.items()], ignore_index=True)
    each = pd.concat([slices.table_of(bets, name, cut, wide=True) for name, cut in slices.BET.items()], ignore_index=True)
    pd.concat([race.assign(単位="レース"), each.assign(単位="点")], ignore_index=True).to_csv(runs.FOLDER / f"13-条件ごとの成績-K{minutes}.csv", index=False, encoding="utf-8-sig")
    out = []
    for title, part, unit in (("レースの条件", race, "レース"), ("組の条件", each, "点")):
        rows = [[row["条件"], row["区分"], three(row, unit, "{:.0f}".format), three(row, "的中率", lambda value: pct(value, 0)), three(row, "回収率", lambda value: pct(value, 0)), three(row, "利益", YEN), pct(row["回収率 3期間"], 0), span(row["幅の下"], row["幅の上"]), pct(row["上位5件を除く 3期間"], 0), row["向き"]] for _, row in part.iterrows()]
        out += block(f"{title}ごと（発走 {minutes} 分前。作る / 選ぶ / 最後）", ["条件", "区分", f"{unit}の数", "レースの的中率", "回収率", "利益（円）", "3期間まとめ", "95%の幅", "上位5件を除く", "向き"], rows)
    return out + by_luck(bets, race, minutes)


def by_luck(bets: pd.DataFrame, race: pd.DataFrame, minutes: int) -> list[str]:
    """3期間とも同じ向きの区分の数と、いちばん目立つ区分を、条件と成績に関係が無い世界と比べる。"""
    found = chance.shuffled(bets, slices.RACE)
    rows = [[name, count, f"{world.mean():.1f}", f"{np.quantile(world, .025):.0f}〜{np.quantile(world, .975):.0f}", pct((world >= count).mean(), 0)] for name, world, count in zip((slices.GOOD, slices.BAD), chance.counts(found), [int((race["向き"] == name).sum()) for name in (slices.GOOD, slices.BAD)])]
    top = [[row.向き, row.条件, row.区分, f"{row.差 * 100:+.0f}", pct(row.割合, 0)] for row in chance.standouts(found).itertuples()]
    return [*block(f"3期間とも同じ向きの区分は、偶然より多いか（発走 {minutes} 分前・レースの条件。見た区分 {len(found.names)}）", ["向き", "本当の数", "条件と成績に関係が無いときの平均", "95%の幅", "偶然で本当の数以上になる割合"], rows),
            *block(f"3期間とも同じ向きの区分は、どれくらい目立つか（発走 {minutes} 分前）", ["向き", "条件", "区分", "残りのレースとの差（点。3期間のうち、いちばん小さい期間）", "関係が無くても、どれかの区分がこれより目立つ割合"], top)]


def detail(bets: pd.DataFrame, title: str, cut: slices.Cut, wide: bool = False) -> list[str]:
    """細かい内訳（向きは見ない）。"""
    table, unit = slices.table_of(bets, title, cut, wide), "点" if wide else "レース"
    rows = [[row["区分"], three(row, unit, "{:.0f}".format), three(row, "的中率", lambda value: pct(value, 0)), three(row, "回収率", lambda value: pct(value, 0)), three(row, "上位5件を除く", lambda value: pct(value, 0)), three(row, "利益", YEN), pct(row["回収率 3期間"], 0), YEN(row["利益 3期間"])] for _, row in table.iterrows()]
    return block(f"{title}（作る / 選ぶ / 最後）", [title, f"{unit}の数", "レースの的中率", "回収率", "上位5件を除く", "利益（円）", "3期間の回収率", "3期間の利益（円）"], rows)


#: 券種ごとの、払戻の見込みの帯の境目。
PRICES = {"単勝": [5, 10, 20], "馬連": [10, 20, 50], "3連複": [20, 50, 100]}


def details(bets: pd.DataFrame) -> list[str]:
    classes = slices.same("クラス", [name for name in bought.CLASSES if (bets["クラス"] == name).any()])
    waters = slices.bands("水分", [1.0, 1.5, 2.0, 2.5, 3.0], ["1.0%未満", "1.0〜1.4%", "1.5〜1.9%", "2.0〜2.4%", "2.5〜2.9%", "3.0%以上"])
    prices = slices.bands("odds", [2, 3, 5, 7, 10, 15, 20, 30, 50, 100], ["2倍未満", "2倍台", "3〜4倍台", "5〜6倍台", "7〜9倍台", "10〜14倍台", "15〜19倍台", "20〜29倍台", "30〜49倍台", "50〜99倍台", "100倍以上"])
    ranks = slices.bands("rank", list(range(2, 11)), [f"{at}番人気" for at in range(1, 11)])
    out = detail(bets, "クラス", classes) + detail(bets, "馬場水分", waters) + detail(bets, "払戻の見込みの帯（オッズ帯。3券種まとめ）", prices, True)
    for ticket, edges in PRICES.items():
        names = [f"{edges[0]}倍未満", *[f"{low}倍以上{high}倍未満" for low, high in zip(edges, edges[1:])], f"{edges[-1]}倍以上"]
        out += detail(bets[bets["ticket"] == ticket], f"{ticket}の、払戻の見込みの帯", slices.bands("odds", edges, names), True)
    return out + detail(bets, "軸の馬の人気", ranks, True)


def quarter_of(date: str) -> str:
    last_month = (int(date[5:7]) + 2) // 3 * 3
    return f"{date[:4]}年{last_month - 2}〜{last_month}月"


def calendar(tables: dict[int, pd.DataFrame], title: str, name_of: Callable[[str], str]) -> list[str]:
    """月・四半期ごとの成績（14分前と12分前を並べる）。どちらも、期間の境目をまたがない。"""
    names, rows = {date: name_of(date) for date in sorted({date for bets in tables.values() for date in bets["date"]})}, []
    for name in dict.fromkeys(names.values()):
        cells: list[object] = [name, base.period_of(base.BANEI, next(date for date, one in names.items() if one == name))]
        for bets in tables.values():
            some = bets[(bets["date"].map(names) == name) & (bets["stake"] > 0)]
            found = slices.row_of(some)
            cells += [found["レース"], found["点"], int(some["hit"].sum()), pct(found["的中率"]), pct(found["回収率"]), YEN(found["利益"])]
        rows.append(cells)
    return block(f"{title}別", [title, "期間", *[f"{minutes}分前 {name}" for minutes in tables for name in ("レース", "点", "当たり", "的中率", "回収率", "利益（円）")]], rows)


# ---- 連敗と落ち込み・これから ----


def flow(bets: pd.DataFrame, minutes: int) -> list[str]:
    lost, fell = [], []
    for period, some in by_period(bets).items():
        races = bought.per_race(some)
        lost += [[period, at, row["連敗"], row["始まり"], row["終わり"], row["開催日"], YEN(row["減った額"])] for at, row in enumerate(swings.streaks(races), 1)]
        fell += [[period, at, f"{row['落ち込み']:,.0f}", row["いちばん良かった日"], row["底の日"], row["底までのレース"], row["戻った日"] or "期間の中では戻らず", row["戻るまでのレース"] or "－"] for at, row in enumerate(swings.falls(races), 1)]
    return [*block(f"長い連敗（発走 {minutes} 分前・買ったレースの並び。1点 100 円）", ["期間", "順", "連敗（レース）", "始まり", "終わり", "またいだ開催日", "その間に減った額（円）"], lost),
            *block(f"大きな落ち込み（発走 {minutes} 分前・1点 100 円。それまでのいちばん良い所持金からの減り）", ["期間", "順", "落ち込み（円）", "いちばん良かった日", "底の日", "底までのレース", "戻った日", "戻るまでのレース"], fell)]


def a_year(races: pd.DataFrame) -> int:
    """1年に買うレースの数（3期間の平均の割合）。"""
    spans = base.PERIODS[base.BANEI].values()
    return round(len(races) / sum((pd.Timestamp(end) - pd.Timestamp(first)).days for first, end in spans) * 365)


def future(races: pd.DataFrame) -> list[str]:
    """1年ぶんを買ったときの、連敗と落ち込みの目安。"""
    year, rows = a_year(races), []
    for title, some in (("3期間ぜんぶの成績と同じ力", races), ("いちばん悪かった期間（選ぶ）と同じ力", races[races["期間"] == "選ぶ"])):
        world = swings.drawn(some, year)
        rows.append([title, pct(some["paid"].sum() / some["stake"].sum()), *[f"{np.quantile(world[name], at):,.0f}" for name in ("連敗", "落ち込み") for at in (.5, .95)], *[YEN(np.quantile(world["利益"], at)) for at in (.05, .5)], pct((world["利益"] < 0).mean())])
    return block(f"1年（およそ {year} レース・1点 100 円）で見ておく揺れ（引き直して 5,000 回）", ["もとにした力", "もとの回収率", "最大連敗 真ん中", "最大連敗 20回に1回の悪さ", "落ち込み 真ん中（円）", "落ち込み 20回に1回の悪さ（円）", "1年の利益 20回に1回の悪さ（円）", "1年の利益 真ん中（円）", "赤字で終わる割合"], rows)


def later(tables: dict[int, pd.DataFrame], wide: dict[int, pd.DataFrame]) -> list[str]:
    """先に決めた確かめの、もう見た3期間の値。n32_later.py が、これからの値と並べる。"""
    out = []
    for minutes, bets in tables.items():
        found = {period: checks.values(bets[bets["期間"] == period], wide[minutes][wide[minutes]["期間"] == period]) for period in PERIODS}
        table = pd.DataFrame([{"確かめ": name} | {f"{title} {period}": found[period][name][at] for period in PERIODS for at, title in enumerate(("数", "値"))} for name in checks.NAMES])
        table.to_csv(runs.FOLDER / f"13-先に決めた確かめ-K{minutes}.csv", index=False, encoding="utf-8-sig")
        bought.per_race(bets).to_parquet(runs.FOLDER / "data" / f"per-race-K{minutes}.parquet")
        show = lambda name, value: f"{value:.2f}" if "÷" in name else pct(value) if name == checks.WIDE else f"{value * 100:+.0f}点"
        rows = [[row["確かめ"], three(row, "数", "{:,.0f}".format), *[show(row["確かめ"], row[f"値 {period}"]) for period in PERIODS]] for _, row in table.iterrows()]
        out += block(f"先に決めた確かめの、もう見た3期間の値（発走 {minutes} 分前。条件の値は、残りとの回収率の差）", ["確かめ", "数えたもの（当たり・組・レース）", *PERIODS], rows)
    return out


def needed(bets: pd.DataFrame, powers: tuple[float, ...] = (1.1, 1.2), ratios: tuple[float, ...] = (1.25, 1.5, 1.75)) -> list[str]:
    """これから何レースたまれば、何が言えるか。"""
    races, rows = bought.per_race(bets), []
    year, market = a_year(races), bets.loc[bets["stake"] > 0, "close"].sum() / len(races)
    for title, months in (("3か月", 3), ("半年", 6), ("1年", 12), ("2年", 24), ("3年", 36)):
        count = round(year * months / MONTHS_A_YEAR)
        worlds = [outlook.paybacks(races, count, power) for power in powers]
        rows.append([title, count, *[f"{span(*np.quantile(world, [.025, .975]))}（{pct((world < 1).mean(), 0)}）" for world in worlds], f"{market * count:.0f}", *[pct(outlook.seen_by_hits(market * count, ratio), 0) for ratio in ratios]])
    return block("何レースたまれば、何が言えるか", ["たまった長さ", "買ったレース", *[f"実力が {power:.0%} のとき、回収率の95%の幅（100%を切る割合）" for power in powers], "締め切りの市場が見込む当たり", *[f"本当は市場の {ratio} 倍当たるとき、「市場より当たる」と言える割合" for ratio in ratios]], rows)


def main() -> None:
    common.lower_priority()
    kept.use()
    tables = {minutes: closing.attach(bought.bets(minutes), minutes) for minutes in (last.MINUTES, last.SECOND)}
    wide = {minutes: everything(minutes) for minutes in tables}
    main_bets = tables[last.MINUTES]
    lines = ["## 付表1: 3期間の成績", "", *whole(tables), "## 付表2: 最後の期間が高かった理由（発走 14 分前）", "", *why(main_bets), *sizes(main_bets), *closed(main_bets), *biggest(main_bets), *luck(main_bets), "## 付表3: 利益のもと", ""]
    lines += [line for minutes, bets in tables.items() for line in source(wide[minutes], bets, minutes) + unpopular(wide[minutes], minutes) + favourites(wide[minutes], minutes) + raised(bets, minutes)] + reason(main_bets)
    lines += ["## 付表4: 券種ごと", "", *kinds(main_bets), "## 付表5: 条件ごと", "", *[line for minutes, bets in tables.items() for line in conditions(bets, minutes)]]
    lines += ["## 付表6: 細かい内訳（発走 14 分前）", "", *details(main_bets), *calendar(tables, "月", lambda date: date[:7]), *calendar(tables, "四半期", quarter_of), "## 付表7: 連敗と落ち込み", "", *[line for minutes, bets in tables.items() for line in flow(bets, minutes)], *future(bought.per_race(main_bets))]
    lines += ["## 付表8: これからの確かめ", "", *later(tables, wide), *needed(main_bets)]
    head = ["# ばんえい: 有力候補の付表", "", "`n31_analysis.py` が作る表。読み方と結論は `13-有力候補の分析.md`。どの期間も、もう見た期間（これからの成績の約束ではない）。1点 100 円。", ""]
    (runs.FOLDER / "13-有力候補の付表.md").write_text("\n".join([*head, *lines]), encoding="utf-8", newline="\n")
    print("書きました", len(lines), file=sys.stderr)


if __name__ == "__main__":
    main()
