"""「割安な馬（◎）と1番人気（○）がそろって来る」のは本当のくせか、たまたまかを確かめる。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/kochi/k29_pairing.py"

決めた方式も2頭軸の案も、2頭がそろう回数で成績が決まる。次の6つを数える。
1. 同じレース・同じ2頭（買う時刻に選んだ ◎ と ○）で、そろった回数を、いくつかの見込み（買う時刻の予想・売れ方だけ・締め切りの市場・締め切りの予想）と比べる。
2. ◎ を決める予想やオッズを替えて2頭を選び直したときも、見込みより多くそろうか。
3. 1番人気と、割安な順の1〜8位のそれぞれの組。割安1位との組だけが飛び抜けているのか。
4. 堅いレースと荒れるレースが混じっていると見たら（strength_mix.py）、説明できるか。
5. 高知のファイナル以外のレースでも、見込みより多くそろうか（締め切りのオッズの版。高知の全レースで学んだ予想）。
6. この多さが本物だとして、続くレースで見分けるのに、何レース要るか。
締め切りのオッズは、くせがあるかを見るためだけに使う。出力は kochi/改善-軸のそろい方.md。
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import here  # noqa: E402
import cases as case_table  # noqa: E402
import common  # noqa: E402
import evaluate_final  # noqa: E402
import few_horses  # noqa: E402
import final_fit  # noqa: E402
import informed  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pool_price  # noqa: E402
import seen_periods  # noqa: E402
import signs  # noqa: E402
import stage_model  # noqa: E402
import strength_mix  # noqa: E402
import tally  # noqa: E402
from cases import Case  # noqa: E402

MINUTES = (14, 12)
YEARS = range(2018, 2027)
KEPT = seen_periods.WORK / "そろい方-高知全部.parquet"
SMALLEST = 6                 # これより少ない頭数のレースは数えない
SCOPES = (*seen_periods.PERIODS, "全部")


def together(order: np.ndarray, one: int, other: int) -> float:
    """2頭がどちらも3着以内で、どちらかが1着になる確率。"""
    return float(order[one, other].sum() + order[other, one].sum() + order[one, :, other].sum() + order[other, :, one].sum())


def came(case: Case, one: int, other: int) -> bool:
    return {one, other} <= set(case.finish) and case.finish[0] in (one, other)


def closing_share(case: Case) -> np.ndarray:
    """締め切りの単勝の売れ方（確定オッズの逆数の割合）。"""
    price = np.nan_to_num(case.final["単勝"])
    share = np.where(price > 0, 1.0 / np.where(price > 0, price, 1.0), 0.0)
    return np.clip(share / share.sum(), 1e-6, None)


def only_market(share: np.ndarray) -> np.ndarray:
    """売れ方だけから出した着順の確率（予想の材料を使わない）。"""
    return pool_price.order_share(share, np.ones(3))


WAYS: dict[str, Callable[[Case], np.ndarray]] = {
    "買う時刻の予想（決めた方式）": lambda case: case.view.order,
    "買う時刻の単勝の売れ方だけ": lambda case: only_market(case.view.share),
    "締め切りの単勝の売れ方だけ": lambda case: only_market(closing_share(case)),
    "締め切りの3連単の市場": lambda case: case_table.close_chance(case, "3連単"),
    "締め切りの予想（材料＋締め切りの単勝）": lambda case: informed.order_of(case.view),
}


def at_buying(case: Case) -> tuple[int, int]:
    """買う時刻の ◎ と ○。"""
    return few_horses.cheap_order(case.view)[0], case.view.favorite


def at_rank(place: int) -> Callable[[Case], tuple[int, int]]:
    """買う時刻の、割安な順の ``place`` 位（1〜）と1番人気。"""
    return lambda case: (few_horses.cheap_order(case.view)[place - 1], case.view.favorite)


def at_closing(case: Case) -> tuple[int, int]:
    """同じ決め方を、締め切りの売れ方と締め切りの予想でしたときの2頭。"""
    return pick(closing_share(case), informed.order_of(case.view))


def pick(share: np.ndarray, order: np.ndarray) -> tuple[int, int]:
    rank = pd.Series(-share).rank(method="first").to_numpy()
    inside = (rank >= few_horses.LOW) & (rank <= few_horses.HIGH)
    return int(np.argmax(np.where(inside, order.sum(axis=(1, 2)) / share, -1.0))), int(np.argmin(rank))


def every_race_orders(minutes: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """高知の全レースで学んだだけの予想（ファイナルに合わせていないもの）の着順の確率: 買う時刻のオッズの版と、締め切りのオッズの版。"""
    data = final_fit.Data((minutes,), "最後", seen_periods.END)
    made = []
    for rows in (data.applied[minutes], data.learn[data.learn["is_target"]]):
        parts = [data.prior(start, evaluate_final.NAMES).scores(rows[rows["race_date"].str[:4] == start[:4]]) for start in informed.STARTS]
        made.append({race: part.set_index("horse_no") for race, part in pd.concat(parts, ignore_index=True).groupby("race_id")})
    return made[0], made[1]


def order_from(scores: dict[str, pd.DataFrame], case: Case) -> np.ndarray:
    part = scores[case.view.race_id].reindex(case.view.numbers)
    return stage_model.order_from_scores(*[part[stage].to_numpy() for stage in ("s1", "s2", "s3")])


def other_picks(minutes: int, table: list[Case]) -> list[list[str]]:
    """◎ を決める予想と、使うオッズを替えたとき。"""
    now, closed = every_race_orders(minutes)
    ways = ["締め切りの3連単の市場", "締め切りの予想（材料＋締め切りの単勝）"]
    chosen = {f"決めた方式（ファイナルに合わせた予想・{minutes}分前のオッズ）": at_buying, f"高知の全レースで学んだだけの予想・{minutes}分前のオッズ": lambda case: pick(case.view.share, order_from(now, case)),
              "ファイナルに合わせた予想・締め切りのオッズ": at_closing, "高知の全レースで学んだだけの予想・締め切りのオッズ": lambda case: pick(closing_share(case), order_from(closed, case))}
    out = []
    for name, choose in chosen.items():
        rows = pairs(table, choose, ways)
        market, better = lines_of(rows, ways)
        popularity = np.mean([case.view.rank[choose(case)[0]] for case in table if case.finish is not None])
        out.append([name, f"{popularity:.1f}", *better[1:], market[-1]])
    return out


def pairs(table: list[Case], choose: Callable[[Case], tuple[int, int]], ways: list[str]) -> pd.DataFrame:
    """1レース1行: 期間・選んだ2頭・そろったか・見込みごとの確率。"""
    rows = []
    for case in table:
        if case.finish is None:
            continue
        two = choose(case)
        rows.append({"race_id": case.view.race_id, "期間": case.period, "2頭": two, "そろった": came(case, *two), **{way: together(WAYS[way](case), *two) for way in ways}})
    return pd.DataFrame(rows)


def ratio(rows: pd.DataFrame, by: str) -> tuple[int, float, float]:
    """そろった回数・見込みの回数・誤差の何倍か。"""
    hits, hope = int(rows["そろった"].sum()), float(rows[by].sum())
    return hits, hope, (hits - hope) / float(np.sqrt((rows[by] * (1 - rows[by])).sum()))


def lines_of(rows: pd.DataFrame, ways: list[str]) -> list[list[str]]:
    out = []
    for way in ways:
        cells = [ratio(rows if scope == "全部" else rows[rows["期間"] == scope], way) for scope in SCOPES]
        out.append([way, f"{cells[-1][0]}", f"{cells[-1][1]:.1f}", *[f"{hits / hope:.2f}（{times:+.1f}）" for hits, hope, times in cells]])
    return out


HEAD = ["見込みの出し方", "そろった回数", "見込みの回数", *[f"{scope}の比（誤差の何倍か）" for scope in SCOPES]]


def rank_lines(table: list[Case]) -> list[list[str]]:
    """1番人気と、割安な順のそれぞれの馬の組。"""
    ways, out = ["締め切りの3連単の市場", "締め切りの予想（材料＋締め切りの単勝）"], []
    for place in range(1, 9):
        rows = pairs([case for case in table if len(few_horses.cheap_order(case.view)) >= place], at_rank(place), ways)
        first, *cells = lines_of(rows, ways)
        out.append([f"1番人気 × 割安{place}位", first[1], first[-1], *cells[0][2:]])
    return out


def needed_line(name: str, parts: list[pd.DataFrame], by: str) -> list[str]:
    """1つの見方（何組かをまとめて数える）の、そろった回数の比・100 レースでの誤差・見分けるのに要るレース数。"""
    races, some = len(parts[0]), pd.concat(parts, ignore_index=True)
    hits, hope, _ = ratio(some, by)
    error = float(np.sqrt((some[by] * (1 - some[by])).sum() / races)) / (hope / races)          # 1レースあたりの、比の誤差
    return [name, f"{hits}", f"{hope:.1f}", f"{hits / hope:.2f}", f"±{2 * error / np.sqrt(signs.YEAR):.2f}", f"約 {(2 * error / (hits / hope - 1)) ** 2:,.0f}"]


def needed_lines(table: list[Case]) -> list[list[str]]:
    by = "締め切りの予想（材料＋締め切りの単勝）"
    parts = [pairs(table, at_rank(place), [by]) for place in (1, 2, 3)]
    return [needed_line("1番人気 × 割安1位（◎）", parts[:1], by), needed_line("1番人気 × 割安1〜3位（3組の合計）", parts, by)]


NEEDED_HEAD = ["見るもの", "そろった回数", "見込みの回数", "比", f"{signs.YEAR} レースでの誤差の2倍の幅", "ずれが誤差の2倍になるレース数（この比が本物なら）"]


def mixed(table: list[Case]) -> list[str]:
    """堅いレースと荒れるレースが混じっていると見たときの、当たり具合とそろう見込み。"""
    share, gains = strength_mix.compared(table)
    some = [(together(strength_mix.order_of(case, share), *at_buying(case)), came(case, *at_buying(case))) for case in table if case.finish is not None]
    hits, hope, times = ratio(pd.DataFrame(some, columns=["見込み", "そろった"]), "見込み")
    told = "・".join(f"{times_of:g}倍 {weight:.0%}" for times_of, weight in zip(strength_mix.TIMES, share) if weight >= 0.01)
    return ["予想の強さ（馬どうしの差）の倍率がレースごとに違うと見て、混ざり方を「作る」だけで学んだ。", "", f"- 学んだ混ざり方: {told}", f"- 着順の当たり具合の、今の予想との差（1レースあたり。かっこは誤差の何倍か）: " + "・".join(f"{scope} {gain}" for scope, gain in zip(SCOPES, gains)),
            f"- この見方での、2頭がそろう見込み: {hope:.1f} 回（実際 {hits} 回。比 {hits / hope:.2f}、誤差の {times:+.1f} 倍）", ""]


def every_race() -> pd.DataFrame:
    """高知の全レースを、締め切りのオッズの版の予想で（年ごとに、それより前だけで学ぶ）。1回作ったら使い回す。"""
    if KEPT.exists():
        return pd.read_parquet(KEPT).rename(columns={"race": "race_id", "near": "そろった", "enear": "予想"})[["race_id", "年", "final", "そろった", "予想"]]
    data, rows = final_fit.Data(()), []
    for year in YEARS:
        prior = data.prior(f"{year}-01-01", evaluate_final.NAMES)
        now = data.learn[data.learn["race_date"].str[:4] == str(year)].reset_index(drop=True)
        now[["s1", "s2", "s3"]] = prior.scores(now)[["s1", "s2", "s3"]].to_numpy()
        rows += [found for race, part in now.groupby("race_id", sort=False) if (found := one_race(race, year, part))]
    pd.DataFrame(rows, columns=["race", "年", "final", "near", "enear"]).to_parquet(KEPT, index=False)
    return every_race()


def one_race(race: str, year: int, part: pd.DataFrame) -> tuple | None:
    place = part["finish"].to_numpy(float)
    if len(part) < SMALLEST or sorted(place[place <= 3].tolist()) != [1, 2, 3]:
        return None
    order = stage_model.order_from_scores(*[part[name].to_numpy() for name in ("s1", "s2", "s3")])
    cheap, favorite = pick(np.exp(part["lm"].to_numpy()), order)
    both = place[cheap] <= 3 and place[favorite] <= 3 and min(place[cheap], place[favorite]) == 1
    return race, year, bool(part["is_target"].iloc[0]), bool(both), together(order, cheap, favorite)


def other_lines(rows: pd.DataFrame) -> list[list[str]]:
    out = []
    for name, part in [("全部（2018〜2026-03）", rows), *[(f"　うち {year} 年", some) for year, some in rows.groupby("年")]]:
        hits, hope, times = ratio(part, "予想")
        out.append([name, f"{len(part):,}", f"{hits:,}", f"{hope:,.1f}", f"{hits / hope:.2f}（{times:+.1f}）"])
    return out


def main() -> None:
    common.lower_priority()
    seen_periods.read_opened()
    ways = list(WAYS)
    text = ["# 割安な馬と1番人気は、見込みより多くそろって来ているか", "", "「そろう」= ◎（割安1位）と ○（1番人気）がどちらも3着以内で、どちらかが1着。決めた方式の3連単が当たるための条件。比が 1.00 なら見込みどおり。かっこは誤差の何倍か（2倍を超えると、偶然とは言いにくい）。どれも、もう見た期間。", ""]
    for minutes in MINUTES:
        table = tally.load(minutes)
        rows = pairs(table, at_buying, ways)
        text += [f"## 発走 {minutes} 分前に選んだ2頭（{len(rows)} レース。どの行も、同じレースの同じ2頭）", "", common.table(HEAD, lines_of(rows, ways)), ""]
        text += [f"### ◎ を決める予想や、使うオッズを替えて選び直したら", "", "見込みは締め切りの予想。右の端だけ、締め切りの3連単の市場との比。", "", common.table(["◎ の決め方", "◎ の平均の人気", *HEAD[1:], "3連単の市場との比"], other_picks(minutes, table)), ""]
        if minutes != MINUTES[0]:
            continue
        text += ["## 1番人気と、割安な順のそれぞれの馬の組（どちらも3着以内で、どちらかが1着）", "", common.table(["組", "そろった回数", "締め切りの3連単の市場との比", "締め切りの予想の見込みの回数", *[f"{scope}の比（誤差の何倍か）" for scope in SCOPES]], rank_lines(table)), "",
                 "## 続くレースで見分けるのに、何レース要るか", "", common.table(NEEDED_HEAD, needed_lines(table)), "",
                 "## 堅いレースと荒れるレースが混じっていると見たら、説明できるか", "", *mixed(table)]
    others = every_race()
    text += ["## 高知のファイナル以外の全レース（締め切りのオッズの版。高知の全レースで学んだ予想の見込みとの比べ）", "", common.table(["年", "レース", "そろった回数", "見込みの回数", "比（誤差の何倍か）"], other_lines(others[~others["final"]])), "",
             "「割安な馬と1番人気はそろいやすい」という決まったくせがあるなら、◎ の決め方を替えても、ほかのレースでも、締め切りの予想との比が1より大きくなるはず。", ""]
    (here.OUT / "改善-軸のそろい方.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
