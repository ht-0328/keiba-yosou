"""枠連・枠単を「材料＋市場」の確率 × 払戻の見込みで買う形を、レースごとの点数を絞って確かめる。

    uv run python "research/地方の4対象の予想/analysis/pools/c15_frame_bets.py" 14

- c07 で、南関東の枠連・枠単だけが、作る・選ぶの両方で 100% 前後だった。ここでは、実際に買える形（1レース何点まで）にして、成績の項目を全部出す。
- 比べる形: 券種（枠連／枠単／両方）× 期待値の線 × 1レースの点数の上限。期待値の高い順に買う。
- 選び方の約束（数える前に決めた）: 14 分前・「作る」で、購入率 20% 以上の形のうち「払戻の上位5件を除いた回収率」がいちばん高い形を1つ選ぶ。「選ぶ」と 12 分前は、その形の答え合わせにだけ使う。
- 高知ファイナルと交流重賞は「作る」に材料の予想が無いので、南関東で選んだ形をそのまま当てる（枠単の発売が無ければ枠連だけになる）。
出力: 枠の買い方-K<分>.csv、枠の買い方-選んだ形-K<分>.md（report の全項目）。
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pool_paths  # noqa: E402
import base  # noqa: E402
import c07_value as value  # noqa: E402
import common  # noqa: E402
import money  # noqa: E402
import pool_deck  # noqa: E402
import pool_market  # noqa: E402
import pool_order  # noqa: E402
import report  # noqa: E402

FORMS = {"枠連": ("枠連",), "枠単": ("枠単",), "枠連＋枠単": ("枠連", "枠単")}
LINES, CAPS = (1.0, 1.1, 1.2, 1.3), (1, 2, 3, 5)
FEWEST_SHARE = 0.2
SOUTH = "南関東"


def candidates(target: str, minutes: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(枠の組の表（期待値つき）, 予想できたレースの表)。"""
    deck = pool_deck.load(target, minutes)
    saved = pool_market.table(target, minutes)
    live, market = value.grid_of(deck, saved, "p_live"), value.grid_of(deck, saved, "p_market")
    win = value.materials(deck, minutes, live, market)
    parts = []
    for ticket in base.FRAME_TICKETS:
        path = pool_paths.DATA / f"payout-{target}-K{minutes}-{ticket}.parquet"
        if not path.exists():
            continue
        table = pd.read_parquet(path)
        table["race"] = pd.Index(deck.race_id).get_indexer(table["race_id"])
        table = table[(win[table["race"].to_numpy()] > 0).any(axis=1)].sort_values("race", kind="stable").reset_index(drop=True)
        table["p"] = value.probability(ticket, table, win, deck, pool_order.powers()[target])
        table = table[table["p"] >= value.LOWEST_P[ticket]]
        parts.append(table.assign(ticket=ticket, value=table["p"] * table["payout_hat"]))
    known = pd.DataFrame({"race_id": deck.race_id, "date": deck.date})[(win > 0).any(axis=1)]
    return pd.concat(parts, ignore_index=True), known


def choose(table: pd.DataFrame, form: str, line: float, cap: int) -> pd.DataFrame:
    """期待値の線を超えた組を、レースごとに高い順に cap 点まで。"""
    keep = table[table["ticket"].isin(FORMS[form]) & (table["value"] >= line)].sort_values(["race_id", "value"], ascending=[True, False], kind="stable")
    keep = keep[keep.groupby("race_id").cumcount() < cap]
    return keep.assign(c=0, stake=100)[["race_id", "ticket", "a", "b", "c", "stake", "value"]]


def races_of(target: str, period: str) -> pd.DataFrame:
    races = pd.read_parquet(base.DATA / "races.parquet")
    first, end = base.PERIODS[target][period]
    return races[(races["target"] == target) & (races["date"] >= first) & (races["date"] < end)].reset_index(drop=True)


def counted(title: str, target: str, period: str, bets: pd.DataFrame, known: pd.DataFrame, book: money.Book) -> report.Result:
    races = races_of(target, period)
    inside = bets[bets["race_id"].isin(set(races["race_id"]))].drop(columns="value")
    return report.evaluate(title, races, inside, book, set(races["race_id"]) - set(known["race_id"]))


def chosen_form(rows: pd.DataFrame) -> tuple[str, float, int]:
    made = rows[(rows["期間"] == "作る") & (rows["購入率"] >= FEWEST_SHARE)]
    best = made.loc[made["払戻の上位5件を除いた回収率"].idxmax()]
    return best["券種の形"], float(best["線"]), int(best["点数の上限"])


def compared(table: pd.DataFrame, known: pd.DataFrame, minutes: int, book: money.Book) -> pd.DataFrame:
    """南関東で、全部の形の成績（作る・選ぶ）。"""
    rows = []
    for form, line, cap in itertools.product(FORMS, LINES, CAPS):
        bets = choose(table, form, line, cap)
        rows += [{"対象": SOUTH, "分前": minutes, "券種の形": form, "線": line, "点数の上限": cap, "期間": period, **counted(form, SOUTH, period, bets, known, book).values} for period in ("作る", "選ぶ")]
        print(form, line, cap, flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    common.lower_priority()
    minutes, book = int(sys.argv[1]), money.Book.read()
    table, known = candidates(SOUTH, minutes)
    path = pool_paths.REPORT / f"枠の買い方-K{minutes}.csv"
    if "表だけ" not in sys.argv:          # 形の比べは時間がかかるので、選んだ形の表だけを作り直せるようにする
        compared(table, known, minutes, book).to_csv(path, index=False, encoding="utf-8-sig")
    # 形は 14 分前の「作る」で1つに決め、12 分前もその形で数える
    form, line, cap = chosen_form(pd.read_csv(pool_paths.REPORT / "枠の買い方-K14.csv", encoding="utf-8-sig"))
    print("選んだ形:", form, line, cap)
    texts = [f"# 枠の買い方（{minutes} 分前）: {form}・期待値 {line} 以上・1レース {cap} 点まで\n"]
    for target, periods in ((SOUTH, ("作る", "選ぶ")), ("高知ファイナル", ("選ぶ",)), ("交流重賞", ("選ぶ",))):
        if target != SOUTH:
            table, known = candidates(target, minutes)
        bets = choose(table, form, line, cap)
        texts += [f"## {target}\n", report.markdown([counted(period, target, period, bets, known, book) for period in periods])]
    (pool_paths.REPORT / f"枠の買い方-選んだ形-K{minutes}.md").write_text("\n".join(texts), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
