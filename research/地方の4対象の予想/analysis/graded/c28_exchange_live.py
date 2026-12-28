"""有望に見えた2つの形（型を入れた確率の複勝1点・枠連3点）を、対象の外のレース（条件交流・準重賞・特別）の発走前オッズで確かめる。

    python c28_exchange_live.py 表          # 元DB の写しと、手元の発走前オッズの元ファイルから、表を graded/data/条件交流/ に作る（取り寄せはしない）
    python c28_exchange_live.py 成績        # 14 分前と 12 分前で数える

合否の決まりは docs/交流重賞の重点改善-先に決めたこと.md（数える前に書いた）。共有の表は書き換えない。出力は graded/27-有望な形の確かめ-条件交流.md。
"""

from __future__ import annotations

import sys
from pathlib import Path

import duckdb
import pandas as pd

import c24_points
import c27_typed
import g_common as g
import g_points as points
from c22_boards import KEYS, Seen, build
from g_common import base, common

sys.path.append(str(Path(__file__).resolve().parents[1] / "audit"))

import b01_extract  # noqa: E402
import b03_snapshots  # noqa: E402
import opened  # noqa: E402
import targets  # noqa: E402

FOLDER = g.DATA / "条件交流"
FIRST = "2024-01-01"
PERIODS = ("作る", "選ぶ", "最後")
COUNT = 3


def chosen_races(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """対象の外の、出馬表に中央の馬がいる平地のレース。部品が対象の名前で引くので、この置き場の中だけ「交流重賞」の名前を付ける。"""
    races = b01_extract.races(con)
    stakes = races["grade"].isin([*targets.EXCHANGE_GRADES, *targets.STAKES_GRADES])
    part = races[races["venue"].between("30", "61") & (races["jra_horses"] > 0) & ~stakes & (races["date"] >= FIRST)]
    return part.assign(before=part["target"], target=base.GRADED).reset_index(drop=True)


def make_tables() -> None:
    con = duckdb.connect(str(base.NV_COPY), read_only=True)
    con.execute("SET threads = 4")
    races = chosen_races(con)
    FOLDER.mkdir(parents=True, exist_ok=True)
    base.DATA = FOLDER
    races.to_parquet(FOLDER / "races.parquet", index=False)
    chosen = set(races["race_id"])
    for name, extract in (("entries", b01_extract.entries), ("payouts", b01_extract.payouts), ("refunds", b01_extract.refunds), ("sold", b01_extract.sold)):
        table = extract(con)
        table[table["race_id"].isin(chosen)].reset_index(drop=True).to_parquet(FOLDER / f"{name}.parquet", index=False)
    b01_extract.final_odds(con, races)
    con.close()
    for spec in ("0B41", "0B42"):
        plan = b03_snapshots.plan(races, spec)
        table = pd.DataFrame(b03_snapshots.read((spec, list(plan[["race_id", "key", "post"]].itertuples(index=False, name=None)))), columns=["race_id", "which", "minutes_before", "raw"])
        last = table["race_id"].str[:8] >= base.FINAL_FROM.replace("-", "")
        for name, part in (("", table[~last]), ("-最後", table[last])):
            part.to_parquet(FOLDER / f"raw-{spec}{name}.parquet", index=False)
        print(spec, table["race_id"].nunique(), "レース")
    print(len(races), "レース", races["before"].value_counts().to_dict())


def shapes(seen: Seen, board: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """確かめる形と、比べる相手。``board`` は型を入れた確率の組の表。"""
    plain = c24_points.lined(points.marked(seen), "枠連")["確率の順"]
    mine = Seen(seen.races, seen.horses, board)
    marked = points.marked(mine)
    place, frame = c24_points.lined(marked, "複勝")["確率の順"], c24_points.lined(marked, "枠連")["期待値の順"]
    return {"決めた方式の複勝1点": points.place_rule(seen.board)[1], "形 A: 型を入れた確率の複勝1点": place[place["n"] <= 1],
            "枠連3点（単勝の売れ方だけの確率の順）": plain[plain["n"] <= COUNT], "形 B: 枠連3点（型を入れた確率 × オッズの順）": frame[frame["n"] <= COUNT]}


def scored(bets: pd.DataFrame, races: pd.DataFrame) -> dict[str, float]:
    """買えるレースだけの成績（枠連を売っていないレースは数えない）。"""
    part = races[races["race_id"].isin(set(bets["race_id"]))]
    return points.measure(bets, part, bets.iloc[:0])


def judged(found: dict[str, dict[str, float]]) -> list[str]:
    values = {name: value["回収率"] for name, value in found.items()}
    now, mine, plain, frame = list(values.values())
    return [f"- 形 A: {common.pct(mine)}、決めた方式 {common.pct(now)}。**{'支えがある' if mine >= now else '支えが無い'}**", f"- 形 B: {common.pct(frame)}、比べる相手 {common.pct(plain)}・払戻率 75%。**{'支えがある' if frame >= max(plain, 0.75) else '支えが無い'}**"]


def main_scores() -> None:
    opened.confirm(base.GRADED)
    shared, lines = base.DATA, ["# 有望な形の確かめ: 対象の外のレースの発走前オッズ", "", "- 中央の馬が出た条件交流・準重賞・特別。交流重賞で選んだ2つの形だけを、決まりを先に書いてから数えた。1点 100 円。オッズの使えないレースは入れない。", ""]
    for moment in ("14", "12"):
        base.DATA = shared
        found = c27_typed.models(c27_typed.graded_rows(Seen.read(moment)))
        base.DATA = FOLDER
        whole = build(moment, PERIODS, ())
        races = whole.races[whole.races["usable"]].reset_index(drop=True)
        seen = Seen(races, whole.horses, whole.board)
        table = c27_typed.boards(c27_typed.graded_rows(seen), found)[1]
        board = seen.board.merge(table, on=KEYS, how="left").drop(columns="p").rename(columns={"p2": "p"})
        made = shapes(seen, board)
        total = {name: scored(bets, races) for name, bets in made.items()}
        rows = [[name, value["レース"], f"{value['点数']:.1f}", value["当たり"], common.pct(value["的中率"]), points.cell(value), *[points.cell(scored(made[name], races[races["date"].str[:4] == year]), False) for year in ("2024", "2025", "2026")]] for name, value in total.items()]
        lines += [f"## 発走 {moment} 分前（{len(races)} レース）", "", common.table(["形", "レース", "点数", "当たり", "的中率", "回収率（95%の幅・上位5件除き）", "2024年", "2025年", "2026年"], rows), "", *judged(total), ""]
    g.write(g.OUT / "27-有望な形の確かめ-条件交流.md", lines)
    print("\n".join(lines))


if __name__ == "__main__":
    common.lower_priority()
    {"表": make_tables, "成績": main_scores}[sys.argv[1]]()
