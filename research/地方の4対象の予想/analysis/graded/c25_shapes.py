"""型に合わせた買い方（g_shapes.py）の成績を、4つの期間で比べる。

    python c25_shapes.py 14
    python c25_shapes.py 12

どの形も全レースで買う（形の買い目が無いレースは、決めた方式の複勝1点 100 円）。出力は graded/24-型に合わせた買い方-<時刻>分前.md と data/shapes-<時刻>.csv。
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

import g_common as g
import g_points as points
import g_shapes
from c22_boards import KEYS, PERIODS, Seen
from g_common import base, common
from g_field import Field


def rough_line() -> float:
    return json.loads((base.DATA / "notice-roughness.json").read_text(encoding="utf-8"))[base.GRADED][1]


def fields(seen: Seen) -> list[Field]:
    distance = seen.races.set_index("race_id")["distance"].to_dict()
    return [Field.of(race, part, distance[race]) for race, part in seen.horses.groupby("race_id", sort=False)]


def settled(bets: list[tuple], board: pd.DataFrame) -> pd.DataFrame:
    """買い目（race_id, 券種, a, b, c, 円）に、組の表の精算を付ける。金額は 100 円の倍数。"""
    table = pd.DataFrame(bets, columns=[*KEYS, "yen"]).merge(board, on=KEYS, how="left")
    if table["stake"].isna().any():
        raise ValueError(f"組の表に無い買い目: {table[table['stake'].isna()].head(3).to_dict('records')}")
    times = table["yen"] / 100
    return table.assign(stake=table["stake"] * times, paid=table["paid"] * times)


def bets_of(name: str, seen: Seen, board: pd.DataFrame, line: float) -> pd.DataFrame:
    make = g_shapes.shapes(line)[name]
    return settled([(field.race_id, *bet) for field in fields(seen) for bet in make(field)], board)


def kind_line(value: dict[str, float]) -> str:
    return f"{common.pct(value['的中率'], 0)}・{points.cell(value)}"


def typed_only(bets: pd.DataFrame, seen: Seen) -> dict[str, str]:
    """形が自分の買い目を出したレースだけの回収率（埋めた分を除く）と、当たったレースの数。"""
    out = {}
    for period in PERIODS:
        part = bets[bets["period"] == period]
        per = part.groupby("race_id")[["stake", "paid"]].sum()
        out[period] = "－" if not len(per) else f"{common.pct(per['paid'].sum() / max(per['stake'].sum(), 1), 0)}（{len(per)}レース・当たり{int((per['paid'] > 0).sum())}）"
    return out


def main() -> None:
    common.lower_priority()
    moment = sys.argv[1]
    seen, line = Seen.read(moment), rough_line()
    now = points.current(seen, moment)
    rows, shown, alone = [], [], []
    for name in g_shapes.shapes(line):
        bets = bets_of(name, seen, seen.board, line)
        found = points.periods(bets, seen, now)
        rate = min(points.RATE[ticket] for ticket in bets["ticket"].unique())          # 混ざる形は、いちばん低い券種の払戻率で見る（案の決め方）
        rows += [{"形": name, "率": rate, "期間": period, **value} for period, value in found.items()]
        shown.append([name, f"{np.mean([found[period]['点数'] for period in PERIODS[1:]]):.1f}", *[kind_line(found[period]) for period in PERIODS], common.pct(found["作る"]["当たっても赤字"], 0), common.pct(min(found[period]["回収率"] for period in PERIODS[1:]))])
        only = typed_only(bets, seen)
        alone.append([name, *[only[period] for period in PERIODS]])
    pd.DataFrame(rows).to_csv(g.DATA / f"shapes-{moment}.csv", index=False, encoding="utf-8-sig")
    base_line = points.periods(now, seen, now)
    lines = [f"# 型に合わせた買い方の比べ（発走 {moment} 分前）", "", f"- {len(shown)} 形。どの形も全レースで買う。型に当てはまらないレースは決めた方式の複勝1点。どの期間も、もう見た期間（型そのものも、4つの期間を全部見て見つけた）。",
             "- 欄は 的中率・回収率（95%の幅・払戻の上位5件を除いた回収率）。", "", common.table(["形", "点数", *PERIODS, "当たっても赤字（作る）", "作る・選ぶ・最後のいちばん悪い回収率"],
             [["決めた方式（複勝1点）", "1.0", *[kind_line(base_line[period]) for period in PERIODS], "0%", common.pct(min(base_line[period]["回収率"] for period in PERIODS[1:]))], *shown]), "",
             "## 形が自分の買い目を出したレースだけ（複勝1点で埋めた分を除く）", "", common.table(["形", *PERIODS], alone), ""]
    g.write(g.OUT / f"24-型に合わせた買い方-{moment}分前.md", lines)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
