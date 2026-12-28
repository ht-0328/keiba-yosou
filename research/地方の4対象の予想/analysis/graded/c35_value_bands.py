"""期待値（当たる見込み × 買う時刻のオッズ）が高い組ほど、本当によく戻っているかを数える。

    python c35_value_bands.py          # 先に c28_exchange_live.py 表 が要る

買う時刻のオッズが見える券種（単勝・複勝・枠連・馬連）だけ。そのレースでいちばん当たりやすい組の3分の1 以上の見込みがある組に限る。
交流重賞の3つの期間と、対象の外のレース（条件交流・準重賞・特別、2024 年から）を並べる。出力は graded/33-期待値の帯.md。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import c27_typed
import g_common as g
from c22_boards import KEYS, Seen, build, opened
from c24_points import FLOOR
from c28_exchange_live import FOLDER
from g_common import base, common

TICKETS = ("単勝", "複勝", "枠連", "馬連")
GROUPS = ("作る", "選ぶ", "最後", "対象の外")
EDGES = (0, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, np.inf)
CHANCES = (("売れ方だけの確率", "p"), ("型を入れた確率", "p2"))
FEWEST = 10


def combined(moment: str) -> pd.DataFrame:
    """交流重賞と対象の外の、組の表（2通りの確率つき）。"""
    shared, seen = base.DATA, Seen.read(moment)
    models = c27_typed.models(c27_typed.graded_rows(seen))
    graded = seen.board.merge(c27_typed.boards(c27_typed.graded_rows(seen), models)[1], on=KEYS, how="left")
    base.DATA = FOLDER
    other = build(moment, GROUPS[:3], ())
    outside = other.board.merge(c27_typed.boards(c27_typed.graded_rows(other), models)[1], on=KEYS, how="left").assign(period=GROUPS[3])
    base.DATA = shared
    both = pd.concat([graded, outside], ignore_index=True)
    return both[both["ticket"].isin(TICKETS) & both["seen"].notna() & (both["stake"] > 0)]


def band_rows(table: pd.DataFrame, column: str) -> tuple[list[list[object]], int, int]:
    """帯ごとの回収率。1.0 以上の帯のうち、4つとも 100% を超えた帯の数も返す。"""
    likely = table[table["p"] >= FLOOR * table.groupby("race_id")["p"].transform("max")]
    band = pd.cut(likely[column] * likely["seen"], EDGES, right=False, labels=False)
    rows, good, high = [], 0, 0
    for at, (low, top) in enumerate(zip(EDGES, EDGES[1:])):
        parts = [likely[(band == at) & (likely["period"] == name)] for name in GROUPS]
        backs = [part["paid"].sum() / part["stake"].sum() if len(part) >= FEWEST else np.nan for part in parts]
        rows.append([f"{low:.2f}〜" if np.isinf(top) else f"{low:.2f}〜{top:.2f}", *["－" if back != back else f"{common.pct(back, 0)}（{len(part)}点・当たり{int((part['paid'] > 0).sum())}／見込み{part[column].sum():.0f}）" for back, part in zip(backs, parts)]])
        high += low >= 1
        good += low >= 1 and all(back > 1 for back in backs)
    return rows, good, high


def main() -> None:
    common.lower_priority()
    opened.confirm(base.GRADED)
    lines = ["# 期待値が高い組ほど、よく戻っているか", "", "- 期待値 = 当たる見込み × 買う時刻に見えていたオッズ。見込みどおりなら、1.00 以上の帯は 100% を超えるはず。", f"- 欄は 回収率（点数・当たり／当たりの見込み）。{FEWEST} 点より少ない欄は出さない。「対象の外」は、中央の馬が出た条件交流・準重賞・特別（2024 年から）。", ""]
    good = high = 0
    for moment in ("14", "12"):
        table = combined(moment)
        for ticket in TICKETS:
            for title, column in CHANCES:
                rows, one, many = band_rows(table[table["ticket"] == ticket], column)
                good, high = good + one, high + many
                lines += [f"## {ticket}・{title}・発走 {moment} 分前", "", common.table(["期待値", *GROUPS], rows), ""]
    lines.insert(4, f"- 期待値 1.00 以上の {high} の帯のうち、4つの列とも 100% を超えたのは {good}。")
    g.write(g.OUT / "33-期待値の帯.md", lines)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
