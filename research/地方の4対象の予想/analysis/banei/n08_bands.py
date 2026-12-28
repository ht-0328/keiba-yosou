"""期待値の帯ごとの成績と、券種ごとの線の比べ（作る・選ぶを並べて出す。決めるのは「作る」だけ）。 n08_bands.py <候補の名前> …"""

from __future__ import annotations

import sys

import pandas as pd

import runs
import base
import common

EDGES = [0, 0.6, 0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5, 2, 99]
FLOORS = {"単勝": (0.05, 0.1, 0.15), "複勝": (0.2, 0.3, 0.4), "枠連": (0.02, 0.05, 0.1), "馬連": (0.02, 0.05, 0.1), "馬単": (0.01, 0.03, 0.06), "ワイド": (0.05, 0.1, 0.2), "3連複": (0.01, 0.03, 0.06), "3連単": (0.002, 0.005, 0.01)}


def split(table: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {name: table[(table["date"] >= low) & (table["date"] < high)] for name, (low, high) in base.PERIODS[base.BANEI].items() if name != "最後"}


def main() -> None:
    common.lower_priority()
    pd.set_option("display.width", 220)
    for name in sys.argv[1:]:
        table = pd.read_parquet(runs.DATA / f"cand-{name}.parquet")
        table = table[table["back"].notna()]
        parts = split(table)
        rows = []
        for ticket in FLOORS:
            for period, part in parts.items():
                some = part[(part["ticket"] == ticket) & (part["p"] >= FLOORS[ticket][0])]
                band = pd.cut(some["ev"], EDGES, right=False)
                for key, group in some.groupby(band, observed=True):
                    rows.append((ticket, str(key), period, len(group), group["back"].mean()))
        view = pd.DataFrame(rows, columns=["券種", "期待値", "期間", "点", "回収"]).pivot_table(index=["券種", "期待値"], columns="期間", values=["点", "回収"], sort=False)
        print(f"== {name} 期待値の帯ごと\n", view.round(3).to_string())
        for ticket, floors in FLOORS.items():
            for floor in floors:
                text = []
                for line in (1.0, 1.1, 1.2, 1.3, 1.5):
                    cell = []
                    for part in parts.values():
                        some = part[(part["ticket"] == ticket) & (part["p"] >= floor) & (part["ev"] >= line)]
                        cell.append(f"{some['back'].mean() * 100:5.0f}%({some['race_id'].nunique()}R{len(some)}点)" if len(some) else "－")
                    text.append(f"{line}: " + " / ".join(cell))
                print(ticket, floor, " | ".join(text))


if __name__ == "__main__":
    main()
