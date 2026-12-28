"""券種ごとに線を持つ組み合わせと、レースの中身（固さ・荒れやすさ・水分）で券種を変える形。 n20_switch.py <候補の名前> <馬の表の名前>

券種ごとの線は、「作る」でその券種だけを買ったときの購入率が同じ（10・15・20・25%）になる値。区分の線も「作る」の三分位。
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import runs
import base
import common
import trial
from n15_rates import line_for, pool

MOST = {"単勝": 1, "枠連": 2, "馬連": 3, "馬単": 4, "ワイド": 3, "3連複": 5, "3連単": 8}
SETS = {"単": ("単勝",), "ワ": ("ワイド",), "複系3つ": ("馬連", "ワイド", "3連複"), "単＋複系3つ": ("単勝", "馬連", "ワイド", "3連複"), "単＋ワ＋3複": ("単勝", "ワイド", "3連複"), "単＋馬連＋3複": ("単勝", "馬連", "3連複"), "単＋馬単＋3単": ("単勝", "馬単", "3連単"),
        "ワ＋3複＋3単": ("ワイド", "3連複", "3連単"), "7券種": tuple(MOST)}


def lined(table: pd.DataFrame, rate: float) -> tuple[dict[str, pd.DataFrame], dict[str, float]]:
    out, lines = {}, {}
    for ticket, most in MOST.items():
        bets = pool(table, {ticket: most})
        lines[ticket] = line_for(bets, rate)
        out[ticket] = bets[bets["ev"] >= lines[ticket]]
    return out, lines


def main() -> None:
    common.lower_priority()
    name = sys.argv[1]
    table = pd.read_parquet(runs.DATA / f"cand-{name}.parquet")
    horses = pd.read_parquet(runs.DATA / f"{sys.argv[2]}-horses.parquet")
    for rate in (0.10, 0.15, 0.20, 0.25):
        parts, lines = lined(table, rate)
        print(f"券種ごと {rate:.0%}", {ticket: round(line, 2) for ticket, line in lines.items()})
        for label, kinds in SETS.items():
            trial.record(f"{name} 券種ごと{rate:.0%} {label}", pd.concat([parts[ticket] for ticket in kinds]))
    # レースの中身で分ける
    race = horses.groupby("race_id").agg(top=("p", "max"), spread=("p", lambda p: float(-(p * np.log(p)).sum())), water=("water", "first"), date=("date", "first"), heads=("p", "size"))
    low, high = base.PERIODS[base.BANEI]["作る"]
    dev = race[(race["date"] >= low) & (race["date"] < high)]
    parts, _ = lined(table, 0.25)
    for column, label in (("top", "いちばん強い馬の勝つ確率"), ("spread", "力の近さ"), ("water", "水分"), ("heads", "頭数")):
        edges = [-np.inf, *np.quantile(dev[column], [1 / 3, 2 / 3]), np.inf]
        print(label, [round(float(edge), 2) for edge in edges[1:3]])
        for at, part_name in enumerate(("低い", "中", "高い")):
            ids = set(race.index[(race[column] > edges[at]) & (race[column] <= edges[at + 1])])
            for ticket in ("単勝", "馬連", "ワイド", "馬単", "3連複", "3連単"):
                trial.record(f"{name} {label}{part_name} {ticket}（25%の線）", parts[ticket][parts[ticket]["race_id"].isin(ids)])


if __name__ == "__main__":
    main()
