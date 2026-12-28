"""購入率（5〜100%）と、買う券種・点数の比べ。 n15_rates.py <候補の名前> …

期待値の線は1本だけ。「作る」で、その割合のレースに買い目が出る線を決め、「選ぶ」にはそのまま当てる。線を超えた組を、券種ごとに上限の点数まで買う。
100% だけは、線を超える組の無いレースで、いちばん期待値の高い1点を買う。
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import runs
import base
import common
import trial
from n11_portfolio import FLOOR

RATES = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 1.0)
SETS = {"単勝": {"単勝": 1}, "枠連": {"枠連": 2}, "馬連": {"馬連": 3}, "馬単": {"馬単": 4}, "ワイド": {"ワイド": 3}, "3連複": {"3連複": 5}, "3連単": {"3連単": 8}, "ワイド＋3連複": {"ワイド": 3, "3連複": 5}, "馬連＋ワイド＋3連複": {"馬連": 2, "ワイド": 2, "3連複": 4},
        "3連複＋3連単": {"3連複": 4, "3連単": 8}, "7券種": {"単勝": 1, "枠連": 1, "馬連": 2, "馬単": 2, "ワイド": 2, "3連複": 3, "3連単": 5}}


def pool(table: pd.DataFrame, kinds: dict[str, int]) -> pd.DataFrame:
    """券種ごとに、確率の下限を満たす組を期待値の順に上限の点数まで。``best`` は、そのレースのいちばん良い期待値。"""
    parts = []
    for ticket, most in kinds.items():
        part = table[(table["ticket"] == ticket) & (table["p"] >= FLOOR[ticket])].sort_values(["race_id", "ev"], ascending=[True, False], kind="stable")
        parts.append(part[part.groupby("race_id").cumcount() < most])
    out = pd.concat(parts, ignore_index=True)
    return out.assign(best=out.groupby("race_id")["ev"].transform("max"))


def line_for(bets: pd.DataFrame, rate: float) -> float:
    low, high = base.PERIODS[base.BANEI]["作る"]
    best = bets[(bets["date"] >= low) & (bets["date"] < high)].groupby("race_id")["ev"].max()
    count = int(round(rate * len(trial.races("作る"))))
    return float(np.sort(best.to_numpy())[::-1][min(count, len(best)) - 1])


def main() -> None:
    common.lower_priority()
    for name in sys.argv[1:]:
        table = pd.read_parquet(runs.DATA / f"cand-{name}.parquet")
        for label, kinds in SETS.items():
            bets, cells = pool(table, kinds), []
            for rate in RATES:
                line = line_for(bets, rate) if rate < 1 else 1.3
                chosen = bets[(bets["ev"] >= line) | ((rate == 1) & (bets["ev"] == bets["best"]))]
                rows = trial.record(f"{name} {label} 購入率{rate:.0%}（期待値{line:.2f}以上）", chosen, show=False)
                cells.append(f"{rate:.0%}[{line:.2f}] " + " / ".join(f"{r['購入率'] * 100:.0f}% {r['平均点数']:.1f}点 的{r['的中率'] * 100:.0f} 回{r['回収率'] * 100:.0f}({r['上位5件を除く'] * 100:.0f})" for r in rows))
            print(f"{name} {label}\n   " + "\n   ".join(cells), flush=True)


if __name__ == "__main__":
    main()
