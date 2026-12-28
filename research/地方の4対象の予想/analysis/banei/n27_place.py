"""複勝だけの、購入率の比べと、複勝を足したときの成績（n15_rates.py に入れていなかった券種）。 n27_place.py

複勝の払戻は 100 円の下限があるので、見込みは PLACE_SHRINK を掛けた仮の値。見込みと実際のずれも「作る」で出す。
"""

from __future__ import annotations

import pandas as pd

import runs
import common
import trial
from n15_rates import RATES, line_for
from n20_switch import lined


def main() -> None:
    common.lower_priority()
    table = pd.read_parquet(runs.DATA / "cand-main-mix.parquet")
    place = table[(table["ticket"] == "複勝") & (table["p"] >= 0.15)].sort_values(["race_id", "ev"], ascending=[True, False], kind="stable")
    place = place[place.groupby("race_id").cumcount() < 2]
    for rate in RATES[:-1]:
        line = line_for(place, rate)
        trial.record(f"main-mix 複勝 購入率{rate:.0%}（期待値{line:.2f}以上）", place[place["ev"] >= line])
    first = place[place.groupby("race_id").cumcount() == 0]
    trial.record("main-mix 複勝 購入率100%（いちばん良い1頭）", first)
    parts, _ = lined(table, 0.15)
    line = line_for(place, 0.15)
    trial.record("main-mix 券種ごと15% 単＋馬連＋3複＋複勝", pd.concat([parts["単勝"], parts["馬連"], parts["3連複"], place[place["ev"] >= line]]))
    old = table[(table["ticket"] == "複勝") & (table["date"] < "2025-07-01") & table["back"].notna() & (table["p"] >= 0.15)]
    print("複勝の全部（作る）: 期待値の平均", round(float(old["ev"].mean()), 3), "実際", round(float(old["back"].mean()), 3))


if __name__ == "__main__":
    main()
