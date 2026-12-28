"""勝ったときのオッズの動き（log(確定 ÷ 買う時刻)）を、勝った馬だけで学ぶ（a28 と同じ形）。月 M のレースは、M の1日より前だけで学ぶ。

    python drift.py 10            # 地方の全場で学ぶ
    python drift.py 10 --south    # 南関東だけで学ぶ
出力は south/data/drift-K<分>[-south].parquet（race_id・horse_no・drift_win）。
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import setup

import a09_stage2
import a28_value_model
import common

TREES, TREES_ROWS = 1098, 134346          # a28 が作る期間の中（2024 年で学び 2025 年前半で確かめ）で決めた木の数と、そのときの行の数


def predict(offset: int, south: bool) -> pd.DataFrame:
    a28_value_model.PARAMS["num_threads"] = 4
    deck, sets, usable = a09_stage2.load(offset)
    first, end = "2024-07-01", common.TEST_FROM          # 最後の評価の期間は当てない・学ばない
    deck, usable = deck[(deck["race_date"] >= first) & (deck["race_date"] < end)], usable[usable["race_date"] < end]
    deck = deck[deck["venue"].isin(setup.VENUES)]
    rows_all = len(usable)
    if south:
        usable = usable[usable["venue"].isin(setup.VENUES)]
    features = sets["full"]
    share = len(usable) / rows_all
    out = deck[["race_id", "horse_no"]].assign(drift_win=np.nan)
    months = deck["race_date"].str[:7]
    for month in sorted(months.unique()):
        train = usable[usable["race_date"] < f"{month}-01"]
        rows, label, objective = a28_value_model.targets(train)["drift_win"]
        trees = max(30, int(round(TREES * (len(train) / TREES_ROWS) ** 0.5)))
        model = a28_value_model.fit(rows, label, objective, features, trees)
        out.loc[months == month, "drift_win"] = model.predict(deck.loc[months == month, features])
    print(f"K={offset} south={south}: 南関東の行の割合 {share:.2f}・{len(out):,} 頭", flush=True)
    return out


def main() -> None:
    common.lower_priority()
    offset, south = int(sys.argv[1]), "--south" in sys.argv
    setup.DATA.mkdir(parents=True, exist_ok=True)
    predict(offset, south).to_parquet(setup.DATA / f"drift-K{offset}{'-south' if south else ''}.parquet", index=False)


if __name__ == "__main__":
    main()
