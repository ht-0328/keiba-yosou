"""能力の予想（a_lgb_*）が、当てる年より前だけで学んだものかを、その年以後の行を全部捨ててから学び直して確かめる。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/k08_ability_refit.py" lgb_win 2023

保存された値と、高知のファイナルの行で比べる（同じ種・同じ木の本数。計算の順番による小さな違いは出ることがある）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import kochi_replay as replay  # noqa: E402
import a03_ability as ability  # noqa: E402
import common  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ability.LGB_PARAMS["num_threads"] = 4


def main() -> None:
    family, year = sys.argv[1], int(sys.argv[2])
    table, features = ability.load()
    table = table[table["year"] <= year]
    base_rows = int((table["ran"] & (table["year"] <= ability.PILOT_TRAIN_UNTIL)).sum())
    test = table[(table["year"] == year) & (table["venue_code"] == replay.here.KOCHI)]
    train = table[table["ran"] & (table["year"] < year)].reset_index(drop=True)
    del table
    trees = int(round(json.loads(ability.TREES_FILE.read_text(encoding="utf-8"))[family] * (len(train) / base_rows) ** 0.5))
    score, _ = ability.fit_predict(family, train, test, features, trees)
    saved = pd.read_parquet(common.DATA / f"ability-{family}.parquet")
    both = test[["race_id", "horse_no"]].assign(made=score).merge(saved, on=["race_id", "horse_no"])
    print(f"{family} {year}: 木 {trees} 本・学ぶ {len(train):,} 行・比べた {len(both):,} 頭・違いの最大 {np.abs(both['made'] - both['score']).max():.6f}・相関 {both['made'].corr(both['score']):.6f}", flush=True)


if __name__ == "__main__":
    main()
