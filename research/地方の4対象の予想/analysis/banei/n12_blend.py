"""オッズを使う形と使わない形を混ぜた候補の表を作る。 n12_blend.py <使う形> <使わない形> <出力の名前> … p は平均、期待値は積の平方根。"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import runs
import common


def blend(seen: pd.DataFrame, blind: pd.DataFrame) -> pd.DataFrame:
    keys = ["race_id", "ticket", "a", "b", "c"]
    table = seen.merge(blind[[*keys, "p", "ev"]].rename(columns={"p": "p2", "ev": "ev2"}), on=keys, how="left")
    table["p"] = np.where(table["p2"].notna(), (table["p"] + table["p2"]) / 2, table["p"]).astype("float32")
    table["ev"] = np.where(table["ev2"].notna(), np.sqrt(table["ev"] * table["ev2"]), table["ev"]).astype("float32")
    return table.drop(columns=["p2", "ev2"])


if __name__ == "__main__":
    common.lower_priority()
    seen, blind = (pd.read_parquet(runs.DATA / f"cand-{name}.parquet") for name in sys.argv[1:3])
    blend(seen, blind).to_parquet(runs.DATA / f"cand-{sys.argv[3]}.parquet", index=False)
