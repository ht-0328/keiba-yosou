"""材料の組を1つずつ抜いて学び、当たり具合がどれだけ落ちるかを見る（2023 年までで学び、「作る」で測る。「選ぶ」も並べて出す）。

出力: reports/地方の4対象の予想/banei/03-材料の効き.csv
- 能力: 市場を入れない1着の予想の対数尤度（大きいほど良い）。抜いて下がった分が、その組の効き。
- 市場に足す分: 確定の単勝の割合を出発点にして材料だけを足した予想（世間が見落としている材料かどうか）。
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

import runs
import ability
import base
import common
import n04_ability


def main() -> None:
    common.lower_priority()
    table, names = n04_ability.load()
    groups = json.loads((runs.DATA / "groups.json").read_text(encoding="utf-8"))
    low, middle, end = base.PERIODS[base.BANEI]["作る"][0], base.PERIODS[base.BANEI]["選ぶ"][0], base.FINAL_FROM
    train, rows = table[table["date"] < low], []
    parts = {"作る": table[(table["date"] >= low) & (table["date"] < middle)], "選ぶ": table[(table["date"] >= middle) & (table["date"] < end)]}
    path = runs.FOLDER / "03-材料の効き.csv"
    seeds = [int(name) for name in (sys.argv[1] if len(sys.argv) > 1 else "1,2").split(",")]
    for group in [None, *groups]:
        some = [name for name in names if group is None or name not in groups[group]]
        row = {"抜いた組": group or "（全部使う）", "材料の数": len(some)}
        for kind, offset, trees in (("能力", None, n04_ability.TREES["a1"]), ("市場に足す分", "log_share", n04_ability.TREES["f1"])):
            models = [ability.fit_order(train, some, (1,), trees, seed, offset) for seed in seeds]
            for period, part in parts.items():
                use = ability.stages(part if offset is None else part[part[offset].notna()], (1,))
                begins, shift = ability.starts_of(use["key"].to_numpy()), (use[offset].to_numpy() if offset else 0.0)
                p = ability.softmax(np.mean([model.predict(use[some]) for model in models], axis=0) + shift, begins)
                row[f"{kind}・{period}"] = float(np.log(p[use["y"].to_numpy() == 1]).mean())
                if group is None and offset is None:
                    row[f"確定の市場・{period}"] = float(np.log(ability.softmax(use["log_share"].fillna(-6).to_numpy(), begins)[use["y"].to_numpy() == 1]).mean())
        rows.append(row)
        pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")
        print(row, flush=True)


if __name__ == "__main__":
    main()
