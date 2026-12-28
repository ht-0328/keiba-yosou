"""予想が「締め切りの市場に無い情報」をどれだけ持つかを、回収率よりぶれの小さい物差しで比べる。

    n14_edge.py <名前>=<種の番号をカンマ区切り> …

確定の単勝の割合（対数）に、2段目の点数と締め切りの見込みの差（s − close の見込み）を重み w で足し、w を「作る」で決めて、対数尤度がどれだけ上がるかを出す（1着・2着・3着の段ごと）。
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import runs
import ability
import base
import common
import n06_stage2
import stage2


def gains(table: pd.DataFrame) -> dict[str, float]:
    table = table.assign(m_log=np.log(table["m"]), final=table["log_share"])
    whole = table.groupby("race_id")["final"].transform(lambda values: values.notna().all())
    table, out = table[whole], {}
    middle = base.PERIODS[base.BANEI]["選ぶ"][0]
    for place in (1, 2, 3):
        rows = ability.stages(table, (place,))
        if place > 1:          # 隣どうしの上乗せも、2段目の点数の一部として数える
            rows = stage2.with_distance(rows, table, place)
            rows[f"s{place}"] += sum(rows[f"near{distance}"] * rows[f"n{place}{distance}"] for distance in (1, 2, 3))
        early = (rows["date"] < middle).to_numpy()

        def value(weight: float, mask: np.ndarray) -> float:
            part = rows[mask]
            p = ability.softmax((part["final"] + weight * (part[f"s{place}"] - part["m_log"])).to_numpy(), ability.starts_of(part["race_id"].to_numpy()))
            return float(np.log(p[part["y"].to_numpy() == 1]).mean())

        weight = max(np.arange(0, 1.55, 0.1), key=lambda w: value(w, early))
        out[f"{place}着の重み"] = round(float(weight), 1)
        for name, mask in (("作る", early), ("選ぶ", ~early)):
            out[f"{place}着・{name}"] = round(value(weight, mask) - value(0.0, mask), 4)
    return out


def main() -> None:
    common.lower_priority()
    rows = []
    for item in sys.argv[1:]:
        name, seeds = item.split("=")
        deck = n06_stage2.deck(14, [int(seed) for seed in seeds.split(",")])
        for label, blind in (("使う", False), ("使わない", True)):
            table = n06_stage2.walk(deck, blind)
            if blind:
                table["m"] = ability.softmax(table["crowd"].to_numpy(), ability.starts_of(table["race_id"].to_numpy()))
            rows.append({"予想": f"{name}・オッズを{label}", **gains(table)})
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(runs.FOLDER / "05-市場に無い情報.csv", index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
