"""オッズを使わない予想を、時期を進めながら学び直して作る（2024 年から半年ごと。最後の評価の期間は3か月ごと。どれもその区切りより前だけで学ぶ）。

    n04_ability.py pilot            … 木の本数を決める（2021 年まで学び、2022〜2023 年で確かめる）
    n04_ability.py fit <種> [最後]  … data/ability-<種>.parquet（race_id・horse_no・a1・a23・crowd・f1・f23。どれも対数の点数）
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

import runs
import ability
import base
import common

TREES = {"a1": 600, "a23": 500, "crowd": 700, "f1": 200, "f23": 200}


def load(period: str = "作る＋選ぶ") -> tuple[pd.DataFrame, list[str]]:
    table = pd.read_parquet(runs.DATA / f"features{'-最後' if period == '最後' else ''}.parquet")
    table["log_share"] = np.log(table["share"].clip(lower=1e-3))
    groups = json.loads((runs.DATA / "groups.json").read_text(encoding="utf-8"))
    return table[table["date"] >= ability.FIRST_DAY].reset_index(drop=True), [name for some in groups.values() for name in some]


def folds(period: str = "作る＋選ぶ") -> list[tuple[str, str]]:
    if period == "最後":
        return runs.quarters(*base.PERIODS[base.BANEI]["最後"])
    return [("2024-01-01", "2024-07-01"), ("2024-07-01", "2025-01-01"), ("2025-01-01", "2025-07-01"), ("2025-07-01", "2026-01-01"), ("2026-01-01", base.FINAL_FROM)]


def fit_all(train: pd.DataFrame, names: list[str], seed: int, trees: dict[str, int]) -> dict:
    return {"a1": ability.fit_order(train, names, (1,), trees["a1"], seed), "a23": ability.fit_order(train, names, (2, 3), trees["a23"], seed),
            "crowd": ability.fit_crowd(train, names, trees["crowd"], seed), "f1": ability.fit_order(train, names, (1,), trees["f1"], seed, "log_share"),
            "f23": ability.fit_order(train, names, (2, 3), trees["f23"], seed, "log_share")}


def pilot() -> None:
    table, names = load()
    train, valid = table[table["date"] < "2022-01-01"], table[(table["date"] >= "2022-01-01") & (table["date"] < "2024-01-01")]
    marks = [50, 100, 150, 200, 300, 400, 600, 800, 1000]
    for kind, places, offset in (("a1", (1,), None), ("a23", (2, 3), None), ("f1", (1,), "log_share"), ("f23", (2, 3), "log_share")):
        model = ability.fit_order(train, names, places, marks[-1], 1, offset)
        rows = ability.stages(valid if offset is None else valid[valid[offset].notna()], places)
        begins, won = ability.starts_of(rows["key"].to_numpy()), rows["y"].to_numpy() == 1
        shift = rows[offset].to_numpy(dtype=float) if offset else 0.0
        found = {count: float(np.log(ability.softmax(model.predict(rows[names], num_iteration=count) + shift, begins)[won]).mean()) for count in marks}
        market = float(np.log(ability.softmax(rows["log_share"].fillna(-5).to_numpy(), begins)[won]).mean())
        print(kind, "確定の市場", round(market, 4), {count: round(value, 4) for count, value in found.items()}, flush=True)
    model = ability.fit_crowd(train, names, marks[-1], 1)
    known = valid[valid["log_share"].notna()]
    print("crowd", {count: round(float(np.sqrt(((model.predict(known[names], num_iteration=count) - known["log_share"]) ** 2).mean())), 4) for count in marks}, flush=True)


def fit(seed: int, period: str = "作る＋選ぶ") -> None:
    table, names = load(period)
    parts, started = [], time.perf_counter()
    for first, end in folds(period):
        train, test = table[table["date"] < first], table[(table["date"] >= first) & (table["date"] < end)]
        models = fit_all(train, names, seed, TREES)
        parts.append(test[["race_id", "horse_no"]].assign(**{kind: model.predict(test[names]) for kind, model in models.items()}))
        print(seed, first, len(train), len(test), f"{time.perf_counter() - started:.0f} 秒", flush=True)
    pd.concat(parts, ignore_index=True).to_parquet(runs.DATA / f"ability-{seed}{'-最後' if period == '最後' else ''}.parquet", index=False)


if __name__ == "__main__":
    common.lower_priority()
    pilot() if sys.argv[1] == "pilot" else fit(int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "作る＋選ぶ")
