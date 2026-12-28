"""ばんえいの1段目の予想を、新しい日のレースにだけ付ける（banei/n04_ability.py と同じ学び方・同じ四半期の区切り）。

四半期ごと・種ごとのモデルは1回だけ学んで 作業/banei/data/models/ に残し、次からは使い回す（学ぶのは、その四半期の初日より前のレースだけなので、日が進んでも変わらない）。
記録の初日より前の行は、最後の評価で作った表のまま変えない。
"""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import pandas as pd

import n04_ability
import places
import runs

KEYS = ["race_id", "horse_no"]
FOLDER = runs.DATA / "models"


def model_file(first: str, seed: int, kind: str) -> Path:
    return FOLDER / f"{first}-s{seed}-{kind}.txt"


def models(table: pd.DataFrame, names: list[str], first: str, seed: int) -> dict[str, lgb.Booster]:
    """``first`` より前のレースだけで学んだモデル（保存してあれば、それ）。"""
    files = {kind: model_file(first, seed, kind) for kind in n04_ability.TREES}
    if not all(path.exists() for path in files.values()):
        FOLDER.mkdir(parents=True, exist_ok=True)
        for kind, model in n04_ability.fit_all(table[table["date"] < first], names, seed, n04_ability.TREES).items():
            files[kind].write_text(model.model_to_string(), encoding="utf-8", newline="\n")
    return {kind: lgb.Booster(model_str=path.read_text(encoding="utf-8")) for kind, path in files.items()}


def extend(seed: int) -> int:
    """新しい日の行を、最後の評価の表に足す。足した馬の数を返す。"""
    table, names = n04_ability.load("最後")
    path = runs.DATA / f"ability-{seed}-最後.parquet"
    old, parts = pd.read_parquet(path), []
    for first, end in n04_ability.folds("最後"):
        new = table[(table["date"] >= max(first, places.START)) & (table["date"] < end)]
        if len(new):
            parts.append(new[KEYS].assign(**{kind: model.predict(new[names]) for kind, model in models(table, names, first, seed).items()}))
    old = old[old["race_id"].str[:8] < places.START.replace("-", "")]
    pd.concat([old, *parts], ignore_index=True).to_parquet(path, index=False)
    return sum(map(len, parts))
