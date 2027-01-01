"""入口 H44 の下ごしらえ（2）: 新しい材料の5系統の読み違いのモデル（1着用 g_・3着以内用 t_）を、年ごとに学んで当てる。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h44_new_families.py          # 全部の年（約 30分）
    uv run python research/帯狙いの検証2027/cycles/h44_new_families.py 2025     # その年だけ

- 先に ``h44_new_materials.py`` を動かしておく。
- 系統のモデルに渡す列は、基本の列（レースの条件と馬の基本）＋ その系統だけの新しい列。学び方・年の分け方は今の系統のモデル（H27）と同じ。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/cache/H44-新しい系統のモデル/<年>.parquet``（列: race_id・date・no と g_<系統>・t_<系統>）・木の数の ``<年>.json``
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.paths import CACHE  # noqa: E402
from 帯狙いの検証2027.cycles.common_table import common_table  # noqa: E402
from 帯狙いの検証2027.cycles.frozen_family_models import KINDS  # noqa: E402
from 帯狙いの検証2027.cycles.full_speed import full_speed  # noqa: E402
from 帯狙いの検証2027.cycles.h27_family_variants import YEARS  # noqa: E402
from 帯狙いの検証2027.cycles.h44_new_materials import NEW_FAMILIES, new_materials  # noqa: E402
from 帯狙いの検証2027.cycles.residual_trainer import ResidualTrainer, logit  # noqa: E402
from 帯狙いの検証2027.cycles.signal_families import base_columns  # noqa: E402

FOLDER = "H44-新しい系統のモデル"
#: 新しい系統のモデルの列の名前（1着用・3着以内用）。
NEW_G_COLUMNS = [f"g_{family}" for family in NEW_FAMILIES]
NEW_T_COLUMNS = [f"t_{family}" for family in NEW_FAMILIES]
_KEYS = ["race_id", "date", "no"]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    years = [int(value) for value in sys.argv[1:]] or list(YEARS)
    full_speed()
    horses, features, _ = common_table()
    materials = new_materials()
    if not (materials["race_id"].to_numpy() == horses["race_id"].to_numpy()).all() or not (materials["no"].to_numpy() == horses["no"].to_numpy()).all():
        raise ValueError("新しい材料の表と、学習用の表の行がそろっていない")
    base = features[base_columns(list(features.columns))].reset_index(drop=True)
    folder = CACHE / FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    for test_year in years:
        if not (folder / f"{test_year}.parquet").exists():
            one_year(horses, base, materials, test_year, folder)


def new_family_scores() -> pd.DataFrame:
    """年ごとの表をつないだ馬の単位の表（列: race_id・date・no と ``NEW_G_COLUMNS``・``NEW_T_COLUMNS``）。"""
    return pd.concat([pd.read_parquet(CACHE / FOLDER / f"{year}.parquet") for year in YEARS], ignore_index=True)


def one_year(horses: pd.DataFrame, base: pd.DataFrame, materials: pd.DataFrame, test_year: int, folder: Path, families: dict[str, list[str]] | None = None) -> None:
    """``families``（系統の名前 → その系統の列）ごとに、1着用と3着以内用を学んで当てる。省くと H44 の5系統。"""
    usable, year = horses["q_final"].notna().to_numpy(), horses["date"].dt.year.to_numpy()
    rows = {"train": usable & (year <= test_year - 2), "valid": usable & (year == test_year - 1), "test": usable & (year == test_year)}
    known = {"g": np.ones(len(horses), dtype=bool), "t": horses["top3_final"].notna().to_numpy()}
    starts = {"g": logit(horses["q_final"].to_numpy()), "t": logit(horses["top3_final"].fillna(0.5).to_numpy())}
    labels = {"g": horses["won"].to_numpy(), "t": horses["placed"].to_numpy()}
    table, counts = horses.loc[rows["test"], _KEYS].copy(), {}
    for family, columns in (families or NEW_FAMILIES).items():
        part = pd.concat([base, materials[columns].reset_index(drop=True)], axis=1)
        for kind in KINDS:
            name = f"{kind}_{family}"
            table[name], counts[name] = ResidualTrainer().fit_predict(part, labels[kind], starts[kind], rows["train"] & known[kind], rows["valid"] & known[kind], rows["test"])
            print({"当てる年": test_year, "モデル": name, "木の数": counts[name]}, flush=True)
    (folder / f"{test_year}.json").write_text(json.dumps(counts, ensure_ascii=False, indent=1), encoding="utf-8")
    table.to_parquet(folder / f"{test_year}.parquet", index=False)


if __name__ == "__main__":
    main()
