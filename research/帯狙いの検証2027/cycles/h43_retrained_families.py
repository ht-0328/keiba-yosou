"""入口 H43 の下ごしらえ: 系統のモデル（1着用 g_・3着以内用 t_）を、学び方を変えて年ごとに学び直す。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h43_retrained_families.py 長い木          # 止めずに学び、止めどきをあとから決める（今の形の再現と「ならす」）
    uv run python research/帯狙いの検証2027/cycles/h43_retrained_families.py 低い学習率      # 学習率 1/3・待ち 3倍
    uv run python research/帯狙いの検証2027/cycles/h43_retrained_families.py 別のライブラリ  # CatBoost
    （版の名前のあとに当てる年を並べると、その年だけ。「長い木」は年の順に全部流す）

- 表・系統・学習と止めどきの年の分け方は H27 と同じ（当てる年 T のモデルは T−2 年までで学び、T−1 年で止めどきを決める）。
- 「長い木」の列: g_・t_ = 今の決まりの止めどき（H27 の値と同じになる）、sg_・st_ = その年までの止めどきの中央値の木の数。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/cache/H43-学び直した系統のモデル/<版>_<年>.parquet``（「長い木」は木の数の ``.json`` も）
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.paths import CACHE  # noqa: E402
from 帯狙いの検証2027.cycles.catboost_residual_trainer import CatBoostResidualTrainer  # noqa: E402
from 帯狙いの検証2027.cycles.common_table import common_table  # noqa: E402
from 帯狙いの検証2027.cycles.frozen_family_models import KINDS  # noqa: E402
from 帯狙いの検証2027.cycles.full_speed import full_speed  # noqa: E402
from 帯狙いの検証2027.cycles.h27_family_variants import YEARS  # noqa: E402
from 帯狙いの検証2027.cycles.residual_trainer import PARAMS, ResidualTrainer, logit, stopping_point  # noqa: E402
from 帯狙いの検証2027.cycles.signal_families import family_columns  # noqa: E402

FOLDER = "H43-学び直した系統のモデル"
LONG, SLOW, OTHER = "長い木", "低い学習率", "別のライブラリ"
#: 「長い木」の木の上限（今の決まりの止めどきは、いちばん多い系統で 600 本ほど）。
LONG_ROUNDS = 1000
#: 「低い学習率」の学習の値・木の上限・止めどきの待ち。
SLOW_PARAMS, SLOW_ROUNDS, SLOW_PATIENCE = {**PARAMS, "learning_rate": 0.01}, 6000, 300
_KEYS = ["race_id", "date", "no"]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    version = sys.argv[1]
    years = [int(value) for value in sys.argv[2:]] or list(YEARS)
    full_speed()
    horses, features, _ = common_table()
    folder = CACHE / FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    for test_year in years:
        if not (folder / f"{version}_{test_year}.parquet").exists():
            one_year(version, horses, features, test_year, folder)


def retrained(version: str) -> pd.DataFrame:
    """版 ``version`` の年ごとの表をつないだ馬の単位の表（列: race_id・date・no と、その版の列）。"""
    return pd.concat([pd.read_parquet(CACHE / FOLDER / f"{version}_{year}.parquet") for year in YEARS], ignore_index=True)


def tree_counts() -> pd.DataFrame:
    """「長い木」の、年 × モデルごとの木の数（今の決まりの止めどきと、ならした木の数）。"""
    rows = []
    for year in YEARS:
        counts = json.loads((CACHE / FOLDER / f"{LONG}_{year}.json").read_text(encoding="utf-8"))
        rows.extend({"年": year, "モデル": name, "今の決まり": values["今の決まり"], "ならした": values["ならした"]} for name, values in counts.items())
    return pd.DataFrame(rows)


def one_year(version: str, horses: pd.DataFrame, features: pd.DataFrame, test_year: int, folder: Path) -> None:
    usable, year = horses["q_final"].notna().to_numpy(), horses["date"].dt.year.to_numpy()
    rows = {"train": usable & (year <= test_year - 2), "valid": usable & (year == test_year - 1), "test": usable & (year == test_year)}
    known = {"g": np.ones(len(horses), dtype=bool), "t": horses["top3_final"].notna().to_numpy()}
    starts = {"g": logit(horses["q_final"].to_numpy()), "t": logit(horses["top3_final"].fillna(0.5).to_numpy())}
    labels = {"g": horses["won"].to_numpy(), "t": horses["placed"].to_numpy()}
    table, counts = horses.loc[rows["test"], _KEYS].copy(), {}
    for family, columns in family_columns(list(features.columns)).items():
        for kind in KINDS:
            name, part = f"{kind}_{family}", features[columns]
            masks = (rows["train"] & known[kind], rows["valid"] & known[kind], rows["test"])
            if version == LONG:
                counts[name] = _long(table, name, part, labels[kind], starts[kind], masks, _earlier_stops(folder, test_year, name))
            elif version == SLOW:
                table[name], count = ResidualTrainer(SLOW_PARAMS, SLOW_ROUNDS, SLOW_PATIENCE).fit_predict(part, labels[kind], starts[kind], *masks)
                counts[name] = {"木の数": count}
            elif version == OTHER:
                table[name], count = CatBoostResidualTrainer().fit_predict(part, labels[kind], starts[kind], *masks)
                counts[name] = {"木の数": count}
            else:
                raise ValueError(f"知らない版: {version}")
            print({"版": version, "当てる年": test_year, "モデル": name, **counts[name]}, flush=True)
    (folder / f"{version}_{test_year}.json").write_text(json.dumps(counts, ensure_ascii=False, indent=1), encoding="utf-8")
    table.to_parquet(folder / f"{version}_{test_year}.parquet", index=False)


def _long(table: pd.DataFrame, name: str, part: pd.DataFrame, label: np.ndarray, start: np.ndarray, masks: tuple[np.ndarray, np.ndarray, np.ndarray],
          earlier: list[int]) -> dict[str, int]:
    """止めずに学び、今の決まりの止めどきの値（``name``）と、その年までの止めどきの中央値の値（``s`` + ``name``）を ``table`` に書く。"""
    train, valid, test = masks
    model, losses = ResidualTrainer(rounds=LONG_ROUNDS).fit_curve(part, label, start, train, valid)
    stop = stopping_point(losses)
    steady = int(round(float(np.median([*earlier, stop]))))
    table[name] = model.predict(part[test], raw_score=True, num_iteration=stop)
    table[f"s{name}"] = model.predict(part[test], raw_score=True, num_iteration=steady)
    return {"今の決まり": stop, "ならした": steady}


def _earlier_stops(folder: Path, test_year: int, name: str) -> list[int]:
    """当てる年より前の年の、今の決まりの止めどき（全部の年の分がそろっていること）。"""
    return [json.loads((folder / f"{LONG}_{year}.json").read_text(encoding="utf-8"))[name]["今の決まり"] for year in YEARS if year < test_year]


if __name__ == "__main__":
    main()
