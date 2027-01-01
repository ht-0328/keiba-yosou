"""入口 H27 の下ごしらえ: 系統のモデルの別の版（基本の列だけ・基本の列なし・半分ずつ・3着以内・前の年の版）を年ごとに学び直す。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h27_family_variants.py            # 2020〜2026年の全部
    uv run python research/帯狙いの検証2027/cycles/h27_family_variants.py 2021 2023  # 当てる年を選ぶ（並べて流すとき用）

- 表は H24 と同じ（長い表 ＋ 短い表の 2026年10月から先。両方にある材料だけ）。学習の値も同じ1通り。
- 当てる年 T のモデルは、T−2 年までで学び、T−1 年で止めどきを決める。同じモデルを T+1 年にも当てる（「前の年の版」）。
- 半分ずつ = 学習のレースを乱数で2組に分け、組ごとに学ぶ（止めどきの年は共通）。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/cache/H27-系統のモデルの別の版/`` の年ごとの表と、材料ごとの寄与。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.paths import CACHE  # noqa: E402
from 帯狙いの検証2027.cycles.common_table import common_table  # noqa: E402
from 帯狙いの検証2027.cycles.full_speed import full_speed  # noqa: E402
from 帯狙いの検証2027.cycles.residual_trainer import ResidualTrainer, logit  # noqa: E402
from 帯狙いの検証2027.cycles.signal_families import FAMILIES, base_columns, family_columns  # noqa: E402

YEARS = (2020, 2021, 2022, 2023, 2024, 2025, 2026)
FOLDER = "H27-系統のモデルの別の版"
#: 基本の列だけのモデルの名前（系統の名前と並べて使う）。
BASE = "基本"
_KEYS = ["race_id", "date", "no"]
_SEED = 20270101


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    years = [int(value) for value in sys.argv[1:]] or list(YEARS)
    full_speed()
    horses, features, _ = common_table()
    folder = CACHE / FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    horses["half"] = _halves(horses["race_id"].to_numpy())
    for test_year in years:
        if (folder / f"当年_{test_year}.parquet").exists():
            continue
        _one_year(horses, features, test_year, folder)


def variants() -> pd.DataFrame:
    """年ごとの表をつないだ馬の単位の表。列: race_id・date・no と、g_（当年）・lag_（前の年の版）・o_（基本なし）・a_ b_（半分ずつ）・t_（3着以内）。"""
    folder = CACHE / FOLDER
    current = pd.concat([pd.read_parquet(folder / f"当年_{year}.parquet") for year in YEARS], ignore_index=True)
    lagged = pd.concat([pd.read_parquet(path) for path in sorted(folder.glob("前年_*.parquet"))], ignore_index=True)
    return current.merge(lagged.drop(columns=["date"]), on=["race_id", "no"], how="left")


def contributions(family: str) -> pd.DataFrame:
    """系統 ``family`` の当年のモデルの、材料ごとの寄与（馬ごと。倍率の対数をどの材料がどれだけ動かしたか）。"""
    folder = CACHE / FOLDER
    return pd.concat([pd.read_parquet(folder / f"寄与_{family}_{year}.parquet") for year in YEARS], ignore_index=True)


def _halves(race_ids: np.ndarray) -> np.ndarray:
    """レースごとに 0 か 1 を乱数で振る（同じレースの馬は同じ組）。"""
    codes, uniques = pd.factorize(race_ids)
    return np.random.default_rng(_SEED).integers(0, 2, size=len(uniques))[codes]


def _one_year(horses: pd.DataFrame, features: pd.DataFrame, test_year: int, folder: Path) -> None:
    usable, year = horses["q_final"].notna().to_numpy(), horses["date"].dt.year.to_numpy()
    rows = {"train": usable & (year <= test_year - 2), "valid": usable & (year == test_year - 1), "test": usable & (year == test_year),
            "after": usable & (year == test_year + 1)}
    current, lagged = horses.loc[rows["test"], _KEYS].copy(), horses.loc[rows["after"], _KEYS].copy()
    names = list(features.columns)
    base = base_columns(names)
    for family, columns in {**family_columns(names), BASE: base}.items():
        part = features[columns]
        current[f"g_{family}"], lagged[f"lag_{family}"] = _current_and_lag(horses, part, rows, folder / f"寄与_{family}_{test_year}.parquet")
        for half in (0, 1):
            train = rows["train"] & (horses["half"].to_numpy() == half)
            current[f"{'ab'[half]}_{family}"] = _win(horses, part, train, rows["valid"], rows["test"])
        if family == BASE:
            continue
        own = [name for name in columns if name not in set(base)]
        current[f"o_{family}"] = _win(horses, features[own], rows["train"], rows["valid"], rows["test"])
        current[f"t_{family}"] = _top3(horses, part, rows)
        print({"当てる年": test_year, "系統": family, "材料の数": len(columns), "系統だけの材料": len(own)}, flush=True)
    current.to_parquet(folder / f"当年_{test_year}.parquet", index=False)
    if rows["after"].any():
        lagged.to_parquet(folder / f"前年_{test_year + 1}.parquet", index=False)


def _current_and_lag(horses: pd.DataFrame, part: pd.DataFrame, rows: dict[str, np.ndarray], path: Path) -> tuple[np.ndarray, np.ndarray]:
    """1着のモデルを学び、（当てる年の倍率の対数, 次の年の倍率の対数）を返す。当てる年の材料ごとの寄与を ``path`` に書く。"""
    start, label = logit(horses["q_final"].to_numpy()), horses["won"].to_numpy()
    model, rounds = ResidualTrainer().fit(part, label, start, rows["train"], rows["valid"])
    shares = model.predict(part[rows["test"]], pred_contrib=True, num_iteration=rounds)
    table = pd.DataFrame(shares.astype(np.float32), columns=[*part.columns, "基準"])
    pd.concat([horses.loc[rows["test"], ["race_id", "no"]].reset_index(drop=True), table], axis=1).to_parquet(path, index=False)
    after = model.predict(part[rows["after"]], raw_score=True, num_iteration=rounds) if rows["after"].any() else np.zeros(0)
    return model.predict(part[rows["test"]], raw_score=True, num_iteration=rounds), after


def _win(horses: pd.DataFrame, part: pd.DataFrame, train: np.ndarray, valid: np.ndarray, test: np.ndarray) -> np.ndarray:
    """1着のモデル（出発点は確定の単勝の市場の勝率）の、当てる行の倍率の対数。"""
    return ResidualTrainer().fit_predict(part, horses["won"].to_numpy(), logit(horses["q_final"].to_numpy()), train, valid, test)[0]


def _top3(horses: pd.DataFrame, part: pd.DataFrame, rows: dict[str, np.ndarray]) -> np.ndarray:
    """3着以内のモデル（出発点は確定の単勝から Harville の式で出した3着以内の確率）の、当てる行の倍率の対数。"""
    known = horses["top3_final"].notna().to_numpy()
    start = logit(horses["top3_final"].fillna(0.5).to_numpy())
    return ResidualTrainer().fit_predict(part, horses["placed"].to_numpy(), start, rows["train"] & known, rows["valid"] & known, rows["test"])[0]


if __name__ == "__main__":
    main()
