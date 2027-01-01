"""系統のモデル（1着用 g_ と3着以内用 t_）を、当てる年ごとに学んで保存し、あとから新しい行に当てる。元DB は読まない。"""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .residual_trainer import ResidualTrainer, logit
from .signal_families import family_columns

#: モデルの種類（列の頭）。g = 1着の読み違いを学んだモデル、t = 3着以内の読み違いを学んだモデル。
KINDS = ("g", "t")
_FAMILY_FILES = {"指数": "index", "近走": "form", "人血統": "people", "調教": "training", "展開": "pace"}


def freeze_year(horses: pd.DataFrame, features: pd.DataFrame, test_year: int, folder: Path) -> dict[str, int]:
    """当てる年 ``test_year`` 用のモデル（学習は2年前まで・止めどきは前の年。H27 と同じ作り）を学んで ``folder`` に書く。列の名前 → 木の数。"""
    usable, year = horses["q_final"].notna().to_numpy(), horses["date"].dt.year.to_numpy()
    train, valid = usable & (year <= test_year - 2), usable & (year == test_year - 1)
    known = {"g": np.ones(len(horses), dtype=bool), "t": horses["top3_final"].notna().to_numpy()}
    starts = {"g": logit(horses["q_final"].to_numpy()), "t": logit(horses["top3_final"].fillna(0.5).to_numpy())}
    labels = {"g": horses["won"].to_numpy(), "t": horses["placed"].to_numpy()}
    rounds = {}
    for family, columns in family_columns(list(features.columns)).items():
        for kind in KINDS:
            model, count = ResidualTrainer().fit(features[columns], labels[kind], starts[kind], train & known[kind], valid & known[kind])
            model_path(folder, test_year, kind, family).write_text(model.model_to_string(num_iteration=count), encoding="utf-8")
            rounds[f"{kind}_{family}"] = count
            print({"当てる年": test_year, "モデル": f"{kind}_{family}", "木の数": count}, flush=True)
    return rounds


def predict_year(features: pd.DataFrame, test_year: int, folder: Path) -> pd.DataFrame:
    """保存したモデルを ``features`` に当てる。列: g_<系統>・t_<系統>（市場に対する倍率の対数。そのレースのオッズは要らない）。

    ``features`` は、学習のときと同じ名前・同じ並びの列を持つ材料の表（文字の列は種類の列に直しておく。知らない種類は欠けた値として扱われる）。
    """
    table = {}
    for family, columns in family_columns(list(features.columns)).items():
        for kind in KINDS:
            model = lgb.Booster(model_str=model_path(folder, test_year, kind, family).read_text(encoding="utf-8"))
            table[f"{kind}_{family}"] = model.predict(features[columns], raw_score=True)
    return pd.DataFrame(table, index=features.index)


def model_table(names: list[str], test_year: int, folder: Path) -> dict[str, dict[str, object]]:
    """列の名前（g_<系統>・t_<系統>）→ そのモデルのファイルの名前と、渡す材料の列。``names`` は材料の列の名前（学習のときの並び）。"""
    return {f"{kind}_{family}": {"ファイル": model_path(folder, test_year, kind, family).name, "列": columns}
            for family, columns in family_columns(names).items() for kind in KINDS}


def has_year(test_year: int, folder: Path) -> bool:
    """当てる年 ``test_year`` 用のモデルが全部そろっているか。"""
    return all(model_path(folder, test_year, kind, family).exists() for family in _FAMILY_FILES for kind in KINDS)


def model_path(folder: Path, test_year: int, kind: str, family: str) -> Path:
    return folder / f"{test_year}_{kind}_{_FAMILY_FILES[family]}.txt"
