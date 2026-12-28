"""交流重賞の専用の能力の予想（graded/c04_ability.py の p_own）の、その年のモデル。学んだものを置いておき、発走前は当てるだけにする。

c04_ability.predict_year は、呼ぶたびに「その年より前」の全部で学び直す（学ぶ行は年の途中で変わらないので、毎回同じモデルになる）。
ここでは、同じ学び方（木を種2つ・少ない材料の式）で1回だけ学び、本番の作業フォルダの live/交流重賞/models/ に置く。
学ぶ行の数か最後の日が変われば（年が替わった・過去の行が直った）、別の名前で学び直す。
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

import graded_places  # noqa: F401
import common
import g_common as g
import g_models as m

ROOT = common.PARALLEL_WORK / "live" / "交流重賞" / "models"
LOGIT_FILE = "logit.json"


@dataclass(frozen=True)
class YearModel:
    names: list[str]                 # 木の材料（f_ で始まる列。学んだときの並び）
    trees: list[lgb.Booster]         # 種ごとの木
    center: pd.Series                # 式の材料の平均と散らばり（学んだ行のもの）
    scale: pd.Series
    beta: np.ndarray                 # 式の係数
    folder: Path                     # 置き場
    fitted: bool                     # 今回学んだか（置いてあったものを読んだなら偽）

    @classmethod
    def ready(cls, features: pd.DataFrame, year: int, root: Path = ROOT) -> "YearModel":
        """``features``（graded/c03_features.build の表）の、その年より前の行で学んだモデル。置いてあれば、それを読む。"""
        train = m.ready(features[features["race_date"] < f"{year}-01-01"])
        names = [name for name in features.columns if name.startswith("f_")]
        folder = root / f"{year}-{len(train)}行-{train['race_date'].max()}-材料{len(names)}"
        if (folder / LOGIT_FILE).exists():
            return cls.load(folder)
        model = cls.fit(train, names, folder)
        model.save()
        return model

    @classmethod
    def fit(cls, train: pd.DataFrame, names: list[str], folder: Path) -> "YearModel":
        """c04_ability.predict_year と同じ学び方（比べるためだけの「過去のオッズを抜いた木」は作らない）。"""
        trees = [m.fit_trees(train, names, seed) for seed in m.SEEDS]
        wide = m.logit_frame(train)
        center, scale = m.standard(wide, m.LOGIT)
        beta = m.fit_logit(m.design(wide, m.LOGIT, center, scale), train["code"].to_numpy(), train["won"].to_numpy(float), train["kind"].map(m.KIND_WEIGHT).to_numpy(), 20.0)
        return cls(names, trees, center, scale, beta, folder, True)

    def save(self) -> None:
        """書きかけを読ませないように、別の名前のフォルダに書いてから、名前を替える。先にほかのプロセスが置いていたら、そちらを使う。"""
        part = self.folder.with_name(f"{self.folder.name}.{os.getpid()}.part")
        part.mkdir(parents=True, exist_ok=True)
        for seed, tree in zip(m.SEEDS, self.trees):
            (part / f"tree-{seed}.txt").write_text(tree.model_to_string(), encoding="utf-8", newline="\n")
        body = {"names": self.names, "logit": m.LOGIT, "center": [float(value) for value in self.center[m.LOGIT]], "scale": [float(value) for value in self.scale[m.LOGIT]], "beta": [float(value) for value in self.beta]}
        (part / LOGIT_FILE).write_text(json.dumps(body, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
        try:
            os.replace(part, self.folder)
        except OSError:
            shutil.rmtree(part, ignore_errors=True)

    @classmethod
    def load(cls, folder: Path, fitted: bool = False) -> "YearModel":
        body = json.loads((folder / LOGIT_FILE).read_text(encoding="utf-8"))
        if body["logit"] != m.LOGIT:
            raise ValueError(f"置いてあるモデルの式の材料が、今の決めごとと違う: {folder}")
        trees = [lgb.Booster(model_str=(folder / f"tree-{seed}.txt").read_text(encoding="utf-8")) for seed in m.SEEDS]
        return cls(body["names"], trees, pd.Series(body["center"], index=m.LOGIT), pd.Series(body["scale"], index=m.LOGIT), np.array(body["beta"], dtype=float), folder, fitted)

    def predict(self, part: pd.DataFrame) -> pd.DataFrame:
        """``part``（当てるレースの材料の行）に p_tree・p_logit・p_own を付ける。c04_ability.predict_year の当てる側と同じ式。"""
        out = part.copy()
        codes = pd.factorize(out["race_id"])[0]
        raw = sum(tree.predict(out[self.names], raw_score=True) for tree in self.trees) / len(self.trees)
        out["p_tree"] = g.softmax_by(raw, codes)
        out["p_logit"] = g.softmax_by(m.design(m.logit_frame(out), m.LOGIT, self.center, self.scale) @ self.beta, codes)
        out["p_own"] = g.softmax_by(0.5 * np.log(out["p_tree"]) + 0.5 * np.log(out["p_logit"]), codes)
        return out
