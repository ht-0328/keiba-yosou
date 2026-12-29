"""交流重賞の見立て（勝つ確率）の、その年のモデル: 市場の確率を出発点に、専用の予想と同じ材料でずらす（graded/g_shift.py）。

決めた方式（複勝1点）は、買う馬を市場の確率だけで選ぶ。通知の印（見立ての印。notice/outlook_marks.py）は、いちばん勝ちそうな馬から付けるので、
市場だけの順（人気の順）にならないよう、この予想の勝つ確率を使う。買い目には使わない。
学び方は研究の g_shift.fit そのもの（その年より前の確定オッズと着順で学ぶ）。学んだものを本番の作業フォルダの live/交流重賞/models/ に置き、発走前は当てるだけにする。
学ぶ行の数か最後の日が変われば（年が替わった・過去の行が直った）、別の名前で学び直す。
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path

import pandas as pd

import graded_places  # noqa: F401
import g_shift
from graded_model import ROOT


def path_of(features: pd.DataFrame, year: int, root: Path = ROOT) -> Path:
    """その年のモデルの置き場。名前に、学ぶ行（その年より前の、確定の単勝のある行）の数と最後の日を入れる。"""
    past = features[(features["race_date"] < f"{year}-01-01") & (features["race_date"] >= g_shift.FROM) & (features["final_win"] > 0)]
    return root / f"見立て-{year}-{len(past)}行-{past['race_date'].max()}.pkl"


def ready(features: pd.DataFrame, year: int, root: Path = ROOT) -> tuple[dict[str, object], bool]:
    """（``features``〔graded/c03_features.build の表〕の、その年より前の行で学んだモデル, 今回学んだか）。置いてあれば、それを読む。"""
    path = path_of(features, year, root)
    if path.exists():
        return pickle.loads(path.read_bytes()), False
    model = g_shift.fit(features, f"{year}-01-01")
    part = path.with_name(f"{path.name}.{os.getpid()}.part")          # 書きかけを読ませないように、別の名前で書いてから名前を替える
    part.parent.mkdir(parents=True, exist_ok=True)
    part.write_bytes(pickle.dumps(model))
    os.replace(part, path)
    return model, True


def chances(model: dict[str, object], rows: pd.DataFrame, win: dict[int, float]) -> dict[int, float]:
    """馬番 → 勝つ確率。``rows`` はそのレースの材料の行、``win`` は買う時刻の単勝オッズ（オッズの無い馬は入らない）。"""
    priced = rows.assign(win=rows["horse_no"].astype(int).map(win).astype(float))
    out = g_shift.apply(model, priced, "win")
    return dict(zip(out["horse_no"].astype(int), out["p"].astype(float)))
