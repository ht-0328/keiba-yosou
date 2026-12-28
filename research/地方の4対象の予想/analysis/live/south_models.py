"""南関東の、発走前に学び直さずに使うもの: 月ごとのオッズの動きのモデルと、値付けの係数。1回作ったら、本番の作業フォルダに置いて使い回す。

決めた方式（south/pipeline.py の last）は、判断のたびに、次の2つを作り直している。どちらも、判断するレースより前のレースだけで決まるので、置いておける。
- オッズの動き（south/moves.py）: 月 M のレースには、M の1日より前のレースだけで学んだモデル。学ぶ行の数が同じなら同じモデルなので、行の数を名前に入れて置く
  （月の初めに、前の月の終わりのレースの結果が朝の準備で足されると、行の数が変わり、新しいモデルを学ぶ。並行記録が、あとから作るものと同じになる）。
- 値付けの係数: 単勝の値付け（pricing.learn）と枠連の重み（frame_value.learn）。最後の評価の期間の初日より前の、作る＋選ぶのレースだけで決まり、日が進んでも変わらない。
学ぶのに時間がかかるので、朝の準備が ``warm`` を呼んで、先に作っておく。置いてなければ、判断のときに作る（そのレースだけ遅くなる）。
"""

from __future__ import annotations

import contextlib
import os
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import pandas as pd

import live_places  # noqa: F401
import base
import places

SOUTH = places.HERE.parent / "south"
if str(SOUTH) not in sys.path:
    sys.path.insert(0, str(SOUTH))

import setup  # noqa: E402
import ahead  # noqa: E402
import board  # noqa: E402
import chosen  # noqa: E402
import moves  # noqa: E402
import pipeline  # noqa: E402
import pricing  # noqa: E402

FOLDER = places.WORK / "live" / base.SOUTH / "models"
MINUTES = live_places.MODEL_MINUTES
KINDS = ("drift_all", "drift_win")


@dataclass(frozen=True)
class Constants:
    """値付けの係数（単勝の値付けと、枠連の重み）。"""

    single: pricing.Plan
    frame_weights: dict[str, list[float]]


def swap(text: str, path: Path) -> None:
    """書きかけを読ませないように、別の名前で書いてから入れ替える。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    part.write_text(text, encoding="utf-8", newline="\n")
    os.replace(part, path)


def moves_files(month: str, counts: dict[str, int]) -> dict[str, Path]:
    return {kind: FOLDER / f"moves-K{MINUTES}-{month}-{kind}-{counts[kind]}.txt" for kind in KINDS}


def learn_moves(month: str, rows: pd.DataFrame, features: list[str], files: dict[str, Path]) -> None:
    """その月のモデルを学んで置く（south/moves.py の predict の、1つの月の分と同じ）。"""
    plan, past = moves.tree_plan(rows, features), rows[rows["race_date"] < f"{month}-01"]
    for kind, some in moves.parts(past).items():
        trees, base_rows = plan[kind]
        model = moves.fit(some, features, max(30, int(round(trees * (len(some) / base_rows) ** 0.5))))
        swap(model.model_to_string(), files[kind])


def moves_models(month: str) -> tuple[dict[str, lgb.Booster], dict[str, str]]:
    """その月のレースに使う、オッズの動きのモデル（目的ごと）と、そのファイルの名前。"""
    deck, features = moves.load(MINUTES, ahead.LAST)
    rows = moves.learnable(deck)
    past = rows[rows["race_date"] < f"{month}-01"]
    files = moves_files(month, {kind: len(some) for kind, some in moves.parts(past).items()})
    if not all(path.exists() for path in files.values()):
        with contextlib.redirect_stdout(sys.stderr):
            learn_moves(month, rows, features, files)
    return {kind: lgb.Booster(model_str=path.read_text(encoding="utf-8")) for kind, path in files.items()}, {kind: path.name for kind, path in files.items()}


def constants_file() -> Path:
    """係数の置き場。もとの表（作る＋選ぶの予想と候補）か、枠連の部品が変わったら、名前が変わる。"""
    sources = (setup.DATA / f"raw-K{MINUTES}.parquet", setup.DATA / f"deck-K{MINUTES}.parquet", setup.DATA / f"moves-K{MINUTES}.parquet", SOUTH / "frame_value.py", SOUTH / "pricing.py")
    stamp = max(int(source.stat().st_mtime) for source in sources)
    return FOLDER / f"constants-K{MINUTES}-{chosen.FORM}-{stamp}.pkl"


def learn_constants() -> Constants:
    """south/pipeline.py の last が、判断のたびに作っている係数と同じもの。"""
    before = board.build(MINUTES, form=chosen.FORM)
    learned = pipeline.priced(MINUTES, chosen.FORM, before)
    learned = learned[(learned["ticket"] == "単勝") & (learned["race_date"] < ahead.span(ahead.LAST)[0])]
    return Constants(pricing.learn(learned, "単勝"), pipeline.weights(MINUTES, before))


def constants() -> tuple[Constants, str]:
    """値付けの係数と、そのファイルの名前。"""
    path = constants_file()
    if not path.exists():
        with contextlib.redirect_stdout(sys.stderr):
            found = learn_constants()
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(f"{path.name}.{os.getpid()}.part")
        part.write_bytes(pickle.dumps(found))
        os.replace(part, path)
    return pickle.loads(path.read_bytes()), path.name


def warm(day: str) -> dict[str, str]:
    """朝の準備が呼ぶ: その日のレースに使うモデルと係数を、先に作っておく。作った（か、もうあった）ファイルの名前を返す。"""
    _, names = moves_models(day[:7])
    return names | {"値付けの係数": constants()[1]}
