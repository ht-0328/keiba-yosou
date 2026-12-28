"""交流重賞の研究の共通の決めごと（置き場・期間・レースの一覧・集計の小さな部品）。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import base  # noqa: E402
import common  # noqa: E402

OUT = base.REPORTS / "graded"
DATA = OUT / "data"
JRA_FACTS = base.DATA / "facts-jra.parquet"
#: 研究で読む行の終わり（この日より前だけ）。最後の評価のときだけ evaluate_final.py が後ろへ動かす。
RESEARCH_END = base.FINAL_FROM
SEED = 20261228
JRA_SIDE = ("栗東", "美浦")


def graded_races(end: str = RESEARCH_END, first: str = "2016-01-01") -> pd.DataFrame:
    table = pd.read_parquet(base.DATA / "races.parquet")
    return table[(table["target"] == base.GRADED) & (table["date"] >= first) & (table["date"] < end)].reset_index(drop=True)


def boot_rate(paid: np.ndarray, stake: np.ndarray, rounds: int = 4000) -> tuple[float, float]:
    """レース単位の再抽出で出した、回収率の 95% の幅。"""
    rng = np.random.default_rng(SEED)
    pick = rng.integers(0, len(paid), (rounds, len(paid)))
    rate = paid[pick].sum(axis=1) / np.maximum(stake[pick].sum(axis=1), 1)
    return tuple(np.quantile(rate, [0.025, 0.975]))


def softmax_by(score: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """レースごと（``codes`` = 0 から始まるレースの番号）の softmax。"""
    top = np.full(codes.max() + 1, -np.inf)
    np.maximum.at(top, codes, score)
    value = np.exp(score - top[codes])
    return value / np.bincount(codes, value)[codes]


def stale(path: Path, *sources: Path) -> bool:
    """作り置きが無い、または元のファイルより古い（作り直しが要る）。"""
    return not path.exists() or any(path.stat().st_mtime < source.stat().st_mtime for source in sources)


def write(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
