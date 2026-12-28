"""南関東の買い目を作り直して、保存された買い目と比べる部品（s01〜 が使う）。最後の評価の期間は読まない。"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "south")]

import setup  # noqa: E402
import backtest  # noqa: E402
import base  # noqa: E402
import candidates  # noqa: E402
import chosen  # noqa: E402
import pair_value  # noqa: E402
import pipeline  # noqa: E402
import pricing  # noqa: E402

KEYS = ["race_id", "ticket", "a", "b"]
OUT = base.REPORTS / "audit" / "data"
PERIODS = ("作る", "選ぶ")


def races() -> pd.DataFrame:
    return pd.concat([pipeline.races_of(name) for name in PERIODS], ignore_index=True)


def saved(offset: int) -> pd.DataFrame:
    """保存された買い目（作る＋選ぶ）。"""
    return pd.concat([pd.read_parquet(base.DATA / f"bets-{setup.TARGET}-{name}-K{offset}.parquet") for name in PERIODS], ignore_index=True)


def bets(horses: pd.DataFrame, options: pd.DataFrame, rule=chosen.RULE) -> pd.DataFrame:
    """盤と候補から、本番と同じ関数で選んだ買い目。"""
    given = backtest.inputs(horses, options, races(), horses.head(0))
    return backtest.bets_only(given, races(), rule)


def differ(left: pd.DataFrame, right: pd.DataFrame, before: str = "9999") -> list[str]:
    """買い目が1つでも違うレース（``before`` = 日付8けたより前だけ）。"""
    names = [{race: tuple(sorted(map(tuple, some[KEYS[1:]].astype({"a": int, "b": int}).to_numpy().tolist()))) for race, some in table[table["race_id"].str[:8] < before].groupby("race_id")} for table in (left, right)]
    return sorted(race for race in names[0].keys() | names[1].keys() if names[0].get(race) != names[1].get(race))


def single_priced(horses: pd.DataFrame, offset: int) -> pd.DataFrame:
    """単勝だけを、pricing.walk と同じ決まり（作るは半年を入れ替え、選ぶは作るの全部）で値付けしたもの。"""
    return walked(candidates.single_rows(horses, candidates.bracket_strength(horses, offset, "作る＋選ぶ")))


def walked(rows: pd.DataFrame) -> pd.DataFrame:
    end, split, date = setup.PERIODS["作る"][1], pair_value.SPLIT, rows["race_date"]
    early, late, after = date < split, (date >= split) & (date < end), date >= end
    return pd.concat([pricing.apply(rows[use], "単勝", pricing.learn(rows[from_], "単勝")) for use, from_ in ((early, late), (late, early), (after, date < end))], ignore_index=True)
