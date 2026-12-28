"""南関東の「買う時刻の表」を、古い時刻・5分おきに届く版でも作る部品と、南関東の部品の置き場を自分の所へ移す部品。

南関東の材料には、断面のオッズのほかに、5・10・20・45 分前からの動き・発表の回数・断面の古さが入るので、断面を差し替えるだけでは足りず、表を作り直す。
作り方は south/decks.py と同じ部品（a05・a08）。5分おきの版は、届いた発表の行だけを残してから作る。
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "south")]

import setup  # noqa: E402
import a05_snapshots  # noqa: E402
import a08_deck  # noqa: E402
import ahead  # noqa: E402
import base  # noqa: E402
import decks  # noqa: E402
import old_odds  # noqa: E402

RESEARCH = setup.DATA
MIDDLE = "1"


def folder_of(series: str) -> Path:
    """届き方ごとの置き場（deck・moves・raw を、南関東の部品と同じ名前で置く）。"""
    return old_odds.DATA / "南関東" / series


@contextmanager
def moved(folder: Path) -> Iterator[None]:
    """南関東の部品が読み書きする置き場を、``folder`` に移す。"""
    folder.mkdir(parents=True, exist_ok=True)
    kept, setup.DATA = setup.DATA, folder
    try:
        yield
    finally:
        setup.DATA = kept


def arrived(table: pd.DataFrame, post: pd.Series, minutes: int, remainder: int | None) -> pd.DataFrame:
    """断片のうち、発走 −``minutes`` 分までに届いた発表の行だけ（確定の行は残す）。``post`` は レースの番号 k → 発走の時刻（0 時からの分）。"""
    if remainder is None:
        return table
    middle = table["kubun"] == MIDDLE
    times = table.loc[middle, ["k", "t"]].drop_duplicates().sort_values(["k", "t"])
    times["arrive"] = times.groupby("k")["t"].transform(lambda values: old_odds.arrivals(values.to_numpy(), remainder)).astype("int64")
    good = times[times["arrive"] <= times["k"].map(post) - minutes]
    return pd.concat([table[middle].merge(good[["k", "t"]], on=["k", "t"]), table[~middle]], ignore_index=True)


def make(wanted: dict[str, tuple[int, ...]], last: str = "") -> pd.DataFrame:
    """``wanted``（届き方 → 分）の表を作って保存する。返すのは、表ごとの頭数・レース数・断面の古さ。``last`` は decks.make と同じ。"""
    first, end = ahead.span(last) if last else (decks.FIRST, base.FINAL_FROM)
    races = decks.south_races(first, end)
    table, facts, post = decks.snapshots(set(races["key"])), decks.features(first, end, set(races["race_id"])), a05_snapshots.post_times()
    print(f"断面の行 {len(table):,}・レース {table['k'].nunique():,} / {len(races):,}", flush=True)
    rows = []
    for series, offsets in wanted.items():
        remainder, folder = old_odds.SERIES[series], folder_of(series)
        folder.mkdir(parents=True, exist_ok=True)
        for offset in offsets:
            snap = a05_snapshots.build(arrived(table, post.set_index("k")["post"], offset, remainder), post, (offset,))[offset]
            deck = a08_deck.build(snap, facts)
            deck.to_parquet(folder / f"deck-K{offset}{ahead.ending(last)}.parquet", index=False)
            age = deck.drop_duplicates("race_id")["age"]
            rows.append({"届き方": series, "分": offset, "期間": last or "作る＋選ぶ", "頭": len(deck), "レース": deck["race_id"].nunique(), "断面の古さ（まん中）": age.median(), "9割点": age.quantile(0.9),
                         "発表の回数（まん中）": deck.drop_duplicates("race_id")["snaps"].median()})
            print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def same_deck(offset: int, last: str = "") -> str:
    """作り直した「全部が届く」表が、研究で保存した表と同じかを1行で。"""
    name = f"deck-K{offset}{ahead.ending(last)}.parquet"
    old, new = pd.read_parquet(RESEARCH / name), pd.read_parquet(folder_of(old_odds.ALL) / name)
    if len(old) != len(new) or list(old.columns) != list(new.columns):
        return f"{name}: 形が違う（保存 {old.shape}・今回 {new.shape}）"
    different = [column for column in old if not _equal(old[column], new[column])]
    return f"{name}: {len(old):,} 頭・違う列 {different or 'なし'}"


def _equal(old: pd.Series, new: pd.Series) -> bool:
    if pd.api.types.is_float_dtype(old):
        return bool(np.array_equal(old.to_numpy(), new.to_numpy(), equal_nan=True))
    return bool((old.fillna("") == new.fillna("")).all()) if old.dtype == object else old.equals(new)
