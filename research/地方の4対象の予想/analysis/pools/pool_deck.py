"""レース × 馬番の表（買う時刻のオッズ・枠番・着順・確定オッズ）を、対象ごとに作って読む部品。

    uv run python "research/地方の4対象の予想/analysis/pools/pool_deck.py"          # 全部（馬連が増えたら流し直す）

- 対象の4つのほかに「平地の他場」（4対象に入らない地方の平地。2024-01〜2026-03。払戻の見込みを学ぶときの足しにだけ使う）を作る。
- 断面が古すぎる（base.STALE_MINUTES 分を超える）レースは入れない。
- 最後の評価の期間（base.FINAL_FROM 以降）は読まない。
- 馬連は、元ファイルを取れたレースだけ入る（無いレースは全部 NaN）。
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pool_paths  # noqa: E402
import base  # noqa: E402
import common  # noqa: E402
import raw_odds  # noqa: E402

HORSES, FRAMES = raw_odds.HORSES, raw_odds.FRAMES
OTHERS = "平地の他場"
#: 主に使う 14・12 分前（通知が 10・8 分前に始めたときに、手元に届いている発表分）と、参考の 10 分前。
MINUTES = (14, 12, 10)
#: 「平地の他場」に使う前の研究の断面には 14 分前が無いので、1分早い 15 分前で代える。
OLD_MINUTES = {14: 15}
#: 発走前のオッズが残っている初日。
LIVE_FROM = "2024-01-01"


@dataclass
class Deck:
    """最初の軸がレース。馬の軸は馬番 − 1、枠の軸は枠番 − 1。いない所は NaN（frames は 0）。"""

    race_id: np.ndarray
    date: np.ndarray
    win: np.ndarray
    place_low: np.ndarray
    place_high: np.ndarray
    bracket: np.ndarray
    quinella: np.ndarray
    frames: np.ndarray
    finish: np.ndarray
    final_win: np.ndarray

    def take(self, keep: np.ndarray) -> "Deck":
        return Deck(**{name: value[keep] for name, value in self.__dict__.items()})


def grid(ids: np.ndarray, table: pd.DataFrame, value: str, size: int = HORSES, columns: tuple[str, ...] = ("horse_no",)) -> np.ndarray:
    """縦長の表を、レース × 馬番（× 馬番）の表にする。"""
    out = np.full((len(ids), *[size] * len(columns)), np.nan)
    row = pd.Index(ids).get_indexer(table["race_id"])
    places = [table[name].to_numpy(int) - 1 for name in columns]
    good = (row >= 0) & np.all([(at >= 0) & (at < size) for at in places], axis=0)
    out[(row[good], *[at[good] for at in places])] = table[value].to_numpy(float)[good]
    return out


def runners(ids: np.ndarray, others: bool) -> pd.DataFrame:
    """出走馬の race_id・horse_no・frame・finish・final_win。"""
    if not others:
        return pd.read_parquet(base.DATA / "entries.parquet", columns=["race_id", "horse_no", "frame", "finish", "final_win"], filters=[("race_id", "in", list(ids))])
    table = pd.read_parquet(common.DATA / "deck-K10.parquet", columns=["race_id", "race_date", "horse_no", "frame_no", "finish", "final_win"], filters=[("race_date", "<", base.FINAL_FROM)])
    return table[table["race_id"].isin(set(ids))].rename(columns={"frame_no": "frame"}).drop(columns="race_date")


def raw_rows(target: str, minutes: int) -> pd.DataFrame:
    """その対象の、買う時刻の断面（race_id・date・raw）。"""
    races = pd.read_parquet(base.DATA / "races.parquet", columns=["race_id", "date", "target"])
    races = races[(races["date"] >= LIVE_FROM) & (races["date"] < base.FINAL_FROM)]
    if target == OTHERS:
        ids = set(races.loc[races["target"] == base.OTHER, "race_id"])
        raw = pd.read_parquet(common.DATA / "raw-0B41.parquet", columns=["race_id", "minutes_before", "raw"], filters=[("which", "==", f"K{OLD_MINUTES.get(minutes, minutes)}"), ("date", "<", base.FINAL_FROM)])
    else:
        ids = set(races.loc[races["target"] == target, "race_id"])
        raw = pd.read_parquet(base.DATA / "raw-0B41.parquet", columns=["race_id", "minutes_before", "raw"], filters=[("which", "==", f"K{minutes}")])
    raw = raw[raw["race_id"].isin(ids) & (raw["minutes_before"] - minutes <= base.STALE_MINUTES)]
    return raw.merge(races[["race_id", "date"]], on="race_id").sort_values(["date", "race_id"]).reset_index(drop=True)


def live_quinella(ids: np.ndarray, minutes: int) -> np.ndarray:
    out = np.full((len(ids), HORSES, HORSES), np.nan)
    path = base.DATA / "raw-0B42.parquet"
    if path.exists():
        raw = pd.read_parquet(path, columns=["race_id", "minutes_before", "raw"], filters=[("which", "==", f"K{minutes}")])
        raw = raw[raw["race_id"].isin(set(ids)) & (raw["minutes_before"] - minutes <= base.STALE_MINUTES)].reset_index(drop=True)
        if len(raw):
            out[pd.Index(ids).get_indexer(raw["race_id"])] = raw_odds.parse_o2(raw["raw"])["quinella"]
    return out


def build(target: str, minutes: int) -> Deck:
    raw = raw_rows(target, minutes)
    ids = raw["race_id"].to_numpy(str)
    seen = raw_odds.parse_o1(raw["raw"])
    table = runners(ids, target == OTHERS)
    frames = np.nan_to_num(grid(ids, table, "frame")).astype(int)
    here = np.isfinite(seen["win"]) & (frames > 0)
    deck = Deck(ids, raw["date"].to_numpy(str), *[np.where(here, seen[name], np.nan) for name in ("win", "place_low", "place_high")], seen["bracket"], live_quinella(ids, minutes),
                np.where(here, frames, 0), grid(ids, table, "finish"), grid(ids, table, "final_win"))
    return deck.take(here.sum(axis=1) >= 4)


def path(target: str, minutes: int) -> Path:
    return pool_paths.DATA / f"deck-{target}-K{minutes}.npz"


def load(target: str, minutes: int) -> Deck:
    with np.load(path(target, minutes)) as saved:
        deck = Deck(**{name: saved[name] for name in saved.files})
    deck.final_win = np.where(deck.final_win > 0, deck.final_win, np.nan)          # 取消の馬の 0 を「無い」にする
    return deck.take(deck.date < base.FINAL_FROM)


def main() -> None:
    common.lower_priority()
    for target in (*base.TARGETS, OTHERS):
        for minutes in MINUTES:
            deck = build(target, minutes)
            np.savez_compressed(path(target, minutes), **deck.__dict__)
            print(f"{target} K{minutes}: {len(deck.race_id):,} レース・枠連あり {np.isfinite(deck.bracket).any(axis=(1, 2)).mean():.1%}・馬連あり {np.isfinite(deck.quinella).any(axis=(1, 2)).mean():.1%}・{min(deck.date)}〜{max(deck.date)}", flush=True)


if __name__ == "__main__":
    main()
