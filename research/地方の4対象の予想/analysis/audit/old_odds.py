"""古いオッズで決めたときの成績を数えるための、断面の作り方・読み方と、共通部品（odds.live）への差し替え。

- 断面 = 発走 −K 分までに届いた、いちばん新しい発売中の発表。表は a11_old_sections.py が作る（audit/古いオッズ/data/断面.parquet。1行 = 1レース × 届き方 × 分）。
- 届き方: 「全部」は発表の全部が、発表と同時に届いたことにする（b03_snapshots.py と同じ）。
  「5分おき」は、分を 5 で割った余りが決まった時刻にだけ、そのときまでの最後の発表が届く。発表が1分おきの時期では「その余りの分の発表だけを残す」と同じになる。
  もともと5分より広い間隔の時期（2024-01〜10 など）は、発表を1つも減らさない（届く時刻が最大4分おくれるだけ）。
- ``OldOdds`` は odds._raw の代わり。買い方の部品は変えずに、読む断面だけを差し替える。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

import base
import odds
import raw_odds

OUT = base.REPORTS / "audit" / "古いオッズ"
DATA = OUT / "data"
SECTIONS = DATA / "断面.parquet"
SPEC = "0B41"
ALL, FIVE, FIVE_REAL = "全部", "5分おき・余り0", "5分おき・余り4"
#: 届き方 → 届く時刻の「分を 5 で割った余り」。余り 0 は依頼の「分が 5 の倍数のもの」、余り 4 は 2026-12-26 からの実際の並び（発走の分は 5 の倍数なので、発走の 1・6・11・16・21 分前の発表になる）。
SERIES = {ALL: None, FIVE: 0, FIVE_REAL: 4}
EVERY = 5
NEVER = np.iinfo(np.int64).max
LEARNED = 14          # 決めた方式のモデルが学んだ分


@dataclass(frozen=True)
class Version:
    """数える版: 届き方と、買う時刻（発走の何分前までに届いた発表を使うか）。"""

    name: str
    series: str
    minutes: int


#: 主に数える版。K14 は、保存済みの買い目と同じになることの確かめ。
VERSIONS = (Version("K14", ALL, 14), Version("K17", ALL, 17), Version("K20", ALL, 20), Version("K22", ALL, 22),
            Version("5分おき0-K17", FIVE, 17), Version("5分おき4-K17", FIVE_REAL, 17), Version("5分おき4-K16", FIVE_REAL, 16))
#: 参考に、その時刻のオッズで学び直した版も数えるもの。
RELEARNED = VERSIONS[1:4]
#: 参考の、買う時刻より新しい側（通知には届かない分）。14 分前より後ろの成績が落ちるのが「オッズが古いから」なのか「14 分前だけがたまたま良いから」なのかを見分けるために数える。
FRESHER = (Version("K12", ALL, 12), Version("K10", ALL, 10))
FRESHER_WORD = "新しい側"


def wanted(words: Sequence[str]) -> tuple[Version, ...]:
    """道具に渡した言葉から、作る版（「新しい側」があれば、参考の版だけ）。"""
    return FRESHER if FRESHER_WORD in words else VERSIONS


def again(version: Version) -> str:
    """学び直した版の名前。"""
    return f"{version.name}・学び直し"


def arrivals(times: np.ndarray, remainder: int | None) -> np.ndarray:
    """発表ごとの、届く時刻。``times`` は発表の時刻（小さい順・重なりなし）。次の発表に追い越されて届かないものは NEVER。"""
    times = np.asarray(times, dtype=np.int64)
    if remainder is None or not len(times):
        return times
    arrive = times + (remainder - times) % EVERY
    return np.where(arrive < np.append(times[1:], NEVER), arrive, NEVER)


def announced(found: Sequence[bytes]) -> tuple[np.ndarray, list[bytes]]:
    """元ファイルの断面のうち、発売中のものの（発表の時刻。小さい順・重なりなし, 断面）。同じ分に2つあれば、あとに届いたほう（raw_odds.choose と同じ）。"""
    last = {at: record for record in found if chr(record[2]) == raw_odds.MIDDLE and (at := raw_odds.minute(record)) is not None}
    return np.array(sorted(last), dtype=np.int64), [last[at] for at in sorted(last)]


def sections(times: np.ndarray, raws: Sequence[bytes], post: int, offsets: Sequence[int], remainder: int | None) -> dict[int, tuple[int, bytes]]:
    """K → （発走の何分前の発表か, 断面）。発走 −K 分までに届いた発表が無い K は入れない。"""
    arrive, out = arrivals(times, remainder), {}
    for offset in offsets:
        seen = np.flatnonzero(arrive <= post - offset)
        if len(seen):
            out[offset] = (int(post - times[seen[-1]]), raws[seen[-1]])
    return out


class OldOdds:
    """odds._raw の代わり。``series`` は届き方、``shown`` は {部品が求める分: 実際に使う断面の分}（書いていない分は、求められた分のまま）。

    断面の古さ（odds.live の age）が「実際に使う断面の分」から数えた値になるように、minutes_before には（求める分 − 使う分）を足して返す。
    決めた方式の部品には分（14）で決まるモデルがあるので、モデルは 14 分前のまま、断面だけを K 分前にするときに ``shown={14: K}`` を渡す。
    """

    def __init__(self, series: str = ALL, shown: Mapping[int, int] | None = None, table: pd.DataFrame | None = None) -> None:
        rows = pd.read_parquet(SECTIONS, filters=[("series", "==", series)]) if table is None else table[table["series"] == series]
        self._shown, self._by = dict(shown or {}), dict(iter(rows.groupby("minutes")))

    def __call__(self, spec: str, target: str, period: str, which: str) -> pd.DataFrame:
        if spec != SPEC or not which.startswith("K"):
            raise ValueError(f"用意していない断面です: {spec} {which}")
        label = int(which[1:])
        minutes = self._shown.get(label, label)
        rows = self._by[minutes]
        rows = rows[rows["race_id"].isin(set(odds.races(target, period)["race_id"]))]
        rows = rows.assign(which=which, minutes_before=rows["minutes_before"] + label - minutes)
        return rows[["race_id", "which", "minutes_before", "raw"]].sort_values("race_id").reset_index(drop=True)
