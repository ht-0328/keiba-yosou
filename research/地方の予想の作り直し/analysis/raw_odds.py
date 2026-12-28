"""NV-Link が手元に残した時系列オッズの元ファイル（.rtd）を読む部品。NV-Link も元DB も使わない（読むだけ）。

- 元ファイルは zip で、1つの断面が1つの中身になっている。末尾の目次の形がふつうの zip と違い zipfile では開けないので、先頭から順に読む。
- 0B41（O1。単勝・複勝・枠連）と 0B42（O2。馬連）で、見出し（種別・データ区分・開催日・発表時刻）の並びは同じ。オッズの並びだけが違う。
- 桁の位置は JV-Data 仕様書の O1（962 バイト）・O2（2,042 バイト）と同じ。オッズは 10 倍した整数。数字でない所（発売なし・取消）は NaN にする。
"""

from __future__ import annotations

import struct
import zlib
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

CACHE = Path("C:/UmaConn/chiho.k-ba/data/cache")
_MAGIC = b"PK\x03\x04"
MIDDLE = "1"          # データ区分 1 = 発売中の断面
HORSES = 18
FRAMES = 8


def records(path: Path) -> list[bytes]:
    """元ファイルの中の断面を、届いた順に返す。途中で切れたファイルは、読めた所まで。"""
    data = path.read_bytes()
    out, at = [], 0
    while data[at:at + 4] == _MAGIC:
        method = struct.unpack("<H", data[at + 8:at + 10])[0]
        packed, _, name, extra = struct.unpack("<IIHH", data[at + 18:at + 30])
        start = at + 30 + name + extra
        body = data[start:start + packed]
        if len(body) < packed:
            break
        out.append(zlib.decompress(body, -15) if method == 8 else body)
        at = start + packed
    return out


def minute(record: bytes) -> int | None:
    """断面の発表時刻を、開催日の 0 時からの分で返す（前日発売は負の数）。読めなければ None。"""
    text = record[11:19] + record[27:35]
    if not text.isdigit():
        return None
    year, month, day = int(text[:4]), int(text[4:6]), int(text[6:8])
    try:
        race_day = date(year, month, day)
        announced = date(year, int(text[8:10]), int(text[10:12]))
    except ValueError:
        return None
    gap = (announced - race_day).days
    if abs(gap) > 180:          # 年をまたぐ前日発売
        gap -= 365 * (1 if gap > 0 else -1)
    return gap * 1440 + int(text[12:14]) * 60 + int(text[14:16])


def choose(found: list[bytes], post: int, offsets: tuple[int, ...]) -> dict[str, tuple[int, bytes]]:
    """発走 K 分前に見えていた断面（発表時刻が「発走 − K 分」以前で、いちばん新しい発売中の断面）と、最後の確定の断面（final）。"""
    middles, final = [], None
    for record in found:
        at = minute(record)
        if at is None:
            continue
        if chr(record[2]) == MIDDLE:
            middles.append((at, record))
        else:
            final = (at, record)
    out = {}
    for offset in offsets:
        seen = [item for item in middles if item[0] <= post - offset]
        if seen:
            latest = max(at for at, _ in seen)
            out[f"K{offset}"] = [item for item in seen if item[0] == latest][-1]          # 同じ分なら、あとに届いたほう
    if final is not None:
        out["final"] = final
    return out


def numbers(block: np.ndarray) -> np.ndarray:
    """数字の文字の並び（最後の軸が桁）を数にする。数字でない文字が1つでもあれば NaN。"""
    digits = block.astype(np.int64) - 48
    good = ((digits >= 0) & (digits <= 9)).all(axis=-1)
    value = (digits * 10 ** np.arange(block.shape[-1] - 1, -1, -1, dtype=np.int64)).sum(axis=-1).astype(float)
    return np.where(good, value, np.nan)


def as_array(raws: pd.Series, size: int) -> np.ndarray:
    """断面（同じ長さの文字列）の列を、行 × 桁 の表にする。"""
    return np.frombuffer(b"".join(raws), dtype=np.uint8).reshape(len(raws), size)


def _positive(values: np.ndarray, scale: float) -> np.ndarray:
    return np.where(values > 0, values / scale, np.nan)


def parse_o1(raws: pd.Series) -> dict[str, np.ndarray]:
    """O1 の断面 → 単勝（行 × 18 頭）・複勝の下限と上限（同）・枠連（行 × 8 × 8 の上三角）・3つの票数（行 × 3。単勝・複勝・枠連）。"""
    table = as_array(raws, 962)
    win = table[:, 43:267].reshape(-1, 28, 8)[:, :HORSES]
    place = table[:, 267:603].reshape(-1, 28, 12)[:, :HORSES]
    bracket = table[:, 603:927].reshape(-1, 36, 9)
    grid = np.full((len(table), FRAMES, FRAMES), np.nan)
    first, second, odds = numbers(bracket[:, :, 0:1]), numbers(bracket[:, :, 1:2]), _positive(numbers(bracket[:, :, 2:7]), 10.0)
    row, column = np.nonzero((first >= 1) & (first <= FRAMES) & (second >= 1) & (second <= FRAMES))
    grid[row, first[row, column].astype(int) - 1, second[row, column].astype(int) - 1] = odds[row, column]
    return {"win": _positive(numbers(win[:, :, 2:6]), 10.0), "place_low": _positive(numbers(place[:, :, 2:6]), 10.0), "place_high": _positive(numbers(place[:, :, 6:10]), 10.0),
            "bracket": grid, "totals": np.stack([_total(table[:, first_:first_ + 11]) for first_ in (927, 938, 949)], axis=1)}


def parse_o2(raws: pd.Series) -> dict[str, np.ndarray]:
    """O2 の断面 → 馬連（行 × 18 × 18 の上三角）・票数。"""
    table = as_array(raws, 2042)
    pairs = table[:, 40:2029].reshape(-1, 153, 13)
    grid = np.full((len(table), HORSES, HORSES), np.nan)
    first, second, odds = numbers(pairs[:, :, 0:2]), numbers(pairs[:, :, 2:4]), _positive(numbers(pairs[:, :, 4:10]), 10.0)
    row, column = np.nonzero((first >= 1) & (first <= HORSES) & (second >= 1) & (second <= HORSES))
    grid[row, first[row, column].astype(int) - 1, second[row, column].astype(int) - 1] = odds[row, column]
    return {"quinella": grid, "totals": _total(table[:, 2029:2040])}


def _total(block: np.ndarray) -> np.ndarray:
    """票数（11 桁。左を空白や 0 で埋めた数）。"""
    return numbers(np.where(block == 32, 48, block))
