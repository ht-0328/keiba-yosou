"""発走前のオッズの断面（単複枠 0B41・馬連 0B42）を、取得済みの元ファイルから抜き出す。

    PYTHONUTF8=1 .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/single/s01_snapshots.py" 南関東 < /dev/null

- 発走 K 分前に見えていた断面 = 発表時刻が「発走 − K 分」以前で、いちばん新しい発売中の断面（b03_snapshots.py と同じ読み方）。
- 元DB は使わない。4対象の研究の表（data/raw-0B41*.parquet）は書き換えず、単勝の探索/<対象>/snap-<種類>.parquet に書く。
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

import places

import base  # noqa: E402
import raw_odds  # noqa: E402

SPECS = ("0B41", "0B42")
WORKERS, CHUNK = 6, 300


def plan(target: str) -> pd.DataFrame:
    """抜き出すレース（race_id・元ファイルの鍵・発走の時刻（0 時からの分））。"""
    races = pd.read_parquet(base.DATA / "races.parquet")
    races = races[(races["target"] == target) & (races["date"] >= places.FIRST[target]) & races["post_time"].fillna("").str.fullmatch(r"\d{4}")]
    post = races["post_time"].str[:2].astype(int) * 60 + races["post_time"].str[2:].astype(int)
    return pd.DataFrame({"race_id": races["race_id"], "key": races["race_id"].str[:10] + races["race_id"].str[14:16], "post": post}).reset_index(drop=True)


def read(job: tuple[str, list[tuple[str, str, int]]]) -> list[tuple]:
    """1かたまりのレースの断面（race_id・時刻の名前・発走の何分前か・中身）。元ファイルの無いレースは入らない。"""
    spec, races = job
    rows = []
    for race_id, key, post in races:
        path = raw_odds.CACHE / key[:4] / f"{spec}{key}.rtd"
        if path.exists():
            rows += [(race_id, which, post - at, raw) for which, (at, raw) in raw_odds.choose(raw_odds.records(path), post, places.OFFSETS).items()]
    return rows


def main() -> None:
    target = sys.argv[1]
    out = places.folder(target)
    out.mkdir(parents=True, exist_ok=True)
    races = plan(target)
    items = list(races.itertuples(index=False, name=None))
    for spec in SPECS:
        started = time.perf_counter()
        with ProcessPoolExecutor(WORKERS) as pool:
            rows = [row for part in pool.map(read, [(spec, items[at:at + CHUNK]) for at in range(0, len(items), CHUNK)]) for row in part]
        table = pd.DataFrame(rows, columns=["race_id", "which", "minutes_before", "raw"])
        table.to_parquet(out / f"snap-{spec}.parquet", index=False, compression="zstd")
        print(f"{spec}: {len(races):,} レース中 {table['race_id'].nunique():,} レース・{len(table):,} 断面（{time.perf_counter() - started:.0f} 秒）", flush=True)


if __name__ == "__main__":
    main()
