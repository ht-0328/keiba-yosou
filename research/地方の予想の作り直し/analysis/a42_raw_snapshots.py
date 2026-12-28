"""時系列オッズの元ファイルから、買う時刻の断面をそのまま抜き出す（単勝・複勝・枠連、または馬連。票数も入ったまま）。

    uv run python "research/地方の予想の作り直し/analysis/a42_raw_snapshots.py" 0B41 [何レースおきに読むか]
    uv run python "research/地方の予想の作り直し/analysis/a42_raw_snapshots.py" 0B42

- 読むのは NV-Link が残した元ファイルだけ（NV-Link も元DB も使わない）。残す断面は、発走 15・12・10・8 分前に見えていたものと、その 10 分前・30 分前のもの、確定のもの。
- 最後の評価の期間（common.TEST_FROM 以降）は読まない。
- 出力は data/raw-<種別>.parquet（race_id・date・which・at・raw）。raw は届いたままの1断面。読み方は raw_odds.py。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402
import raw_odds  # noqa: E402

OFFSETS = (8, 10, 12, 15, 22, 42)
FROM = "2024-01-01"


def post_times(until: str = common.TEST_FROM) -> pd.DataFrame:
    """発走時刻の分かるレース（race_id・date・key・post）。"""
    races = pd.read_parquet(common.DATA / "races.parquet", columns=["race_id", "post_time"])
    races = races[races["post_time"].astype(str).str.fullmatch(r"\d{4}")].copy()
    races["date"] = races["race_id"].str[:4] + "-" + races["race_id"].str[4:6] + "-" + races["race_id"].str[6:8]
    races = races[(races["date"] >= FROM) & (races["date"] < until)]
    races["key"] = races["race_id"].str[:10] + races["race_id"].str[14:16]
    races["post"] = races["post_time"].str[:2].astype(int) * 60 + races["post_time"].str[2:].astype(int)
    return races.sort_values("race_id").reset_index(drop=True)


def extract(spec: str, races: pd.DataFrame) -> pd.DataFrame:
    rows, missing, started = [], 0, time.perf_counter()
    for number, race in enumerate(races.itertuples(), 1):
        path = raw_odds.CACHE / race.key[:4] / f"{spec}{race.key}.rtd"
        try:
            found = raw_odds.records(path)
        except FileNotFoundError:
            missing += 1
            continue
        for which, (at, record) in raw_odds.choose(found, race.post, OFFSETS).items():
            rows.append((race.race_id, race.date, which, race.post - at, record))
        if number % 5000 == 0:
            print(f"{number:,}/{len(races):,} レース（{time.perf_counter() - started:.0f} 秒）", flush=True)
    print(f"{spec}: {len(races) - missing:,} レースを読んだ・ファイルの無いレース {missing:,}（{time.perf_counter() - started:.0f} 秒）", flush=True)
    return pd.DataFrame(rows, columns=["race_id", "date", "which", "minutes_before", "raw"])


def main() -> None:
    common.lower_priority()
    spec, step = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1
    table = extract(spec, post_times().iloc[::step])
    print(table.groupby("which")["minutes_before"].describe()[["count", "min", "50%", "max"]].to_string(), flush=True)
    if step == 1:
        table.to_parquet(common.DATA / f"raw-{spec}.parquet", index=False, compression="zstd")


if __name__ == "__main__":
    main()
