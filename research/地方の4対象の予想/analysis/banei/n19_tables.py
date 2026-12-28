"""主な時刻（14 分前）の3つの形の表を作って保存する。 n19_tables.py <種をカンマ区切り> [分前] → data/main-<形>-horses.parquet・data/cand-main-<形>.parquet"""

from __future__ import annotations

import sys

import runs
import common
import pipeline

NAMES = {"使う": "seen", "使わない": "blind", "混ぜる": "mix"}


def main() -> None:
    common.lower_priority()
    seeds, minutes = [int(name) for name in sys.argv[1].split(",")], int(sys.argv[2]) if len(sys.argv) > 2 else 14
    tail = "" if minutes == 14 else f"-K{minutes}"
    for form, (horses, table) in pipeline.tables("作る＋選ぶ", minutes, seeds).items():
        horses.to_parquet(runs.DATA / f"main-{NAMES[form]}{tail}-horses.parquet", index=False)
        table.to_parquet(runs.DATA / f"cand-main-{NAMES[form]}{tail}.parquet", index=False)
        print(form, len(table), flush=True)


if __name__ == "__main__":
    main()
