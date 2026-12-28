"""4対象のレースの、発走 K 分前の断面を、届き方（old_odds.SERIES）ごとに、手元の時系列オッズの元ファイルから抜き出す。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/a11_old_sections.py"

- 共有の断面の表（data/raw-0B41*.parquet）には K17・K22 と、5分おきに届く版が無いので、自分の置き場に作る。共有の表は書き換えない。
- 作った断面のうち、共有の表にもある分が、1バイトも違わないことを確かめる。
- 数えるのは、共有の断面の表にあるレースだけ（表を作ったあとに元ファイルが届いたレースを足すと、K14 が保存済みの買い目と合わなくなる）。
出力は audit/古いオッズ/data/断面.parquet・断面の古さ.csv と、標準出力（確かめの結果）。
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import base  # noqa: E402
import b03_snapshots  # noqa: E402
import common  # noqa: E402
import old_odds  # noqa: E402
import raw_odds  # noqa: E402

#: 共有の断面の表にもある分。前からある時刻の表（南関東・ばんえい）に最後の期間を足すのにも使う。
SHARED = (1, 2, 3, 5, 8, 10, 12, 14, 15, 18, 20, 30)
#: 抜き出す分。16・21 は、2026-12-26 からの通知が実際に使った分。5分おきの版の 30 は、ばんえいが動きを見るのに使う。
OFFSETS = {old_odds.ALL: tuple(sorted({*SHARED, 16, 17, 21, 22})), old_odds.FIVE: (14, 16, 17, 30), old_odds.FIVE_REAL: (14, 16, 17, 30)}
WORKERS, CHUNK = 4, 300
SPANS = (("2020-01-01", "2024-01-01", "2020〜23年（1分おき）"), ("2024-01-01", "2024-11-01", "2024年1〜10月（15分おき）"), ("2024-11-01", "2026-09-01", "2024年11月〜2026年8月（1分おき）"),
         ("2026-09-01", "2026-10-18", "2026年9月〜10/17（2分おき）"), ("2026-10-18", "2026-11-05", "10/18〜11/4（4分おき）"), ("2026-11-05", "2026-12-26", "11/5〜12/25（1分おき）"), ("2026-12-26", "2027-01-01", "12/26〜（5分おき）"))


def series_of(key: str) -> tuple[np.ndarray, list[bytes]]:
    """1レースの元ファイルの、発走前の発表の時刻と断面。"""
    return old_odds.announced(raw_odds.records(raw_odds.CACHE / key[:4] / f"{old_odds.SPEC}{key}.rtd"))


def read(races: list[tuple[str, str, int]]) -> list[tuple]:
    common.lower_priority()
    rows = []
    for race_id, key, post in races:
        times, raws = series_of(key)
        for series, remainder in old_odds.SERIES.items():
            rows += [(race_id, series, minutes, before, raw) for minutes, (before, raw) in old_odds.sections(times, raws, post, OFFSETS[series], remainder).items()]
    return rows


def left_out(races: pd.DataFrame) -> str:
    """共有の断面の表に無いので数えないレースを、理由で分けて1行で。"""
    held = [bool(len(series_of(key)[0])) for key in races["key"]]
    late, empty = [sorted(races.loc[[one is wanted for one in held], "race_id"]) for wanted in (True, False)]
    return f"共有の断面の表に無いので、数えないレース: 表を作ったあとに元ファイルが届いた {late}・元ファイルに発走前の発表が1つも無い {empty}"


def shared_table() -> pd.DataFrame:
    """共有の断面の表のうち、比べる分の行。"""
    names = [f"K{minutes}" for minutes in SHARED]
    shared = pd.concat([pd.read_parquet(path, filters=[("which", "in", names)]) for path in sorted(base.DATA.glob("raw-0B41*.parquet"))], ignore_index=True)
    return shared.assign(minutes=shared["which"].str[1:].astype(int))


def compared(table: pd.DataFrame, shared: pd.DataFrame) -> list[str]:
    """共有の断面の表と同じ分を、1バイトずつ比べた結果。"""
    mine = table[(table["series"] == old_odds.ALL) & table["minutes"].isin(SHARED)]
    both = mine.merge(shared, on=["race_id", "minutes"], how="outer", suffixes=("", "_共有"), indicator=True)
    out = []
    for minutes, part in both.groupby("minutes"):
        pair = part[part["_merge"] == "both"]
        same = (pair["raw"] == pair["raw_共有"]) & (pair["minutes_before"] == pair["minutes_before_共有"])
        out.append(f"K{minutes}: 両方にある {len(pair):,}・同じ {int(same.sum()):,}・違う {sorted(pair.loc[~same, 'race_id'])}・自分だけ {int((part['_merge'] == 'left_only').sum())}・共有だけ {int((part['_merge'] == 'right_only').sum())}")
    return out


def ages(table: pd.DataFrame, races: pd.DataFrame) -> pd.DataFrame:
    """対象・時期・届き方・分ごとの、断面が発走の何分前の発表だったか（まん中・9割点・買う時刻より 20 分を超えて古いレース）。"""
    joined = table.drop(columns="raw").merge(races[["race_id", "date", "target"]], on="race_id")
    joined["時期"] = pd.cut(pd.to_datetime(joined["date"]), pd.to_datetime([first for first, _, _ in SPANS] + [SPANS[-1][1]]), right=False, labels=[name for _, _, name in SPANS]).astype(str)
    joined["古い"] = joined["minutes_before"] - joined["minutes"] > base.STALE_MINUTES
    groups = pd.concat([joined.assign(target="4対象"), joined]).groupby(["target", "時期", "series", "minutes"])
    out = groups["minutes_before"].agg(レース="size", まん中="median", 九割点=lambda values: values.quantile(0.9))
    return out.assign(古い=groups["古い"].sum()).reset_index()


def main() -> None:
    started = time.perf_counter()
    races = pd.read_parquet(base.DATA / "races.parquet")
    shared, listed = shared_table(), b03_snapshots.plan(races, old_odds.SPEC)
    known = listed["race_id"].isin(set(shared["race_id"]))
    items = list(listed.loc[known, ["race_id", "key", "post"]].itertuples(index=False, name=None))
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = [row for part in pool.map(read, [items[at:at + CHUNK] for at in range(0, len(items), CHUNK)]) for row in part]
    table = pd.DataFrame(rows, columns=["race_id", "series", "minutes", "minutes_before", "raw"])
    old_odds.DATA.mkdir(parents=True, exist_ok=True)
    table.to_parquet(old_odds.SECTIONS, index=False, compression="zstd")
    print(f"{len(items):,} レース・{len(table):,} 断面（{time.perf_counter() - started:.0f} 秒）")
    print(left_out(listed[~known]))
    print("\n".join(compared(table, shared)))
    old = ages(table, races)
    old.to_csv(old_odds.DATA / "断面の古さ.csv", index=False, encoding="utf-8-sig")
    print(old[old["target"] == "4対象"].to_string(index=False))


if __name__ == "__main__":
    main()
