"""南関東の部品が読む「オッズの断片」（前の研究の a05_snapshots.NAMES の列）を、手元の元ファイル（.rtd）から作る。

南関東の材料には、買う時刻より前のオッズの動きも要るので、そのレースの全部の断面を、届いた順に1頭1行で書く。
出力は 作業/前の研究/data/chunks-late/snaps-並行.parquet（毎回、記録の初日から作り直す）。
"""

from __future__ import annotations

from pathlib import Path

import places
import a05_snapshots
import base
import common
import numpy as np
import pandas as pd
import raw_odds

NAME = "snaps-並行.parquet"


def rows_of(key: str, records: list[bytes]) -> pd.DataFrame:
    """1レースの断面の行（key・kubun・announced・win_total・horse_no・win・plo・phi）。"""
    if not records:
        return pd.DataFrame(columns=a05_snapshots.NAMES)
    raws = pd.Series(records)
    found = raw_odds.parse_o1(raws)
    at, horse = np.nonzero(np.isfinite(found["win"]))
    kinds, times = np.array([chr(record[2]) for record in records]), np.array([record[27:35].decode("ascii", "replace") for record in records])
    return pd.DataFrame({"key": key, "kubun": kinds[at], "announced": times[at], "win_total": found["totals"][at, 0], "horse_no": horse + 1, "win": found["win"][at, horse],
                         "plo": found["place_low"][at, horse], "phi": found["place_high"][at, horse]})[a05_snapshots.NAMES]


def readable(records: list[bytes]) -> list[bytes]:
    """発表の時刻が読める断面だけ。"""
    return [record for record in records if raw_odds.minute(record) is not None]


def main() -> None:
    end = places.must_be_parallel()
    common.lower_priority()
    races = pd.read_parquet(base.DATA / "races.parquet")
    races = races[(races["target"] == base.SOUTH) & (races["date"] >= places.START) & (races["date"] < end)]
    parts = []
    for key in races["race_id"].str[:10] + races["race_id"].str[14:16]:
        path: Path = raw_odds.CACHE / key[:4] / f"0B41{key}.rtd"
        if path.exists():
            parts.append(rows_of(key, readable(raw_odds.records(path))))
    table = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=a05_snapshots.NAMES)
    if len(table):
        table.to_parquet(common.DATA / "chunks-late" / NAME, index=False, compression="zstd")
    print(f"南関東の断片: {len(parts)} / {len(races)} レース・{len(table):,} 行")


if __name__ == "__main__":
    main()
