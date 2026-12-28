"""こわす試験1: ある年以後の着順と確定オッズを全部でたらめにしても、その年の買い目が変わらないか（学習の締め日と、当てる側への漏れを見る）。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/k01_break_year.py" 2020 2022 2024 2025
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import kochi_replay as replay  # noqa: E402
import pandas as pd  # noqa: E402

RESULTS = ["finish", "win", "top3", "win_odds", "lm", "pop_now", "lm_gap", "pop_gap"]
FOLDER = replay.base.REPORTS / "audit" / "こわした表"


def main() -> None:
    FOLDER.mkdir(exist_ok=True)
    table, kept = pd.read_parquet(replay.here.table_file()), replay.saved()
    for year in sys.argv[1:]:
        path = FOLDER / f"table-{year}.parquet"
        replay.shuffled(table, RESULTS, (table["race_date"] >= f"{year}-01-01").to_numpy()).to_parquet(path, index=False)
        made = replay.bets_of(path, year, f"{year}0101")
        path.unlink()
        mine = kept[kept["race_id"].str[:4] == year]
        wrong = replay.different(made, mine)
        print(f"{year}: 作り直した {made['race_id'].nunique()} レース・保存 {mine['race_id'].nunique()} レース・買い目の違うレース {len(wrong)} {wrong[:5]}", flush=True)


if __name__ == "__main__":
    main()
