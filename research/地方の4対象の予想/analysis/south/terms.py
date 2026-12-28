"""買う候補（単勝・枠連・枠単）の、値付けの材料・当たる確率・期待値と答えの表を、自分で学んだ予想（board.py）から作る。

    python terms.py 14 [12 …] [--form all+south]          # 出力は south/data/own[-<形>]-K<分>.parquet
"""

from __future__ import annotations

import sys

import pandas as pd
import setup

import board
import candidates
import common
import pair_table
import pair_value
import pricing


def pairs(horses: pd.DataFrame, offset: int, period: str) -> pd.DataFrame:
    parts = [pair_table.one_race(some, {"qm": "m_prob", "qc": "m_close", "qp": "p_close"}).assign(race_id=race) for race, some in horses.groupby("race_id", sort=False)]
    out = pair_table.with_answers(pd.concat(parts, ignore_index=True), offset, period)
    return pair_value.with_terms(out[out["ticket"].isin(list(pricing.VIEWS))].merge(horses.drop_duplicates("race_id")[["race_id", "race_date", "venue"]], on="race_id"))


def build(horses: pd.DataFrame, offset: int, period: str = "作る＋選ぶ") -> pd.DataFrame:
    single = candidates.single_rows(horses, candidates.bracket_strength(horses, offset, period))
    return pd.concat([single, pairs(horses, offset, period).assign(lw=float("nan"))], ignore_index=True)


def path(offset: int, form: str = "all"):
    return setup.DATA / f"own{'' if form == 'all' else '-' + form}-K{offset}.parquet"


def main() -> None:
    common.lower_priority()
    form = sys.argv[sys.argv.index("--form") + 1] if "--form" in sys.argv else "all"
    for offset in [int(v) for v in sys.argv[1:] if v.isdigit()]:
        table = build(board.build(offset, form=form), offset)
        table = pricing.walk(table[table["ticket"].isin(list(pricing.VIEWS))])
        table.to_parquet(path(offset, form), index=False)
        print(f"K={offset} {form}: {len(table):,} 組・{table['race_id'].nunique():,} レース", flush=True)


if __name__ == "__main__":
    main()
