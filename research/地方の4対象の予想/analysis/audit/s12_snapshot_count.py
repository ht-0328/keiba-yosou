"""南関東の未来の混入: オッズの動きの材料 m_snaps は「そのレースの発表の回数の全部」で、買う時刻より後の発表も数えている。買う時刻までの回数に直して、買い目と回収率がどれだけ変わるか。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/s12_snapshot_count.py" 14 12
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import south_replay as replay  # noqa: E402
import a05_snapshots  # noqa: E402
import common  # noqa: E402
import decks  # noqa: E402
import frame_value  # noqa: E402
import money  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pipeline  # noqa: E402
import s04_break_day as rebuild  # noqa: E402
import setup  # noqa: E402


def seen_counts(offset: int) -> pd.Series:
    """レースの鍵 → 買う時刻までに発表された回数。"""
    table = decks.snapshots(set(decks.south_races(decks.FIRST, replay.base.FINAL_FROM)["key"]))
    table = table[table["kubun"] == "1"].merge(a05_snapshots.post_times(), on="k")
    table = table[table["t"] <= table["post"] - offset]
    return table.groupby(table["k"].astype(str))["t"].nunique()


def rate(bets: pd.DataFrame, book: money.Book) -> str:
    done, out = money.settle(bets, book), []
    for name, (first, end) in setup.PERIODS.items():
        part = done[done["race_id"].str[:8].between(first.replace("-", ""), end.replace("-", ""), inclusive="left")]
        out.append(f"{name} {part['paid'].sum() / part['stake'].sum():.1%}")
    return "・".join([*out, f"合わせて {done['paid'].sum() / done['stake'].sum():.1%}（{(done['stake'] > 0).sum():,} 点・{done['race_id'].nunique():,} レース）"])


def main() -> None:
    common.lower_priority()
    book = money.Book.read()
    for offset in map(int, sys.argv[1:]):
        deck = pd.read_parquet(setup.DATA / f"deck-K{offset}.parquet")
        counts = deck["race_key"].map(seen_counts(offset))
        later = deck["m_snaps"] - counts
        use = deck["race_date"] >= setup.PERIODS["作る"][0]
        print(f"K={offset}: 後の発表まで数えていた馬の行 {(later[use] > 0).mean():.1%}・後の回数 中央 {later[use].median():.0f}・空 {counts[use].isna().sum()}・|オッズの動き| とのつながり {np.corrcoef(later[use & deck['drift'].notna()], deck.loc[use & deck['drift'].notna(), 'drift'].abs())[0, 1]:+.3f}", flush=True)
        horses = rebuild.board_from(offset, deck.assign(m_snaps=counts.astype(deck["m_snaps"].dtype) if counts.notna().all() else counts))
        frames = frame_value.table(horses, offset, "作る＋選ぶ", pipeline.weights(offset, horses))
        made, saved = replay.bets(horses, pipeline.joined(replay.single_priced(horses, offset), frames)), replay.saved(offset)
        print(f"K={offset}: 買い目の変わるレース {len(replay.differ(made, saved)):,}\n  保存分 {rate(saved, book)}\n  直した分 {rate(made, book)}", flush=True)


if __name__ == "__main__":
    main()
