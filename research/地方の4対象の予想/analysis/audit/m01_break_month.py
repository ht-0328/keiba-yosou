"""ばんえいのこわす試験1: ある月以後の着順と確定オッズを全部でたらめにしても、その月の買い目が変わらないか（2段目の締め日と、当てる側への漏れ）。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/m01_break_month.py" [2024-01 …]    （省くと 2024-01〜2026-03 の全部）

1段目の点数は保存されたものを使う（1段目の締め日は m03、材料は m02 で見る）。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import banei_replay as replay  # noqa: E402
import broken  # noqa: E402
import pandas as pd  # noqa: E402

RESULTS = ["place", "won", "log_share", "final_share"]


def main() -> None:
    table, kept, book = replay.n06_stage2.deck(replay.MINUTES, replay.SEEDS), replay.saved(), replay.money.Book.read()
    months = table["date"].dt.strftime("%Y-%m")
    total, bad = 0, []
    for month in sys.argv[1:] or sorted(months.unique()):
        spoiled = broken.shuffled(table, RESULTS, (months >= month).to_numpy() & (table["abnormal"] == 0).to_numpy())
        made = replay.bets_of(*replay.month_tables(spoiled, month, replay.MINUTES), book)
        mine = kept[kept["race_id"].str[:6] == month.replace("-", "")]
        wrong = broken.different(made, mine)
        total, bad = total + mine["race_id"].nunique(), bad + wrong
        print(f"{month}: 保存 {mine['race_id'].nunique()} レース・作り直し {made['race_id'].nunique()} レース・買い目の違うレース {len(wrong)} {wrong[:3]}", flush=True)
    print(f"合わせて {total} レース・違うレース {len(bad)}")


if __name__ == "__main__":
    main()
