"""候補の表どうしを、同じ買い方のそろいで手短に比べる。 n13_compact.py <名前> … （1行 = 1つの買い方。作る／選ぶ の 購入率・的中率・回収率・上位5件を除いた回収率）"""

from __future__ import annotations

import sys

import pandas as pd

import runs
import common
import trial
from n11_portfolio import FLOOR, best_kind, picked

KINDS = {"ワイド": {"ワイド": 3}, "馬連": {"馬連": 3}, "馬単": {"馬単": 4}, "3連複": {"3連複": 5}, "3連単": {"3連単": 8}, "選 ワイド・3連複": {"ワイド": 3, "3連複": 5}, "選 馬連・3連複": {"馬連": 3, "3連複": 5},
         "選 馬連・ワイド・3連複": {"馬連": 3, "ワイド": 3, "3連複": 5}, "7券種": {"単勝": 1, "枠連": 1, "馬連": 2, "馬単": 2, "ワイド": 2, "3連複": 3, "3連単": 5}}


def main() -> None:
    common.lower_priority()
    for line in (1.15, 1.3, 1.45):
        for label, kinds in KINDS.items():
            cells = []
            for name in sys.argv[1:]:
                table = pd.read_parquet(runs.DATA / f"cand-{name}.parquet", filters=[("ev", ">=", line)])
                plan = {ticket: (FLOOR[ticket], line, most) for ticket, most in kinds.items()}
                rows = trial.record(f"{name} {label} 期待値{line}以上", best_kind(table, plan) if label.startswith("選") else picked(table, plan), show=False)
                cells.append(name + " " + " / ".join(f"{r['購入率'] * 100:.0f}% 的{r.get('的中率', 0) * 100:.0f} 回{r.get('回収率', 0) * 100:.0f}({r.get('上位5件を除く', 0) * 100:.0f})" for r in rows))
            print(f"{line} {label}: " + " ｜ ".join(cells), flush=True)


if __name__ == "__main__":
    main()
