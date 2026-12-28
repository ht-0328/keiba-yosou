"""最初の問い: 前の研究でいちばん良かった形（学びを移した予想 × 勝ったときのオッズの動き・単勝1点）を、線だけ南関東で決め直すと、時刻・購入率・競馬場ごとにどうなるか。

    python e01_first.py          # 出力は south/02-前の研究の形をそのまま.md
予想は同じ作り方で学び直したもの（board.py の全場の共通）、オッズの動きは南関東だけで学んだもの（moves.py）。10・8 分前は参考（発表が手元に届くまでの 4 分を引くと、買う時間が残らない）。
"""

from __future__ import annotations

import sys

import numpy as np
import setup

import bench
import board
import common

OFFSETS = (14, 12, 10, 8)


def main() -> None:
    common.lower_priority()
    rows, venues = [], []
    for offset in OFFSETS:
        table = board.build(offset)
        table["v"] = table["p_close"] * table["win"] * np.exp(table["drift_win"].clip(-1.5, 1.5))
        best = bench.best_of(table, "v")
        for rate in bench.RATES:
            line = bench.line_for(best, rate)
            chosen = best[best["value"] >= line]
            bench.record("移した形をそのまま", f"K{offset} 単勝1点 {rate:.0%}", chosen, f"線 {line:.3f}")
            now, half = bench.spans(chosen, setup.PERIODS), bench.spans(chosen, setup.HALVES)
            rows.append([str(offset), f"{rate:.0%}", f"{line:.2f}", *[f"{common.pct(s['回収率'])}（除5 {common.pct(s['除5'], 0)}・購入率{s['購入率']:.0%}・的中{common.pct(s['的中'], 0)}）" for s in now.values()], " ".join(common.pct(s["回収率"], 0) for s in half.values())])
            if rate in (0.1, 0.2, 0.3):
                cells = [f"{common.pct(s['回収率'], 0)}（{s['点']}点）" for venue in setup.VENUES for s in bench.spans(chosen[chosen["venue"] == venue], setup.PERIODS).values()]
                venues.append([str(offset), f"{rate:.0%}", *cells])
        print(offset, flush=True)
    text = ["# 前の研究の形をそのまま南関東に当てた成績", "", common.table(["分前", "購入率の目安", "線", "作る", "選ぶ", "半年ごと"], rows), "", "## 競馬場ごと", "",
            common.table(["分前", "購入率の目安", *[f"{venue} {name}" for venue in setup.VENUES for name in setup.PERIODS]], venues), ""]
    (setup.OUT / "02-前の研究の形をそのまま.md").write_text("\n".join(text), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    sys.exit(main())
