"""入口⑥: 券種ごとに、オッズの帯ごとの市場の回収率（全部の組を 100円ずつ買ったとき）を数える。元DB は読まない。

    uv run python research/帯狙いの検証2027/ticket_types.py

1レース 1万円で帯に届くのは 100倍以上の組なので、100倍以上の帯で、どの券種の控除が小さいかを見る。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/券種ごとの市場の回収率.md``。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from 帯狙いの検証2027.analysis.calibration_cells import ODDS_EDGES  # noqa: E402
from 帯狙いの検証2027.analysis.obi_rules import CHECK_YEARS, DESIGN_YEARS  # noqa: E402
from 帯狙いの検証2027.analysis.paths import COMBOS, OUT  # noqa: E402

#: 券種の名前と、組の表のファイル名の頭。ワイドのオッズは最低オッズ。
_TYPES = {"馬連": "quinella", "ワイド": "wide", "馬単": "exacta", "3連複": "trio", "3連単": "trifecta"}


def main() -> None:
    rows = []
    for name, stem in _TYPES.items():
        for title, years in (("線を決める期間", DESIGN_YEARS), ("固定して評価する期間", CHECK_YEARS)):
            counts = np.zeros(len(ODDS_EDGES) - 1)
            hits, back = counts.copy(), counts.copy()
            for year in years:
                frame = pq.read_table(COMBOS / f"{stem}_{year}.parquet", columns=["odds", "payout"]).to_pandas()
                band = np.searchsorted(ODDS_EDGES, frame["odds"].to_numpy(), side="right") - 1
                counts += np.bincount(band, minlength=len(counts))
                hits += np.bincount(band, weights=(frame["payout"] > 0).to_numpy(dtype=float), minlength=len(counts))
                back += np.bincount(band, weights=frame["payout"].to_numpy(dtype=float) / 100.0, minlength=len(counts))
            for at in range(len(counts)):
                high = "" if np.isinf(ODDS_EDGES[at + 1]) else f"{ODDS_EDGES[at + 1]:g}倍"
                rows.append({"券種": name, "期間": title, "オッズの帯": f"{ODDS_EDGES[at]:g}倍〜{high}", "組の数": int(counts[at]), "当たり": int(hits[at]),
                             "100円ずつの回収率": round(back[at] / counts[at], 3) if counts[at] else float("nan")})
        print(name, flush=True)
    table = pd.DataFrame(rows)
    text = ["# 券種ごとの市場の回収率（確定オッズ。全部の組を 100円ずつ）", "", "JV-Data 由来の値を含むため Git の対象外。ワイドは最低オッズの帯。", "",
            table.to_markdown(index=False), ""]
    (OUT / "券種ごとの市場の回収率.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    pivot = table.pivot_table(index=["期間", "オッズの帯"], columns="券種", values="100円ずつの回収率", sort=False)
    print(pivot.to_string())
    print(table.pivot_table(index=["期間", "オッズの帯"], columns="券種", values="当たり", sort=False).to_string())


if __name__ == "__main__":
    main()
