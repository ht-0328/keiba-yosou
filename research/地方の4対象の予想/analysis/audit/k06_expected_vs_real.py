"""選んだ買い方の、予想が見込む当たりと払戻と、実際の当たりと払戻を並べる（「作る」の高さが、当たりの数から来るのか、払戻の大きさから来るのか）。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/k06_expected_vs_real.py"
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import kochi_replay as replay  # noqa: E402
import market  # noqa: E402
import money  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import setup_race  # noqa: E402
import strategy  # noqa: E402


def races() -> pd.DataFrame:
    lab, kept = setup_race.Lab(14), replay.saved()
    done = money.settle(kept, lab.book)
    rows = []
    trifecta = done[done["ticket"] == "3連単"].groupby("race_id").agg(hit=("paid", lambda s: (s > 0).any()), paid=("paid", "sum"), stake=("stake", "sum"))
    whole = done.groupby("race_id").agg(all_paid=("paid", "sum"), all_stake=("stake", "sum"))
    final = pd.read_parquet(replay.base.DATA / "final-3連単.parquet", filters=[("race_id", "in", list(kept["race_id"].unique()))])
    price = final.set_index(["race_id", "a", "b", "c"])["odds"].to_dict()
    bets = {race: part[["a", "b", "c", "stake"]].to_numpy() for race, part in kept[kept["ticket"] == "3連単"].groupby("race_id")}
    for view in lab.views("本命"):
        if view.race_id not in bets or lab.races.at[view.race_id, "source"] != market.LIVE:
            continue
        at = {int(number): index for index, number in enumerate(view.numbers)}
        chance, sold = view.chance("3連単"), view.price("3連単")
        spots = [(tuple(at[int(n)] for n in (a, b, c)), price.get((view.race_id, a, b, c), 0.0), yen) for a, b, c, yen in bets[view.race_id]]
        rows.append({"race_id": view.race_id, "見込みの当たり": sum(chance[s] for s, _, _ in spots), "市場の当たり": sum(0.77 / p for _, p, _ in spots if p > 0), "見込みの払戻": sum(chance[s] * p * y for s, p, y in spots), "見積もりの払戻": sum(chance[s] * sold[s] * y for s, _, y in spots),
                     "市場どおりの払戻": sum(0.77 * y for _, p, y in spots if p > 0)})
    out = pd.DataFrame(rows).set_index("race_id").join(trifecta).join(whole)
    return out.assign(period=np.where(out.index.str[:8] < "20240701", "作る", "選ぶ"), year=out.index.str[:4])


def main() -> None:
    table = races()
    for by in ("period", "year"):
        for name, part in table.groupby(by):
            stake, hits, wanted = part["stake"].sum(), part["hit"].sum(), part["見込みの当たり"].sum()
            spread = np.sqrt((part["見込みの当たり"] * (1 - part["見込みの当たり"])).sum())
            print(f"{name}: {len(part)} レース・3連単の当たり {hits} 件（予想の見込み {wanted:.1f} 件・差 {(hits - wanted) / spread:+.1f}σ・市場の見込み {part['市場の当たり'].sum():.1f} 件）・当たり1件の払戻 {part['paid'].sum() / max(hits, 1):,.0f} 円（見込み {part['見込みの払戻'].sum() / wanted:,.0f} 円）・3連単の回収率 実際 {part['paid'].sum() / stake:.1%}・予想と確定オッズでの見込み {part['見込みの払戻'].sum() / stake:.1%}・見積もりのオッズでの見込み {part['見積もりの払戻'].sum() / stake:.1%}", flush=True)
    for grade_edge in ((0, .045), (.045, .07), (.07, 1)):
        part = table[(table["見込みの当たり"] >= grade_edge[0]) & (table["見込みの当たり"] < grade_edge[1])]
        print(grade_edge, len(part), "当たり", part["hit"].sum(), f"見込み {part['見込みの当たり'].sum():.1f}")


if __name__ == "__main__":
    main()
