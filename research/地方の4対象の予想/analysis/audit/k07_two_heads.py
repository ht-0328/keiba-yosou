"""◎（割安な馬）と ○（1番人気）の、1頭ずつの当たり方と、2頭がそろう当たり方を、予想の見込みと比べる（当たりが見込みより多いのは、馬の選び方か、そろい方か）。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/k07_two_heads.py"
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import kochi_replay as replay  # noqa: E402
import market  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import setup_race  # noqa: E402
import strategy  # noqa: E402


def rows() -> pd.DataFrame:
    lab, out = setup_race.Lab(14), []
    top = lab.book.payouts[(lab.book.payouts["ticket"] == "3連単") & (lab.book.payouts["a"] > 0)].drop_duplicates("race_id").set_index("race_id")
    for view in lab.views("本命"):
        if view.race_id not in top.index or lab.races.at[view.race_id, "source"] != market.LIVE:
            continue
        cheap, favorite = strategy.cheap_horse(view, 2, 9), view.favorite
        real = [int(top.at[view.race_id, name]) for name in "abc"]
        c, f = int(view.numbers[cheap]), int(view.numbers[favorite])
        order = view.order
        both = order[cheap, favorite].sum() + order[favorite, cheap].sum() + order[cheap, :, favorite].sum() + order[favorite, :, cheap].sum()
        third = order[:, cheap, favorite].sum() + order[:, favorite, cheap].sum()
        others = strategy.forms.partners(view, (cheap, favorite))[:6]
        near = strategy.hit_chance(view, cheap, favorite, others)
        joint = c in real and f in real
        out.append({"race_id": view.race_id, "◎1着": (c == real[0], view.p1[cheap]), "◎3着内": (c in real, view.top3[cheap]), "○1着": (f == real[0], view.p1[favorite]), "○3着内": (f in real, view.top3[favorite]),
                    "2頭とも3着内": (joint, both + third), "2頭とも3着内で、どちらかが1着": (joint and real[0] in (c, f), both), "2頭とも3着内で、どちらも1着でない": (joint and real[0] not in (c, f), third),
                    "24点の3連単": (joint and real[0] in (c, f) and any(int(view.numbers[x]) in real for x in others), near)})
    return pd.DataFrame(out)


def main() -> None:
    table = rows()
    period = np.where(table["race_id"].str[:8] < "20240701", "作る", "選ぶ")
    for name in table.columns[1:]:
        cells = []
        for title, mask in {"作る": period == "作る", "選ぶ": period == "選ぶ"}.items():
            real, wanted = [np.array([value[at] for value in table.loc[mask, name]], dtype=float) for at in (0, 1)]
            cells.append(f"{title} 実際 {real.sum():.0f}・見込み {wanted.sum():.1f}（{(real.sum() - wanted.sum()) / np.sqrt((wanted * (1 - wanted)).sum()):+.1f}σ）")
        print(f"{name}: {' / '.join(cells)}", flush=True)


if __name__ == "__main__":
    main()
