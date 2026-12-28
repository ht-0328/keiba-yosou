"""期待値の高い組を買う形（portfolio.py）を、点数・確率の下限・1番人気の扱い・金額の配り方・予算で比べる。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/kochi/k10_portfolio.py" <何分前> <予想> [<予想> …]

出力は data/portfolio-<予想>-K<K>.csv。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import here  # noqa: E402
import common  # noqa: E402
import pandas as pd  # noqa: E402
import portfolio  # noqa: E402
import quick  # noqa: E402
import setup_race  # noqa: E402
from forms import firsts_mask  # noqa: E402

MASKS = {"1着は自由": lambda v: None, "1番人気が1着": lambda v: firsts_mask(v, (v.favorite,)), "1番人気は1着にしない": lambda v: ~firsts_mask(v, (v.favorite,))}


def plans() -> dict[tuple[str, str], object]:
    out = {}
    for name, mask in MASKS.items():
        for count in (5, 10, 20, 30, 60):
            for floor in (0.0005, 0.001, 0.002, 0.004):
                for how in ("平ら", "確率"):
                    budget = max(1000, count * 100) if how == "平ら" else 3000
                    out[("3連単", f"{name}|{count}点|下限{floor:g}|{how}")] = lambda v, m=mask, n=count, f=floor, h=how, b=budget: portfolio.stake(v, portfolio.candidates(v, "3連単", n, f, m(v)), b, h)
    for ticket, counts, floors in (("馬単", (3, 6, 10), (0.005, 0.01, 0.02)), ("馬連", (3, 6), (0.01, 0.02, 0.03)), ("ワイド", (2, 4), (0.05, 0.08)), ("3連複", (3, 6, 10), (0.004, 0.008, 0.012)), ("単勝", (1, 2), (0.05, 0.1)), ("複勝", (1, 2), (0.2, 0.3))):
        for count in counts:
            for floor in floors:
                for how in ("平ら", "確率"):
                    out[(ticket, f"全部|{count}点|下限{floor:g}|{how}")] = lambda v, t=ticket, n=count, f=floor, h=how: portfolio.stake(v, portfolio.candidates(v, t, n, f), 3000, h)
    return out


def main() -> None:
    common.lower_priority()
    lab, chosen = setup_race.Lab(int(sys.argv[1])), plans()
    for model in sys.argv[2:]:
        views, rows = lab.views(model), []
        for (ticket, name), form in chosen.items():
            table = lab.run(views, form)
            rows += [{"予想": model, "券種": ticket, "形": name, "期間": period, **quick.score(part)} for period, part in table.groupby("part")]
        pd.DataFrame(rows).to_csv(here.DATA / f"portfolio-{model}-K{lab.minutes}.csv", index=False, encoding="utf-8")
        print(f"{model}: {len(chosen)} 形", flush=True)


if __name__ == "__main__":
    main()
