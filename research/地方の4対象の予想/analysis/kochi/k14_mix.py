"""2頭軸の形の、券種の混ぜ方・点数・予算・相手の頭数・人気の帯を比べる（strategy.py の Plan を動かす）。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/kochi/k14_mix.py" <予想> <何分前> [<何分前> …]

出力は data/mix-<予想>-K<K>.csv。
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import here  # noqa: E402
import pandas as pd  # noqa: E402
import quick  # noqa: E402
import setup_race  # noqa: E402
import strategy  # noqa: E402
from strategy import Plan  # noqa: E402


def plans() -> dict[str, Plan]:
    """予算の近い形を、混ぜ方だけ変えて並べる。"""
    out = {}
    for partners, pick in itertools.product((4, 5, 6, 7, 8), ("期待値", "確率")):
        for budget, points in ((500, (3, 5)), (1000, (4, 6, 8, 10)), (2000, (8, 12, 16, 20)), (3000, (12, 18, 24, 28))):
            for count in points:
                if count > partners * 4:
                    continue
                rest = budget - count * 100
                for name, split in {"3連単だけ": {}, "ワイド": {"wide": rest}, "馬連": {"quinella": rest}, "ワイドと馬連": {"wide": rest // 200 * 100, "quinella": rest - rest // 200 * 100}, "3連複": {"trio": rest // partners // 100 * 100}}.items():
                    if (not split) != (rest == 0) or (split and not all(split.values())):
                        continue
                    out[f"{budget}円|相手{partners}|3連単{count}点({pick})|{name}"] = Plan(partners=partners, trifecta=count, pick=pick, **split)
    return out


def main() -> None:
    model = sys.argv[1]
    for minutes in map(int, sys.argv[2:]):
        lab = setup_race.Lab(minutes)
        views, rows = lab.views(model), []
        for name, plan in plans().items():
            table = lab.run(views, lambda v: strategy.bets_of(v, plan)[0])
            rows += [{"予想": model, "券種": "混ぜる", "形": name, "期間": part, **quick.score(found)} for part, found in table.groupby("part")]
        pd.DataFrame(rows).to_csv(here.DATA / f"mix-{model}-K{minutes}.csv", index=False, encoding="utf-8")
        print(f"K{minutes}: {len(rows) // 3} 形", flush=True)


if __name__ == "__main__":
    main()
