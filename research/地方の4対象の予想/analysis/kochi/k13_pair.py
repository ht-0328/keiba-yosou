"""「1番人気」と「割安な馬」の2頭を軸にする形を、割安な馬の決め方・相手の頭数・券種・予算の配り方で比べる。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/kochi/k13_pair.py" <何分前> <予想> [<予想> …]

理由: 3連単の売れ方は1番人気の1着がわずかに売れ残り、予想には割安な馬を見つける力がある。両方を同じ組に入れる。
比べる相手として、割安な馬の代わりに予想2番手（1番人気を除く）を置いた形と、どちらか1頭だけを軸にした形も数える。
出力は data/pair-<予想>-K<K>.csv。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import here  # noqa: E402
import common  # noqa: E402
import forms  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import quick  # noqa: E402
import setup_race  # noqa: E402


def cheap(view, low: int, high: int, by: str) -> int:
    """人気の帯の中の割安な馬。``by``: 勝つ=勝つ確率÷単勝の売れ方、3着内=3着以内の確率÷売れ方から見た3着以内、勝つ確率=割安さを見ない。"""
    band = (view.rank >= low) & (view.rank <= high)
    if by == "勝つ":
        score = view.p1 / view.share
    elif by == "勝つ確率":
        score = view.p1
    else:
        plain = forms.pool_price_top3(view)
        score = view.top3 / plain
    return int(np.argmax(np.where(band, score, -1.0)))


MATES = {f"{low}〜{high}番人気の{by}": (low, high, by) for low, high in ((2, 9), (2, 6), (3, 8), (4, 8), (4, 10)) for by in ("勝つ", "3着内")}
MATES["予想2番手"] = (2, 18, "勝つ確率")


def shapes(view, a: int, b: int, count: int) -> dict[tuple[str, str], list]:
    """a=1番人気、b=割安な馬。券種・形ごとの組。"""
    others = forms.partners(view, (a, b))[:count]
    out = {
        ("3連単", "人気→割安→相手・人気→相手→割安"): [c for x in others for c in ((a, b, x), (a, x, b))],
        ("3連単", "割安→人気→相手・割安→相手→人気"): [c for x in others for c in ((b, a, x), (b, x, a))],
        ("3連単", "2頭のどちらかが1着"): [c for x in others for c in ((a, b, x), (a, x, b), (b, a, x), (b, x, a))],
        ("3連単", "2頭が1・2着"): [c for x in others for c in ((a, b, x), (b, a, x))],
        ("3連単", "2頭の全部の並び"): [c for x in others for c in ((a, b, x), (a, x, b), (b, a, x), (b, x, a), (x, a, b), (x, b, a))],
        ("3連複", "2頭軸"): [(a, b, x) for x in others],
    }
    if count == 5:
        out |= {("馬連", "2頭"): [(a, b)], ("ワイド", "2頭"): [(a, b)], ("馬単", "人気→割安"): [(a, b)], ("馬単", "割安→人気"): [(b, a)], ("馬単", "両方"): [(a, b), (b, a)],
                ("単勝", "割安"): [(b,)], ("複勝", "割安"): [(b,)], ("単勝", "2頭"): [(a,), (b,)]}
    return out


def main() -> None:
    common.lower_priority()
    lab = setup_race.Lab(int(sys.argv[1]))
    for model in sys.argv[2:]:
        views, rows = lab.views(model), []
        for mate, (low, high, by) in MATES.items():
            for count in (3, 5, 7, 12):
                made = {view.race_id: shapes(view, view.favorite, cheap(view, low, high, by), count) for view in views}
                for key in next(iter(made.values())):
                    table = lab.run(views, lambda v: forms.bets(v, key[0], made[v.race_id][key]))
                    rows += [{"予想": model, "券種": key[0], "形": f"{key[1]}|{mate}|相手{count}", "期間": part, **quick.score(found)} for part, found in table.groupby("part")]
        pd.DataFrame(rows).to_csv(here.DATA / f"pair-{model}-K{lab.minutes}.csv", index=False, encoding="utf-8")
        print(f"{model}: {len(rows) // 3} 形", flush=True)


if __name__ == "__main__":
    main()
