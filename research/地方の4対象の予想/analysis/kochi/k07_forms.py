"""3連単と、ほかの券種の「形」を総当たりで比べる（1点 100 円）。形ごとの良し悪しは偶然が大きいので、近い形の平均で見る。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/kochi/k07_forms.py" <何分前> <何分前> <予想の名前> [<予想の名前> …]

出力は data/forms-<予想>-K<K>.csv（形・予想・期間ごとの点数・的中・回収率・上位5件を除いた回収率・幅）。
"""

from __future__ import annotations

import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import here  # noqa: E402
import common  # noqa: E402
import forms as f  # noqa: E402
import pandas as pd  # noqa: E402
import quick  # noqa: E402
import setup_race  # noqa: E402

MULTIPLE = {"near": ((1, 3), (2, 3), (2, 5), (3, 5), (3, 7), (4, 8), (5, 7)), "points": (1, 3, 5, 10, 15, 20, 30)}


def trifecta_forms() -> dict[str, object]:
    out = {}
    for name, head in f.HEADS.items():
        for near, wide in MULTIPLE["near"]:
            out[f"1着固定|{name}|{near}-{wide}"] = lambda v, h=head, a=near, b=wide: f.fixed(v, h(v), 1, a, b)
        for place in (2, 3):
            for near, wide in ((3, 5), (4, 7)):
                out[f"{place}着固定|{name}|{near}-{wide}"] = lambda v, h=head, p=place, a=near, b=wide: f.fixed(v, h(v), p, a, b)
        for count in (3, 4, 5):
            out[f"軸1頭マルチ|{name}|{count}"] = lambda v, h=head, n=count: f.multi_one(v, h(v), n)
        for count in (3, 5, 8):
            out[f"頭+1番人気2・3着|{name}|{count}"] = lambda v, h=head, n=count: f.two_axis(v, h(v), v.favorite, n) if h(v) != v.favorite else f.fixed(v, h(v), 1, 2, n)
    for name, other in (("予想1位", f.strongest_not_favorite), ("割安", f.cheapest)):
        for count in (3, 5, 8):
            out[f"軸2頭|1番人気→{name}|{count}"] = lambda v, o=other, n=count: f.two_axis(v, v.favorite, o(v), n)
            out[f"軸2頭マルチ|1番人気・{name}|{count}"] = lambda v, o=other, n=count: f.multi_two(v, v.favorite, o(v), n)
    for one, two, three in ((3, 3, 3), (4, 4, 4), (2, 3, 5), (2, 4, 6), (3, 4, 6), (1, 4, 6)):
        out[f"フォーメーション|全馬|{one}-{two}-{three}"] = partial(f.formation, one=one, two=two, three=three)
        out[f"フォーメーション|1番人気を外す|{one}-{two}-{three}"] = lambda v, a=one, b=two, c=three: f.formation(v, a, b, c, (v.favorite,))
    for count in MULTIPLE["points"]:
        for by in ("確率", "期待値"):
            out[f"上位|{by}|{count}"] = lambda v, n=count, b=by: f.best(v, "3連単", n, b, floor=0.0005)
            out[f"上位・1番人気1着|{by}|{count}"] = lambda v, n=count, b=by: f.best(v, "3連単", n, b, f.firsts_mask(v, (v.favorite,)), 0.0005)
            out[f"上位・1番人気は1着にしない|{by}|{count}"] = lambda v, n=count, b=by: f.best(v, "3連単", n, b, ~f.firsts_mask(v, (v.favorite,)), 0.0005)
    return out


def other_forms() -> dict[tuple[str, str], object]:
    out = {}
    for name, head in f.HEADS.items():
        for ticket in ("単勝", "複勝"):
            out[(ticket, f"軸|{name}|1")] = lambda v, h=head: [(h(v),)]
        for ticket in ("馬連", "馬単", "ワイド"):
            for count in (1, 2, 3, 5):
                out[(ticket, f"軸流し|{name}|{count}")] = lambda v, h=head, n=count: [(h(v), other) for other in f.partners(v, (h(v),))[:n]]
        for near, wide in ((1, 4), (2, 5), (3, 6)):
            out[("3連複", f"軸流し|{name}|{near}-{wide}")] = lambda v, h=head, a=near, b=wide: list(dict.fromkeys(tuple(sorted(combo)) for combo in f.fixed(v, h(v), 1, a, b)))
    for ticket in ("馬連", "馬単", "ワイド", "3連複"):
        for count in (1, 3, 5, 10):
            for by in ("確率", "期待値"):
                out[(ticket, f"上位|{by}|{count}")] = lambda v, t=ticket, n=count, b=by: f.best(v, t, n, b, floor=0.003)
    return out


def main() -> None:
    common.lower_priority()
    lab = setup_race.Lab(int(sys.argv[1]))
    plans = [("3連単", name, form) for name, form in trifecta_forms().items()] + [(ticket, name, form) for (ticket, name), form in other_forms().items()]
    for model in sys.argv[2:]:
        views, rows = lab.views(model), []
        for ticket, name, form in plans:
            table = lab.run(views, lambda v, t=ticket, g=form: f.bets(v, t, g(v)))
            for period, part in table.groupby("part"):
                rows.append({"予想": model, "券種": ticket, "形": name, "期間": period, **quick.score(part)})
        pd.DataFrame(rows).to_csv(here.DATA / f"forms-{model}-K{lab.minutes}.csv", index=False, encoding="utf-8")
        print(f"{model}: {len(plans)} 形", flush=True)


if __name__ == "__main__":
    main()
