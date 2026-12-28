"""買い方の形の比べ（単勝・枠連・枠単の組み合わせ、期待値の線、点数、賭け金の割り方、購入率）。

    python e08_plans.py 14 own
線（期待値・購入率）は「作る」で決めて「選ぶ」にそのまま当てる。試した形は全部 試した方式.csv に残す。
"""

from __future__ import annotations

import sys

import pandas as pd
import setup

import bench
import common
import plans
from plans import Form

FORMS = [
    Form("単勝", ("単勝",)), Form("単勝1点", ("単勝",), points=1), Form("枠連", ("枠連",)), Form("枠単", ("枠単",)), Form("枠連＋枠単", ("枠連", "枠単")), Form("単勝＋枠連", ("単勝", "枠連")),
    Form("単勝＋枠連＋枠単", ("単勝", "枠連", "枠単")), Form("枠連（枠の無いレースは単勝）", ("枠連",), single_when_no_frame=True),
    Form("枠連＋枠単（枠の無いレースは単勝）", ("枠連", "枠単"), single_when_no_frame=True),
]


TAG = "cands"          # 候補の表の名前（cands = 前の研究の予想、own = 自分で学んだ予想）


def record(offset: int, title: str, races: pd.DataFrame, note: str) -> None:
    bench.record("買い方の形", f"{TAG} K{offset} {title}", races.rename(columns={"ret": "paid"}), note)


def main() -> None:
    common.lower_priority()
    global TAG
    offset, TAG = int(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "cands"
    table = pd.read_parquet(setup.DATA / f"{TAG}-K{offset}.parquet")
    for form in FORMS:
        for even in (False, True):
            for ev in (1.0, 1.05, 1.1):
                some = Form(form.name, form.kinds, ev=ev, points=form.points, even=even, single_when_no_frame=form.single_when_no_frame)
                races = plans.by_race(plans.chosen(table, some))
                title = f"{form.name} 期待値{ev:.2f}以上 {'均等' if even else '払戻均等'}"
                print(f"{title}: {plans.line(plans.stats(races))}", flush=True)
                record(offset, title, races, "線を超えた候補を全部")
    for form in (FORMS[0], FORMS[2], FORMS[4], FORMS[6], FORMS[8]):
        races = plans.by_race(plans.chosen(table, form))
        print(f"\n== 購入率ごと: {form.name}（期待値 1.0 以上・払戻均等）")
        for rate in bench.RATES:
            at = plans.limit(races, rate)
            bought = races[races["score"] >= at]
            print(f"{rate:4.0%} {plans.line(plans.stats(bought))}", flush=True)
            record(offset, f"{form.name} 期待値1.00以上 払戻均等 購入率{rate:.0%}", bought, f"レースの点 {at:.3f} 以上")


if __name__ == "__main__":
    sys.exit(main())
