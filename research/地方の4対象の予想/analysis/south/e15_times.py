"""買う時刻の比べ: 発走 30〜1 分前に発表されたオッズで、同じ予想・同じ形を数える（学び方も線も変えない）。

    python e15_times.py          # 出力は south/14-時刻の比べ.md
- 単勝は選んだ形と同じ（期待値 1.10 以上の1頭）。
- 枠連は、券種の担当の払戻の見込みが 14・12・10 分前にしか無いので、全部の時刻では自分の値付け（pricing.py）の「期待値 1.10 以上を全部」で並べる。
- 10 分前より後ろに発表された分は、手元に届く時刻に人が買う時間が残らない（参考）。
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import setup

import bench
import board
import chosen
import common
import forecast
import plans
import pricing
import terms

OFFSETS = (30, 20, 18, 15, 14, 12, 10, 8, 5, 3, 2, 1)
FORMS = (plans.Form("単勝", ("単勝",), ev=1.10, points=1, even=True), plans.Form("枠連", ("枠連",), ev=1.10, even=True), plans.Form("両方", ("単勝", "枠連"), ev=1.10, even=True))


def table_for(offset: int) -> pd.DataFrame:
    raw, path = setup.DATA / f"raw-K{offset}.parquet", terms.path(offset, chosen.FORM)
    if not raw.exists():
        forecast.predict(offset).to_parquet(raw, index=False)
    if not path.exists():
        pricing.walk(terms.build(board.build(offset, form=chosen.FORM), offset)).to_parquet(path, index=False)
    return pd.read_parquet(path)


def main() -> None:
    common.lower_priority()
    rows = []
    for offset in OFFSETS:
        table = table_for(offset)
        single = table[(table["ticket"] == "単勝") & (table["paid"] > 0)]
        fit = [f"{np.log(single.loc[(single['race_date'] >= first) & (single['race_date'] < end), 'p']).mean():.4f}" for first, end in setup.PERIODS.values()]
        cells = []
        for form in FORMS:
            races = plans.by_race(plans.chosen(table, form))
            bench.record("時刻の比べ", f"K{offset} {form.name} 期待値1.10以上", races.rename(columns={"ret": "paid"}), "学び方と線は同じ")
            found = plans.stats(races)
            cells += [f"{found[name]['回収率'] * 100:.0f}（{found[name]['除5'] * 100:.0f}・{found[name]['購入率']:.0%}）" for name in setup.PERIODS]
        rows.append([str(offset), *fit, *cells])
        print(rows[-1], flush=True)
    text = common.table(["分前", "単勝の対数尤度（作る）", "（選ぶ）", *[f"{form.name} {name}" for form in FORMS for name in setup.PERIODS]], rows)
    (setup.OUT / "14-時刻の比べ.md").write_text("# 買う時刻の比べ\n\n欄は「回収率（上位5件を除いた回収率・購入率）」。どの時刻も学び方と線は同じ。\n\n" + text + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    sys.exit(main())
