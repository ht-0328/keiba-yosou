"""枠連の見積もりの直しの効き: 直す前と後で、見込みが実際に合うか・買う組がどれだけ変わるか・成績がどう変わるかを、3期間で比べる。

    python e22_frame_fix.py            # 出力は south/data/seen/fix-bands.csv・fix-forms.csv・fix-overlap.csv

- 直しの係数は、その日を含まない側だけで決める（frame_fix.py）。
- 直した期待値の線は 1.00・1.05・1.10・1.15・1.20 を全部並べる。主に見るのは、単勝の線と同じ 1.10。
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import setup  # noqa: F401  置き場の準備（共通部品を読み込めるようにする）

import common
import forms
import frame_fix
import outcomes
import rates
import seen

BANDS = [0.0, 0.8, 1.0, 1.2, 1.5, 2.0, 99.0]
NAMES = ["0.8 未満", "0.8〜1.0", "1.0〜1.2", "1.2〜1.5", "1.5〜2.0", "2.0 以上"]
LINES = (1.00, 1.05, 1.10, 1.15, 1.20)
WAYS = {"直す前": None, "払戻だけ直す": False, "払戻と確率を直す": True}
RACES = {"絞らない": lambda picks: picks, "単勝で線を超えた馬がいるレースだけ": forms.with_single, "単勝と枠連の両方が出たレースだけ": forms.both}


def tables(offset: int) -> dict[str, pd.DataFrame]:
    table = outcomes.table(offset)
    return {way: table if view is None else frame_fix.walk(table, view) for way, view in WAYS.items()}


def bands(table: pd.DataFrame) -> pd.DataFrame:
    """期待値の帯ごとの、当たりの数 ÷ 見込み・払戻 ÷ 見込み・実際の回収率（枠連の全部の候補）。"""
    some = table[(table["ticket"] == frame_fix.TICKET) & ~table["refunded"]]
    some = some.assign(帯=pd.cut(some["ev"], BANDS, right=False, labels=NAMES), hit_pay=some["pay"] * some["won"])
    out = some.groupby(["period", "帯"], observed=True).agg(組=("won", "size"), 当たり=("won", "sum"), 見込みの当たり=("p", "sum"), 払戻=("back", "sum"), 見込みの払戻=("hit_pay", "sum"), 見込みの回収率=("ev", "mean"), 実際の回収率=("back", "mean")).reset_index()
    return out.assign(**{"当たり÷見込み": out["当たり"] / out["見込みの当たり"], "払戻÷見込み": out["払戻"] / out["見込みの払戻"]})


def overlap(offset: int, made: dict[str, pd.DataFrame]) -> list[dict]:
    """買う枠連の組が、直す前（線 1.20）とどれだけ同じか。"""
    out, before = [], outcomes.picked(made["直す前"])
    for way in [name for name in WAYS if name != "直す前"]:
        after = outcomes.picked(made[way], frame_ev=forms.FIXED_LINE)
        for period in seen.NAMES:
            left, right = [set(map(tuple, some.loc[(some["ticket"] == frame_fix.TICKET) & (some["period"] == period), seen.KEYS].to_numpy().tolist())) for some in (before, after)]
            out.append({"分前": offset, "直し方": way, "期間": period, "直す前の組": len(left), "直した後の組": len(right), "両方にある組": len(left & right), "直した後のうち前からある割合": len(left & right) / max(len(right), 1)})
    return out


def main() -> None:
    common.lower_priority()
    band_rows, cells, same = [], [], []
    for offset in (14, 12):
        made = tables(offset)
        band_rows += [bands(table).assign(分前=offset, 直し方=way) for way, table in made.items()]
        same += overlap(offset, made)
        for way, table in made.items():
            for line in (1.20,) if way == "直す前" else LINES:
                picks = outcomes.picked(table, frame_ev=line)
                for name, keep in RACES.items():
                    cells += [{"分前": offset, "直し方": way, "枠連の線": line, "残すレース": name, "期間": period, **rates.stats(keep(picks), period)} for period in seen.NAMES]
        print(f"K{offset}", flush=True)
    pd.concat(band_rows, ignore_index=True).to_csv(seen.FOLDER / "fix-bands.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(cells).to_csv(seen.FOLDER / "fix-forms.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(same).to_csv(seen.FOLDER / "fix-overlap.csv", index=False, encoding="utf-8-sig")
    weights = {offset: frame_fix.learn(outcomes.table(offset)[lambda t: (t["ticket"] == frame_fix.TICKET) & ~t["refunded"]]) for offset in (14, 12)}
    print({offset: (np.round(fix.pay, 3).tolist(), round(fix.spread, 4), np.round(fix.view, 3).tolist()) for offset, fix in weights.items()})


if __name__ == "__main__":
    sys.exit(main())
