"""決めた方式の予想そのものの力を確かめる: どの券種で市場に勝てているか・割安な順の馬は見込みどおり来ているか・予想を直すと良くなるか・直したら買い目の成績は変わるか。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/kochi/k25_forecast_check.py"

出力は kochi/改善-予想の直し.md。どの期間も、もう見た期間。
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import here  # noqa: E402
import cases as case_table  # noqa: E402
import common  # noqa: E402
import few_horses  # noqa: E402
import gap_fit  # noqa: E402
import mixing  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plans  # noqa: E402
import repaired_view  # noqa: E402
import seen_periods  # noqa: E402
import tally  # noqa: E402
import year_swing  # noqa: E402
from cases import Case  # noqa: E402
from race_view import RaceView  # noqa: E402

SCOPES = mixing.SCOPES
MINUTES = (14, 12)
PLAN_NAMES = ("決めた方式", "3頭 ワ200連100複200単1着6点・Cは半分", "単300ワ300複200単1着6点・Cは単勝のほかを減らす", "軸2頭 単8点複（割安2頭）200ワ600連300・Cは半分")


def by_order(table: list[Case]) -> list[list[str]]:
    """割安な順ごとの、実際に来た数 ÷ 予想の見込み・市場の見込み。"""
    rows = []
    for case in table:
        if case.finish is None:
            continue
        top3 = case_table.close_chance(case, "3連単")
        close3 = top3.sum(axis=(1, 2)) + top3.sum(axis=(0, 2)) + top3.sum(axis=(0, 1))
        for place, at in enumerate([*few_horses.cheap_order(case.view), case.view.favorite], 1):
            name = "1番人気" if at == case.view.favorite else f"割安{place}位"
            rows.append((name, case.period, case.view.p1[at], case.view.share[at], at == case.finish[0], case.view.top3[at], close3[at], at in case.finish))
    data = pd.DataFrame(rows, columns=["馬", "period", "勝ちの予想", "勝ちの市場", "勝ち", "3着内の予想", "3着内の市場", "3着内"])
    lines = []
    for name in ("1番人気", *[f"割安{place}位" for place in range(1, 9)]):
        part = data[data["馬"] == name]
        cells = [name, f"{len(part)}"]
        for kind in ("勝ち", "3着内"):
            cells.append(f"{part[kind].mean():.1%}")
            cells += ["・".join(f"{x[kind].sum() / x[f'{kind}の{world}'].sum():.2f}" for x in (part[(part["period"] == scope) | (scope == "全部")] for scope in SCOPES)) for world in ("予想", "市場")]
        lines.append(cells)
    return lines


def wider(view: RaceView, times: float) -> RaceView:
    """予想の、売れ方からのずれを ``times`` 倍にした材料。"""
    first, later = repaired_view.stages(view)
    market = np.log(view.share)
    return repaired_view.rebuilt(view, view.numbers, view.frames, view.win, view.place_low, market + times * (first - market), market + times * (later - market))


def bets_after(table: list[Case]) -> list[list[str]]:
    """ずれを直した予想で組み直したときの成績と、買い目の変わったレースの割合。"""
    fixed = [dataclasses.replace(case, view=wider(case.view, year_swing.WIDER)) for case in table]
    lines = []
    for name in PLAN_NAMES:
        form = plans.PLANS[name]
        now, new = (tally.by_period(tally.run(part, form)) for part in (table, fixed))
        same = np.mean([sorted(line for ticket, combos, yen in form(a) for line in [(ticket, tuple(sorted(combos)), yen)]) == sorted(line for ticket, combos, yen in form(b) for line in [(ticket, tuple(sorted(combos)), yen)]) for a, b in zip(table, fixed)])
        lines.append([name, *[" / ".join(f"{found[scope]['回収率']:.0%}" for scope in SCOPES) for found in (now, new)], f"{1 - same:.0%}"])
    return lines


def have_quinella(data: pd.DataFrame) -> str:
    races = data.groupby("race_id").agg(period=("period", "first"), have=("quinella", lambda part: part.notna().any()))
    return "・".join(f"{period} {int(part['have'].sum())}/{len(part)}" for period, part in ((period, races[races["period"] == period]) for period in seen_periods.PERIODS))


def main() -> None:
    common.lower_priority()
    text = ["# 高知ファイナルの予想そのものの力と、直し（改善研究）", "", "決めた方式の予想（足し算の予想）が、どの券種で市場に勝てているか、割安な順の馬が見込みどおり来ているか、直すと良くなるかを数えた。どれも、もう見た期間。",
            "「差」は、当たった組に付けていた確率の対数の、1レースあたりの差。かっこの中は、差が誤差の何倍か（2倍を超えると、偶然とは言いにくい）。", ""]
    for minutes in MINUTES:
        table = tally.load(minutes)
        data = gap_fit.table(minutes)
        text += [f"## 発走 {minutes} 分前", "", "### 予想は、締め切りの市場（確定オッズの割合）より当たっているか", "", "プラスなら予想の勝ち。いちばん合う混ぜ方は、0 が市場だけ・1 が予想だけ（かっこは95%の幅）。", "",
                 common.table(mixing.HEAD, mixing.against_market(table)), "", "### 割安な順の馬は、見込みどおり来ているか（作る・選ぶ・最後・全部）", "", "1.00 = 見込みどおり。1 より大きい = 見込みより多く来た。", "",
                 common.table(["馬", "頭数", "勝率", "勝ち ÷ 予想", "勝ち ÷ 単勝の売れ方", "3着以内率", "3着以内 ÷ 予想", "3着以内 ÷ 締め切りの市場"], by_order(table)), "", "### 予想を直すと、当たり具合は良くなるか（今の予想との差）", "", f"発走前の馬連のオッズがあるレース: {have_quinella(data)}。無いレースでは、馬連を足した直しは単勝の売れ方だけになる。", ""]
        lines = []
        for name in (*gap_fit.FIXED, *gap_fit.LEARNED):
            found, weight = gap_fit.gains(data, name)
            lines.append([name, *gap_fit.told(found, SCOPES), "決めた倍率" if name in gap_fit.FIXED else "、".join(f"{stage} {values}" for stage, values in weight.items())])
        text += [common.table(["直し方", *SCOPES, "最後に学んだ重み（売れ方・ずれ・足した券種）"], lines), "", f"### ずれを {year_swing.WIDER} 倍に直した予想で組み直すと（作る / 選ぶ / 最後 / 全部）", "", common.table(["買い方", "今の予想", "直した予想", "買い目の変わったレース"], bets_after(table)), ""]
        print(f"K{minutes}: 済み", flush=True)
    (here.OUT / "改善-予想の直し.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
