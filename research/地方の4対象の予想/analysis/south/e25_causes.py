"""最後の期間で成績が下がった原因を、決めた方式の買い目を分けて数える。

    python e25_causes.py            # 出力は south/data/seen/cause-*.csv

- cause-parts: 枠連と単勝を、「単勝でも線を超えた馬がいるレース」と「いないレース」に分けた成績（3つの予想・2つの時刻）。
- cause-hits: 当たりの数を、確定の市場の見込み・運を除いた見込みと比べる（期間ごと・月ごと）。月ごとには、オッズの記録が無いレースと、古くて見送ったレースの数も出す。
- cause-lines: 枠連だけ・単勝だけを、線を7通りずつ替えて買った成績。
- cause-view: 予想の当てる力（勝った馬に付けた確率の log。締め切りの見立ての市場・確定の市場との差）を、期間ごと・月ごとに。
「ずれ（σ）」は、当たりの数が見込みから、偶然の揺れの何倍離れているか（組どうしは独立とみなす。同じレースの組は同時に当たらないので、本当の揺れはこれより少し小さい）。
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import setup  # noqa: F401  置き場の準備（共通部品を読み込めるようにする）

import chosen
import common
import forms
import outcomes
import rates
import seen

FRAME_LINES, SINGLE_LINES = (1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0), (1.0, 1.05, 1.10, 1.15, 1.2, 1.25, 1.3)
LOG = 1000          # 当てる力の単位（log の差の 1000 倍）


def of(rows: pd.DataFrame, ticket: str) -> pd.DataFrame:
    return rows[rows["ticket"] == ticket]


def parts() -> pd.DataFrame:
    out = []
    for offset in (14, 12):
        for model in seen.FORMS:
            picks = outcomes.picked(outcomes.table(offset, model))
            inside, outside = forms.with_single(picks), forms.without_single(picks)
            axis = inside["race_id"].map(of(inside, "単勝").set_index("race_id")["frame_of"])
            around = (inside["a"] == axis) | (inside["b"] == axis)
            groups = {"枠連・単勝でも線を超えた馬がいるレース": of(inside, "枠連"), "　そのうち、その馬の枠を含む組": of(inside[around], "枠連"), "　そのうち、含まない組": of(inside[~around], "枠連"), "枠連・いないレース": outside, "単勝・枠連も出たレース": of(forms.both(picks), "単勝"), "単勝・全部": of(picks, "単勝")}
            out += [{"分前": offset, "予想": model, "分け方": name, "期間": period, **rates.stats(rows, period)} for name, rows in groups.items() for period in seen.NAMES]
    return pd.DataFrame(out)


def drift(won: pd.Series, chance: pd.Series) -> float:
    return float((won.sum() - chance.sum()) / np.sqrt((chance * (1 - chance)).sum()))


def hits_of(rows: pd.DataFrame) -> dict[str, float]:
    """当たりの数と、2つの見込み。"""
    fair = rows["mix"] * rows["final"]
    return {"点数": len(rows), "当たり": rows["won"].sum(), "市場の見込み": rows["q"].sum(), "運を除いた見込み": rows["mix"].sum(), "ずれ（σ）": drift(rows["won"], rows["mix"]), "回収率": rows["back"].mean(), "運を除いた回収率": fair.mean(),
            "当たりの平均払戻（倍）": rows.loc[rows["won"] > 0, "back"].mean(), "見込みの平均払戻（倍）": fair.sum() / rows["mix"].sum()}


def supply(offset: int) -> pd.DataFrame:
    """月ごとの、行われたレース・オッズの記録が無いレース・古くて見送ったレース。"""
    races, table = rates.held(), seen.horses(offset)
    have, old = set(table["race_id"]), set(table.loc[table["old"], "race_id"])
    return races.assign(月=races["date"].str[:7], 記録なし=~races["race_id"].isin(have), 古い=races["race_id"].isin(old)).groupby("月").agg(行われた=("race_id", "size"), 記録なし=("記録なし", "sum"), 古い=("古い", "sum"))


def hits() -> pd.DataFrame:
    out = []
    for offset in (14, 12):
        picks = outcomes.picked(outcomes.table(offset))
        picks = picks[~picks["refunded"]].assign(月=lambda t: t["date"].str[:7])
        groups = {"全部": picks, "単勝": of(picks, "単勝"), "枠連・単勝でも線を超えた馬がいるレース": of(forms.with_single(picks), "枠連"), "枠連・いないレース": forms.without_single(picks)}
        for name, rows in groups.items():
            spans = {period: rows[rows["period"] == period] for period in seen.NAMES}
            out += [{"分前": offset, "分け方": name, "いつ": period, "レース": part["race_id"].nunique(), **hits_of(part)} for period, part in spans.items()]
            months = pd.DataFrame([{"分前": offset, "分け方": name, "いつ": month, "レース": part["race_id"].nunique(), **hits_of(part)} for month, part in rows.groupby("月")])
            out += months.merge(supply(offset), left_on="いつ", right_index=True, how="left").to_dict("records")
    return pd.DataFrame(out)


def lines() -> pd.DataFrame:
    out = []
    for offset in (14, 12):
        table = outcomes.table(offset)
        for line in FRAME_LINES:
            rows = outcomes.picked(of(table, "枠連"), frame_ev=line)
            out += [{"分前": offset, "券種": "枠連", "線": line, "期間": period, **rates.stats(rows, period)} for period in seen.NAMES]
        for line in SINGLE_LINES:
            rows = outcomes.picked(of(table, "単勝"), single_ev=line)
            out += [{"分前": offset, "券種": "単勝", "線": line, "期間": period, **rates.stats(rows, period)} for period in seen.NAMES]
    return pd.DataFrame(out)


def view() -> pd.DataFrame:
    """勝った馬に付けた確率の log の、市場との差（× 1000）と、その揺れ（標準誤差）。"""
    out = []
    for offset in (14, 12):
        horses = seen.horses(offset)
        horses = horses[~horses["old"]].copy()
        inverse = 1.0 / horses["final_odds"]
        horses["q"] = inverse / inverse.groupby(horses["race_id"]).transform("sum")
        winners = horses[(horses["finish"] == 1) & horses["ran"]].copy()
        winners["見立てとの差"] = LOG * np.log(winners["p_close"] / winners["m_close"])
        winners["確定との差"] = LOG * np.log(winners["p_close"] / winners["q"])
        winners = winners.assign(期間=seen.period_of(winners["race_date"]), 月=winners["race_date"].str[:7])
        for key in ("期間", "月"):
            some = winners.groupby(key)[["見立てとの差", "確定との差"]].agg(["mean", "sem"])
            some.columns = ["締め切りの見立てとの差", "その揺れ", "確定の市場との差", "その揺れ（確定）"]
            out.append(some.assign(分前=offset, レース=winners.groupby(key)["race_id"].nunique()).rename_axis("いつ").reset_index())
    return pd.concat(out, ignore_index=True)


def main() -> None:
    common.lower_priority()
    for name, make in {"parts": parts, "hits": hits, "lines": lines, "view": view}.items():
        table = make()
        table.to_csv(seen.FOLDER / f"cause-{name}.csv", index=False, encoding="utf-8-sig")
        print(f"cause-{name}: {len(table)} 行（予想 {chosen.FORM}）", flush=True)


if __name__ == "__main__":
    sys.exit(main())
