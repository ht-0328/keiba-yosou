"""足し算の予想（linear_model.py）を、学ぶ範囲・縮め方・材料の組を変えて、年ごとに作って比べる。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/kochi/k05_linear.py"

- 年 Y のファイナルは、Y より前の年だけで学ぶ。縮め方（ridge）とファイナルの重みは、2018 年までで学び 2019 年のファイナルと高知の全レースで確かめて選ぶ（作る・選ぶの期間を見ない）。
- 物差しは、実際の1着・2着・3着の馬に付けた確率の対数（市場だけのときとの差）。
出力は data/scores-足し算-<名前>-K<K>.parquet と kochi/05-予想の比べ-足し算.md。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import here  # noqa: E402
import common  # noqa: E402
import k04_models as shared  # noqa: E402
import linear_model  # noqa: E402
import market  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import stage_model  # noqa: E402

ALL = list(linear_model.GROUPS)
SCOPES = {"高知の全部": "全部", "同じ距離": "距離", "ファイナルだけ": "ファイナル"}


def rate(rows: pd.DataFrame, scores: pd.DataFrame) -> np.ndarray:
    return stage_model.log_likelihood(rows, scores)[["ll1", "ll2", "ll3"]].mean().to_numpy()


def choose(learn: pd.DataFrame, names: list[str], where: str) -> tuple[float, float]:
    """2019 年での確かめで、縮め方とファイナルの重みを選ぶ。"""
    past, valid = shared.scope(learn[learn["race_date"] < "2019-01-01"], where), learn[learn["race_date"].str[:4] == "2019"]
    valid = valid if where != "ファイナル" else valid[valid["is_target"]]
    found = {(ridge, weight): rate(valid, linear_model.LinearModel.fit(past, names, ridge, weight).scores(valid)).sum()
             for ridge in linear_model.RIDGE for weight in ((1.0,) if where == "ファイナル" else (1.0, 5.0))}
    return max(found, key=found.get)


def walk(learn: pd.DataFrame, applied: dict[int, pd.DataFrame], names: list[str], where: str, ridge: float, weight: float) -> tuple[dict[int, pd.DataFrame], dict[int, linear_model.LinearModel]]:
    found, models = {k: [] for k in applied}, {}
    for year in shared.YEARS:
        models[year] = linear_model.LinearModel.fit(shared.scope(learn[learn["race_date"] < f"{year}-01-01"], where), names, ridge, weight)
        for k, rows in applied.items():
            found[k].append(models[year].scores(rows[rows["race_date"].str[:4] == str(year)]))
    return {k: pd.concat(rows, ignore_index=True) for k, rows in found.items()}, models


def compared(rows: pd.DataFrame, scores: pd.DataFrame, base: pd.DataFrame) -> list[str]:
    """市場だけとの差（作る／選ぶ。1着・2着・3着の段と、合計 ÷ 標準誤差）。"""
    mine, market_only = stage_model.log_likelihood(rows, scores).set_index("race_id"), base.set_index("race_id")
    gap = mine[["ll1", "ll2", "ll3"]] - market_only[["ll1", "ll2", "ll3"]]
    cells = []
    for mask in (here.is_make(mine["race_date"]), here.is_choose(mine["race_date"])):
        part = gap[mask]
        total = part.sum(axis=1)
        cells += [*[f"{value:+.4f}" for value in part.mean()], f"{total.mean() / (total.std() / len(total) ** 0.5):+.1f}"]
    return cells


HEAD = ["予想", "作る 1着", "作る 2着", "作る 3着", "作る 合計÷誤差", "選ぶ 1着", "選ぶ 2着", "選ぶ 3着", "選ぶ 合計÷誤差"]


def main() -> None:
    common.lower_priority()
    learn = linear_model.prepared(shared.learn_table(linear_model.needed()))
    table = pd.read_parquet(here.table_file(), columns=linear_model.needed())
    applied = {k: linear_model.prepared(market.finals(table, k)) for k in shared.MINUTES}
    rows = applied[10]
    plain = pd.DataFrame({"race_id": rows["race_id"], "horse_no": rows["horse_no"], "s1": rows["lm"], "s2": rows["lm"], "s3": rows["lm"]})
    base = stage_model.log_likelihood(rows, plain)
    print("市場だけ:", {name: base.loc[mask(base["race_date"]), ["ll1", "ll2", "ll3"]].mean().round(4).tolist() for name, mask in (("作る", here.is_make), ("選ぶ", here.is_choose))}, flush=True)
    table = []

    def run(title: str, names: list[str], where: str, setting: tuple[float, float] | None = None) -> tuple[float, float]:
        setting = setting or choose(learn, names, where)
        scores, models = walk(learn, applied, names, where, *setting)
        for k, part in scores.items():
            part.to_parquet(here.DATA / f"scores-足し算-{title}-K{k}.parquet", index=False)
        table.append([f"{title}（縮め {setting[0]:g}・ファイナルの重み {setting[1]:g}）", *compared(rows, scores[10], base)])
        print(" | ".join(table[-1]), flush=True)
        if title == "高知の全部":
            show(models[2024])
        return setting

    for title, where in SCOPES.items():
        setting = run(title, linear_model.columns(ALL), where)
        if title == "高知の全部":
            best = setting
    run("市場の補正だけ", linear_model.columns([]), "全部", best)
    run("市場の補正だけ-ファイナル", linear_model.columns([]), "ファイナル", (30.0, 1.0))
    for group in ALL:
        run(f"{group}を外す", linear_model.columns([name for name in ALL if name != group]), "全部", best)
    for group in ALL:
        run(f"{group}だけ", linear_model.columns([group]), "全部", best)
    text = ["# 予想の比べ: 足し算の形（買う時刻は発走 10 分前。市場だけとの対数尤度の差。＋なら市場より当たる）", "",
            "2020〜2023 年は、買う時刻のオッズが取れているレースはその値、無いレースは確定オッズ（参考）で当てた。", "", common.table(HEAD, table), ""]
    (here.OUT / "05-予想の比べ-足し算.md").write_text("\n".join(text), encoding="utf-8", newline="\n")


def show(model: linear_model.LinearModel) -> None:
    for stage, beta in model.betas.items():
        order = np.argsort(-np.abs(beta[1:]))[:18]
        print(f"   段{stage}: 市場 {beta[0]:.3f} ・", "・".join(f"{model.names[i][2:]} {beta[1 + i]:+.3f}" for i in order), flush=True)


if __name__ == "__main__":
    main()
