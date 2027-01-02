"""専用の能力の予想を、年ごとに「その年より前」だけで学んで当てる。出力は graded/data/ability[-最後].parquet（交流重賞だけ。格の無い交流重賞も入る）。

    python c04_ability.py            # 研究の期間。年ごとの表が材料より新しければ、それを使う
    python c04_ability.py 最後

p_tree = 木（種を変えた2本の平均）、p_logit = 少ない材料の式、p_own = 2つの幾何平均。どれもその日のオッズを使わない（過去のレースの確定オッズから作った能力の数字は使う）。
p_tree_pure は、過去のオッズから作った材料も全部抜いた木（比べるため）。
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import g_common as g
import g_models as m
from g_common import base, common

FAR = "9999"          # 一覧の全部の日付


def wanted(table: pd.DataFrame) -> pd.Series:
    """予想を付ける行: ダートグレードの交流重賞と、レースの一覧で交流重賞に入っている格の無い重賞。学ぶ行と、その種類・重みは変えない（格の無い重賞は、学ぶときは「地方の重賞」のまま）。"""
    return (table["kind"] == "交流重賞") | table["race_id"].isin(set(g.graded_races(FAR)["race_id"]))


def predict_year(table: pd.DataFrame, first: str, end: str) -> pd.DataFrame:
    train = m.ready(table[table["race_date"] < first])
    part = table[(table["race_date"] >= first) & (table["race_date"] < end) & wanted(table)].copy()
    part["code"] = pd.factorize(part["race_id"])[0]
    features = [name for name in table.columns if name.startswith("f_")]
    pure = [name for name in features if "mkt" not in name and "beat" not in name]
    for column, names in (("p_tree", features), ("p_tree_pure", pure)):
        raw = sum(m.fit_trees(train, names, seed).predict(part[names], raw_score=True) for seed in m.SEEDS) / len(m.SEEDS)
        part[column] = g.softmax_by(raw, part["code"].to_numpy())
    wide, near = m.logit_frame(train), m.logit_frame(part)
    center, scale = m.standard(wide, m.LOGIT)
    beta = m.fit_logit(m.design(wide, m.LOGIT, center, scale), train["code"].to_numpy(), train["won"].to_numpy(float), train["kind"].map(m.KIND_WEIGHT).to_numpy(), 20.0)
    part["p_logit"] = g.softmax_by(m.design(near, m.LOGIT, center, scale) @ beta, part["code"].to_numpy())
    part["p_own"] = g.softmax_by(0.5 * np.log(part["p_tree"]) + 0.5 * np.log(part["p_logit"]), part["code"].to_numpy())
    print(first[:4], f"学ぶ {train['race_id'].nunique():,} レース → 当てる {part['race_id'].nunique()}", dict(zip([n[2:] for n in m.LOGIT], beta.round(2))) if first[:4] in ("2020", "2026") else "", flush=True)
    return part


def saved_year(table: pd.DataFrame, year: int, tag: str) -> pd.DataFrame:
    """保存した年の予想。材料より古いか、対象に加わったレースがまだ入っていなければ、作り直す。"""
    path = g.DATA / f"ability-{year}{tag}.parquet"
    races = set(table.loc[(table["race_date"].str[:4] == str(year)) & wanted(table), "race_id"])
    if g.stale(path, g.DATA / f"features{tag}.parquet") or races - set(pd.read_parquet(path, columns=["race_id"])["race_id"]):
        predict_year(table, f"{year}-01-01", f"{year + 1}-01-01").to_parquet(path, index=False)
    return pd.read_parquet(path)


def years(table: pd.DataFrame, tag: str) -> range:
    """予想を付ける年。交流重賞の走った、いちばん新しい年まで。

    年の初めは、ほかの種類の重賞だけが先に走る。その年をそのまま渡すと、当てる行が 0 行になり、木のモデルが止まる。
    """
    last = int(table.loc[wanted(table), "race_date"].max()[:4])
    return range(int(base.FINAL_FROM[:4]) if tag else 2018, last + 1)


def main() -> None:
    common.lower_priority()
    tag = "-最後" if len(sys.argv) > 1 and sys.argv[1] == "最後" else ""
    table = pd.read_parquet(g.DATA / f"features{tag}.parquet")
    parts = [saved_year(table, year, tag) for year in years(table, tag)]
    out = pd.concat(parts, ignore_index=True).drop(columns="code")
    out.to_parquet(g.DATA / f"ability{tag}.parquet", index=False)
    if tag:
        return
    out["market"] = (1 / out["final_win"]).where(out["ran"])
    names = ["market", "p_own", "p_tree", "p_tree_pure", "p_logit"]
    for title, part in (("2018-2019", out[out["race_date"] < "2020"]), ("作る", out[out["race_date"].between("2020-01-01", "2024-06-30")]), ("選ぶ", out[out["race_date"] >= "2024-07-01"])):
        print(title, part["race_id"].nunique(), {name: tuple(round(v, 3) for v in m.score_line(part, name)) for name in names})


if __name__ == "__main__":
    main()
