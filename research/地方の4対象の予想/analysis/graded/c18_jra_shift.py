"""中央のダートのオープン・重賞だけから市場のずれを学び、交流重賞へそのまま移して効くかを確かめる（続きの研究の 2）。

    python c18_jra_shift.py

- 確定の単勝の割合を出発点に、ずれの分だけを学ぶ。0 へ引き戻す足し算の式と、浅い木の平均。強さの設定は g_shift.py のまま。
- 年ごとに、それより前の中央のレースだけで学ぶ。先に中央の同じ年で市場を超えるかを見て、そのあと交流重賞に当てる。交流重賞の結果では何も直さない。
- 判定の決まりは docs/交流重賞の続きの研究-先に決めたこと.md。出力は graded/15-中央から移したずれ.md と data/jra-shift-<時刻>.parquet。
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

import g_blend as b
import g_common as g
import g_models as m
import g_shift as shift
from g_common import base, common

import odds
from c08_board import params_for
from c16_signals import MOMENTS, PERIODS, interval, place_from

SIDE = "中央の上級"
SIMPLE = ["log_m", "is_top", "is_23", "m_field", "m_distance", "prev_open", "prev_graded", "prev_local", "f_finish_last", "prev_pop", "f_interval_long", "f_distance_change", "f_same_jockey", "f_jockey_rate_c", "f_carried_c", "f_post", "f_age_old", "f_female", "f_body_change"]
CHECK_YEARS, TARGET_YEARS = range(2016, 2027), range(2020, 2027)


def previous() -> pd.DataFrame:
    """馬ごとの前走（ダート）の格と人気。人気は、頭数で割った順位。"""
    table = pd.read_parquet(g.DATA / "history.parquet", columns=["race_id", "race_date", "surface", "side", "class_order", "horse_no", "horse_id", "win_odds"])
    table = table[table["surface"] == "ダート"]          # 行の順は c02 が日付の順にそろえている（c03 と同じ数え方）
    share = table.groupby("race_id")["win_odds"].rank(method="first") / table.groupby("race_id")["horse_no"].transform("size")
    jra, order = table["side"] == "J", table["class_order"]
    flags = pd.DataFrame({"prev_open": jra & order.between(6, 7), "prev_graded": (jra & order.between(8, 14)) | (~jra & order.between(18, 20)), "prev_local": ~jra & ~order.between(18, 20)}).astype(float).assign(prev_pop=share)
    last = flags.groupby(table["horse_id"]).shift(1)
    return pd.concat([table[["race_id", "horse_no"]], last], axis=1)


def with_bias(rows: pd.DataFrame, win: str) -> pd.DataFrame:
    part = shift.with_market(rows, win).sort_values(["race_date", "race_id", "horse_no"]).reset_index(drop=True)
    rank = part.groupby("race_id")["m"].rank(ascending=False, method="first")
    part["is_23"] = rank.isin([2, 3]).astype(float)
    part["m_field"] = part["log_m"] * (part["f_field"] - 12) / 4
    part["m_distance"] = part["log_m"] * (part["f_distance"] - 1600) / 400
    return part


def linear_x(table: pd.DataFrame, center: pd.Series, scale: pd.Series) -> np.ndarray:
    x = m.design(table, SIMPLE, center, scale)
    x[:, 0] = (table["log_m"] - center["log_m"]) / scale["log_m"]          # 市場だけは切り詰めない
    return x


def tree(train: pd.DataFrame, seed: int) -> lgb.Booster:
    codes, label, offset = train["code"].to_numpy(), train["won"].to_numpy(float), train["log_m"].to_numpy(float)

    def objective(score: np.ndarray, _: lgb.Dataset) -> tuple[np.ndarray, np.ndarray]:
        p = g.softmax_by(offset + score, codes)
        return p - label, np.maximum(p * (1 - p), 1e-6)

    return lgb.train({**shift.SHALLOW, "objective": objective, "seed": seed}, lgb.Dataset(train[SIMPLE], label=label), num_boost_round=shift.ROUNDS)


def fit(past: pd.DataFrame) -> dict[str, object]:
    train = m.ready(with_bias(past, "final_win"))
    center, scale = m.standard(train, SIMPLE)
    start = np.zeros(len(SIMPLE))
    start[0] = scale["log_m"]
    beta = m.fit_logit(linear_x(train, center, scale), train["code"].to_numpy(), train["won"].to_numpy(float), np.ones(len(train)), 60.0, start)
    return {"races": train["race_id"].nunique(), "center": center, "scale": scale, "beta": beta, "trees": [tree(train, seed) for seed in shift.SEEDS]}


def apply(model: dict[str, object], rows: pd.DataFrame, win: str) -> pd.DataFrame:
    part = with_bias(rows, win)
    codes = pd.factorize(part["race_id"])[0]
    raw = sum(one.predict(part[SIMPLE], raw_score=True, num_threads=1) for one in model["trees"]) / len(model["trees"])
    one = g.softmax_by(part["log_m"].to_numpy() + raw, codes)
    two = g.softmax_by(linear_x(part, model["center"], model["scale"]) @ model["beta"], codes)
    part["p"] = g.softmax_by((np.log(one) + np.log(two)) / 2, codes)
    return part


def win_gain(table: pd.DataFrame) -> pd.Series:
    winners = table[table["won"] == 1].drop_duplicates("race_id").set_index("race_id")
    return np.log(winners["p"]) - np.log(winners["m"])


def place_gain(table: pd.DataFrame) -> pd.Series:
    """3着以内の、いまの作り方との差（1頭あたり。レースの平均）。"""
    parts = []
    for year, part in table.groupby(table["race_date"].str[:4]):
        powers = params_for(int(year))["powers"]
        part = part.assign(paid=np.where(part.groupby("race_id")["horse_no"].transform("size") >= 8, 3, 2))
        placed = part["finish"].between(1, part["paid"]).astype(float)
        value = {name: np.clip(place_from(part, name, powers), 1e-4, 1 - 1e-4) for name in ("p", "m")}
        gain = placed * np.log(value["p"] / value["m"]) + (1 - placed) * np.log((1 - value["p"]) / (1 - value["m"]))
        parts.append(gain.groupby(part["race_id"]).mean())
    return pd.concat(parts)


def shown(value: pd.Series) -> str:
    return "{:+.4f}（{:+.4f}〜{:+.4f}）".format(*interval(value))


def main() -> None:
    common.lower_priority()
    table = pd.read_parquet(g.DATA / "features.parquet")
    table = table[table["kind"].isin([SIDE, "交流重賞"])].merge(previous(), on=["race_id", "horse_no"], how="left")
    jra, graded = table[table["kind"] == SIDE], table[table["kind"] == "交流重賞"]
    models = {year: fit(jra[jra["race_date"] < f"{year}-01-01"]) for year in CHECK_YEARS}
    year_of = {name: part["race_date"].str[:4].astype(int) for name, part in (("jra", jra), ("graded", graded))}
    check = pd.concat([apply(models[year], jra[(year_of["jra"] == year) & jra["ran"]], "final_win") for year in CHECK_YEARS])
    value = win_gain(check)
    years = check.drop_duplicates("race_id").set_index("race_id")["race_date"].str[:4]
    lines = ["# 中央のダートのオープン・重賞から学んだ市場のずれ（続きの研究の 2）", "", f"学んだレースは、{', '.join(f'{year}年用 {models[year]['races']:,}' for year in (2020, 2023, 2026))}。数字は市場だけとの対数尤度の差（プラスなら良い。括弧は 95% の幅）。", "",
             "## 中央のレース自身で（年ごとに前だけで学んで当てた。確定オッズ）", "", f"- 勝ち馬: {shown(value)}、{len(value):,} レース。良くなった年は {int((value.groupby(years).mean() > 0).sum())} / {years.nunique()}。", ""]
    rows = []
    for moment in MOMENTS:
        if moment == "確定":
            some = graded[graded["ran"]].assign(live=graded["final_win"])
        else:
            seen = pd.concat([odds.live(base.GRADED, period, int(moment))[0] for period, *_ in PERIODS])[["race_id", "horse_no", "win"]].rename(columns={"win": "live"})
            some = graded.merge(seen, on=["race_id", "horse_no"])
        out = pd.concat([apply(models[year], some[some["race_date"].str[:4] == str(year)], "live") for year in TARGET_YEARS], ignore_index=True)
        out[["race_id", "race_date", "horse_no", "live", "m", "p", "won", "finish"]].to_parquet(g.DATA / f"jra-shift-{moment}.parquet", index=False)
        for period, first, end in PERIODS:
            part = out[out["race_date"].between(first, end, inclusive="left")]
            rows.append([moment if moment == "確定" else f"K{moment}", period, part["race_id"].nunique(), shown(win_gain(part)), shown(place_gain(part))])
    names = pd.Series(models[2026]["beta"] / 1.0, index=SIMPLE).round(3)
    names["log_m"] = round(names["log_m"] / float(models[2026]["scale"]["log_m"]), 3)
    lines += ["## 交流重賞へそのまま移したとき", "", common.table(["時刻", "期間", "レース", "勝ち馬の差", "3着以内の差"], rows), "", "## 足し算の式の重み（2026年用。log_m は 1 なら市場のまま。ほかは材料を同じ大きさにそろえた値）", "", common.table(["材料", "重み"], [[name, value] for name, value in names.items()])]
    g.write(g.OUT / "15-中央から移したずれ.md", lines)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
