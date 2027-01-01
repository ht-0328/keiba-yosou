"""上のクラスのダートのレース（中央の3勝クラス以上、地方のオープン・重賞・交流重賞、中央馬と地方馬が一緒に走る条件戦）の材料の表を作る。

    python c03_features.py [最後]

どの材料も、その日より前のレースだけから作る（馬・騎手・調教師の成績は前の日まで。体重・斤量・枠・騎手は当日の出馬表）。
確定の単勝・着順は、答え（won・finish・final_win）としてだけ残し、材料の名前（f_ で始まる列）には入れない。
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import g_common as g
from g_common import base, common

LAGS = 5
SMALL_TRACKS = ("36", "42", "45", "46", "47", "48", "50", "51", "54", "55")          # 1周 1,200m 以下の小回り
MARKET_LIKE = ("f_mkt_last", "f_mkt_mean3")


def lag(table: pd.DataFrame, column: str) -> np.ndarray:
    group = table.groupby("horse_id", sort=False)[column]
    return np.column_stack([group.shift(k).to_numpy(dtype=float) for k in range(1, LAGS + 1)])


def before_sum(table: pd.DataFrame, value: pd.Series, keys: list[str]) -> np.ndarray:
    """同じ組（``keys``）の、これより前の行の合計（累計から今回の分を引かない。小数の丸めの誤差に今回の結果が残るので、累計を1行ずらす）。"""
    groups = [table[key] for key in keys]
    total = value.astype(float).fillna(0.0).groupby(groups).cumsum()
    return total.groupby(groups).shift(1).fillna(0.0).to_numpy()


def people(table: pd.DataFrame, code: str, days: int = 365) -> pd.DataFrame:
    """騎手・調教師の、前の日までの ``days`` 日の騎乗数・勝率・市場の見込みに対する勝ち数の差（1騎乗あたり）。"""
    daily = table[table["ran"]].groupby([code, "day"]).agg(n=("won", "size"), w=("won", "sum"), e=("share", "sum")).reset_index().sort_values("day")
    daily[["n", "w", "e"]] = daily.groupby(code)[["n", "w", "e"]].cumsum()
    out = table[[code, "day"]].assign(row=np.arange(len(table))).sort_values("day")
    far = out.assign(day=out["day"] - days)
    near = pd.merge_asof(out, daily, on="day", by=code, allow_exact_matches=False)
    old = pd.merge_asof(far, daily, on="day", by=code, allow_exact_matches=False)
    n, w, e = [(near[name].fillna(0).to_numpy() - old[name].fillna(0).to_numpy()) for name in ("n", "w", "e")]
    result = pd.DataFrame({"n": n, "rate": (w + 2.0) / (n + 25.0), "beat": (w - e) / (n + 40.0)}, index=out["row"].to_numpy())
    return result.sort_index()


def horse_features(table: pd.DataFrame) -> pd.DataFrame:
    """馬の材料。``table`` はダートの全部の行（日付の順）。"""
    out = pd.DataFrame(index=table.index)
    day, field = table["day"].to_numpy(), table["field"].to_numpy()
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore", RuntimeWarning)
        for kind in ("time", "mkt"):
            perf = lag(table, f"perf_{kind}")
            out[f"f_{kind}_pre"] = table[f"pre_{kind}"]
            out[f"f_{kind}_last"], out[f"f_{kind}_mean3"] = perf[:, 0], np.nanmean(perf[:, :3], axis=1)
            out[f"f_{kind}_best5"], out[f"f_{kind}_2nd5"] = np.nanmax(perf, axis=1), -np.sort(-np.where(np.isnan(perf), -99, perf), axis=1)[:, 1]
        out.loc[out["f_time_2nd5"] < -50, "f_time_2nd5"] = np.nan
        out.loc[out["f_mkt_2nd5"] < -50, "f_mkt_2nd5"] = np.nan
        perf = lag(table, "perf_time")
        near = np.abs(lag(table, "distance_m") - table["distance_m"].to_numpy()[:, None]) <= 200
        out["f_time_near"] = np.nanmax(np.where(near, perf, np.nan), axis=1)
        out["f_trend"] = np.nanmean(perf[:, :2], axis=1) - np.nanmean(perf[:, 2:], axis=1)
        out["f_spread"] = np.nanstd(perf, axis=1)
        wet = lag(table, "wet")
        out["f_time_wet"] = np.nanmax(np.where(wet == 1, perf, np.nan), axis=1)
        early = lag(table, "early")
        out["f_early3"], out["f_early_best"] = np.nanmean(early[:, :3], axis=1), np.nanmin(early, axis=1)
        out["f_level_last"], out["f_level_max5"] = lag(table, "level_time")[:, 0], np.nanmax(lag(table, "level_time"), axis=1)
        out["f_finish_last"], out["f_finish_mean3"] = lag(table, "finish_share")[:, 0], np.nanmean(lag(table, "finish_share")[:, :3], axis=1)
        out["f_last3f_mean3"] = np.nanmean(lag(table, "last3f_share")[:, :3], axis=1)
    out["f_runs"] = table["runs_time"]
    out["f_interval"] = np.clip(day - lag(table, "day")[:, 0], 0, 400)
    out["f_distance_change"] = table["distance_m"].to_numpy() - lag(table, "distance_m")[:, 0]
    out["f_carried_change"] = table["carried"].to_numpy() - lag(table, "carried")[:, 0]
    out["f_same_jockey"] = (table["jockey_code"] == table.groupby("horse_id")["jockey_code"].shift(1)).astype(float)
    ran = table["ran"].astype(float)
    local = (table["side"] == "N").astype(float)
    small = table["venue_code"].isin(SMALL_TRACKS).astype(float)
    graded = ((table["side"] == "N") & table["class_order"].isin([18, 19, 20])).astype(float)
    top = (((table["side"] == "J") & table["class_order"].between(8, 10)) | (graded == 1)).astype(float)
    top3 = (table["finish"] <= 3).astype(float)
    group = ["horse_id"]
    out["f_local_runs"] = before_sum(table, local * ran, group)
    out["f_local_top3"] = before_sum(table, local * top3, group) / np.maximum(out["f_local_runs"], 1)
    out["f_small_runs"] = before_sum(table, small * ran, group)
    out["f_small_perf"] = before_sum(table, small * (table["perf_time"] - table["pre_time"]).fillna(0), group) / (out["f_small_runs"] + 2)
    out["f_local_perf"] = before_sum(table, local * (table["perf_time"] - table["pre_time"]).fillna(0), group) / (out["f_local_runs"] + 2)
    out["f_top_runs"], out["f_top_wins"], out["f_top_top3"] = [before_sum(table, top * value, group) for value in (ran, (table["finish"] == 1).astype(float), top3)]
    out["f_graded_runs"], out["f_graded_top3"] = [before_sum(table, graded * value, group) for value in (ran, top3)]
    out["f_venue_runs"] = before_sum(table, ran, ["horse_id", "venue_code"])
    out["f_venue_top3"] = before_sum(table, top3, ["horse_id", "venue_code"]) / np.maximum(out["f_venue_runs"], 1)
    out["f_win_rate"] = (before_sum(table, (table["finish"] == 1).astype(float), group) + 0.2) / (before_sum(table, ran, group) + 2)
    out["f_field_last"] = lag(table, "field")[:, 0]
    out["f_field"] = field
    return out


def race_features(out: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """同じレースの中での比べ（平均との差・いちばん上との差・順位）と、逃げ・先行の馬の数。"""
    race = table["race_id"]
    parts = {}
    for name in ("f_time_pre", "f_mkt_pre", "f_time_best5", "f_mkt_mean3", "f_mkt_last", "f_time_mean3", "f_time_near", "f_level_max5", "f_top_top3", "f_jockey_rate", "f_trainer_rate", "f_early3", "f_carried", "f_body"):
        group = out[name].groupby(race)
        parts[f"{name}_c"] = out[name] - group.transform("mean")
        parts[f"{name}_gap"] = out[name] - group.transform("max")
        parts[f"{name}_r"] = group.rank(ascending=False)
    front = (out["f_early3"] <= 0.25).astype(float)
    parts["f_front_rivals"] = front.groupby(race).transform("sum") - front
    parts["f_jra_count"] = out["f_jra"].groupby(race).transform("sum")
    side = [race, out["f_jra"]]
    parts["f_time_side_gap"] = out["f_time_pre"] - out["f_time_pre"].groupby(side).transform("max")
    parts["f_mkt_side_rank"] = out["f_mkt_pre"].groupby(side).rank(ascending=False)
    return pd.concat([out, pd.DataFrame(parts)], axis=1)


def upper(table: pd.DataFrame) -> pd.Series:
    """学ぶ・当てるレース。どの種類かを文字で返す（対象外は空）。"""
    mixed = table["is_jra"].groupby(table["race_id"]).transform("mean").between(0.01, 0.99)
    kind = np.select([(table["side"] == "J") & table["class_order"].between(6, 10), (table["side"] == "J") & (table["class_order"] == 5), (table["side"] == "N") & table["class_order"].isin([18, 19, 20]),
                      (table["side"] == "N") & table["class_order"].isin([15, 16, 17]), (table["side"] == "N") & mixed], ["中央の上級", "中央の3勝", "交流重賞", "地方の重賞", "条件の交流"], "")
    return pd.Series(kind, index=table.index)


def build(table: pd.DataFrame) -> pd.DataFrame:
    """能力の数字の付いた出走の表（c02）から、上のクラスのダートのレースの材料の表を作る。"""
    table = table[table["surface"] == "ダート"].reset_index(drop=True)
    table["day"] = (pd.to_datetime(table["race_date"]) - pd.Timestamp("2010-01-01")).dt.days
    table["field"] = table.groupby("race_id")["horse_no"].transform("size")
    table["won"] = (table["finish"] == 1).astype(float)
    inverse = (1.0 / table["win_odds"]).where(table["win_odds"] > 0)
    table["share"] = (inverse / inverse.groupby(table["race_id"]).transform("sum")).fillna(0)
    table["is_jra"] = ((table["side"] == "J") & (table["affiliation"] != "招待")) | table["affiliation"].isin(g.JRA_SIDE)
    table["wet"] = table["condition_code"].isin(["3", "4"]).astype(float)
    table["early"] = table["first_corner_rank"] / table["field"]
    table["finish_share"] = table["finish"] / table["field"]
    table["last3f_share"] = table["last3f_rank"] / table["field"]
    out = horse_features(table)
    for code, name in (("jockey_code", "jockey"), ("trainer_code", "trainer")):
        found = people(table, code)
        out[f"f_{name}_n"], out[f"f_{name}_rate"], out[f"f_{name}_beat"] = found["n"].to_numpy(), found["rate"].to_numpy(), found["beat"].to_numpy()
    out["f_jockey_jra"] = table["jockey_code"].str[:2].isin(["00", "01"]).astype(float)
    out["f_jra"] = table["is_jra"].astype(float)
    out["f_carried"], out["f_body"], out["f_body_change"] = table["carried"], table["body_weight"], table["weight_change"].where(table["weight_change"].abs() < 90)
    out["f_age"], out["f_female"], out["f_gelding"] = table["age"], (table["sex"] == "牝").astype(float), (table["sex"] == "セン").astype(float)
    out["f_post"] = table["horse_no"] / table["field"]
    out["f_distance"], out["f_wet"], out["f_small"] = table["distance_m"], table["wet"], table["venue_code"].isin(SMALL_TRACKS).astype(float)
    out["f_handicap"] = (table["weight_type"] == "ハンデ").astype(float)
    out["f_home"] = 0.0
    last_venue = table["venue_code"].where(table["side"] == "N").groupby(table["horse_id"]).shift(1)
    out["f_home"] = (last_venue == table["venue_code"]).astype(float)
    table["kind"] = upper(table)
    keep = table["kind"] != ""
    out = race_features(out[keep], table[keep])
    meta = table.loc[keep, ["race_id", "race_date", "venue_code", "race_name", "kind", "class_order", "grade_code", "horse_no", "frame_no", "horse_id", "jockey_code", "affiliation", "is_jra", "ran", "abnormal", "finish", "won", "win_odds"]]
    return pd.concat([meta.rename(columns={"win_odds": "final_win"}), out.astype("float32")], axis=1).reset_index(drop=True)


def main() -> None:
    common.lower_priority()
    tag = "-最後" if len(sys.argv) > 1 and sys.argv[1] == "最後" else ""
    result = build(pd.read_parquet(g.DATA / f"history{tag}.parquet"))
    result.to_parquet(g.DATA / f"features{tag}.parquet", index=False)
    print(f"{len(result):,} 行・材料 {sum(name.startswith('f_') for name in result.columns)}")
    print(result.groupby(["kind", result["race_date"].str[:4]])["race_id"].nunique().unstack(0).to_string())


if __name__ == "__main__":
    main()
