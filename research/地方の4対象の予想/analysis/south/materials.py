"""南関東ならではの材料（オッズを使わないもの）。どれも、そのレースの買う時刻までに分かることだけで作る。

    python materials.py            # 2019〜2026-03 の南関東のレース
出力は south/data/materials.parquet（race_id・horse_no・g_*）。

- クラスの体系: 条件の文字（Ａ１〜Ｃ３・3歳・2歳と、組の番号）を1本の物差しにして、前走との差・同じ組の中の差・レースの中での位置を出す。
- 4場の移動: その場と、ほかの場での「市場の見立てより来た分」の差、調教師の地元かどうか、前走の場。
- 転入: 南関東の初戦・2〜3戦目、転入元（中央・ほかの地区）、転入してからの走った数。
- 当日の傾向: 同じ日の前のレース（発走の 25 分より前に発走したもの）の、人気馬・内枠・前に行った馬の「市場の見立てとの差」、当日のその騎手の成績。
- ナイター: 発走時刻（17時から何時間か）と、その馬のナイターでの過去の「見立てとの差」。
- 休み明け・連闘、騎手の乗り替わり（前走の騎手と今回の騎手の、最近の「見立てとの差」）。
"""

from __future__ import annotations

import re
import sys

import numpy as np
import pandas as pd
import setup

import base
import common

LEVEL = {"Ａ１": 8, "Ａ２": 7, "Ｂ１": 6, "Ｂ２": 5, "Ｂ３": 4, "Ｃ１": 3, "Ｃ２": 2, "Ｃ３": 1}
KANJI = {name: at for at, name in enumerate("一二三四五六七八九十", 1)}
CLASS = re.compile(r"([ＡＢＣ][１２３])\s*([一二三四五六七八九十]|\d+)?")
RESULT_LAG = 25          # 前のレースの結果を使ってよいのは、発走がこの分より前のレースだけ（買う時刻 8〜12 分前に、結果が出ている）
SHRINK = 5.0


def class_scale(condition: str, name: str, age: str) -> tuple[float, float]:
    """条件の文字 → （クラスの高さ, 組の番号）。古馬は 1〜9、3歳は 2 前後・2歳は 1 前後で、組の番号が小さいほど上。"""
    text = re.sub(r"[\u3000 ]+", " ", condition or "")
    found = CLASS.findall(text)
    if found:
        levels = [LEVEL.get(letter, 1) for letter, _ in found]
        groups = [KANJI.get(no) or (int(no) if no.isdigit() else 0) for _, no in found if no]
        group = float(np.mean(groups)) if groups else np.nan
        return float(np.mean(levels)) + (0.5 - min(group, 16) / 16 if group == group else 0.0), group
    groups = [KANJI[ch] for ch in text.split(" ") if ch in KANJI]
    group = float(np.mean(groups)) if groups else np.nan
    if "ＯＰ" in text or "以上" in text and "Ａ" in text:
        return (9.0 if age in ("49", "13", "14") else 4.0), np.nan
    return (2.5 if age == "12" else 1.5) - (min(group, 16) / 8 if group == group else 0.5), group


def base_rows() -> pd.DataFrame:
    """南関東の全出走（2016〜。確定の市場の見立てと結果つき。過去の成績として使う）と、レースの条件。"""
    races = pd.read_parquet(base.DATA / "races.parquet")
    races = races[(races["venue"].isin(["42", "43", "44", "45"])) & (races["date"] < base.FINAL_FROM)].copy()
    scale = [class_scale(*row) for row in zip(races["condition"], races["name"], races["age_code"])]
    races["cls"], races["grp"] = [row[0] for row in scale], [row[1] for row in scale]
    post = races["post_time"].where(races["post_time"].fillna("").str.fullmatch(r"\d{4}"))
    races["post"] = post.str[:2].astype(float) * 60 + post.str[2:].astype(float)
    names = ["race_id", "horse_no", "horse_id", "jockey_code", "trainer_code", "frame_no", "race_date", "year", "venue", "ran", "finish", "win_odds", "f_interval_days", "f_from_jra", "f_visitor", "f_venue_last",
             "f_runs_before", "f_early_rank_in_field", "f_post_share", "f_jockey_same_as_last"]
    table = pd.read_parquet(common.FEATURES, columns=names)
    table = table[table["race_date"] < base.FINAL_FROM]
    return table.merge(races[["race_id", "cls", "grp", "post", "race_no"]], on="race_id", how="inner").sort_values(["race_date", "post", "race_id", "horse_no"]).reset_index(drop=True)


def residuals(table: pd.DataFrame) -> pd.Series:
    """そのレースで「確定の市場の見立てより来た分」（3着以内の割合の代わりに、勝ち − 市場の確率 を使う）。"""
    inverse = (1.0 / table["win_odds"]).where(table["ran"] & (table["win_odds"] > 0))
    share = inverse / inverse.groupby(table["race_id"]).transform("sum")
    placed = (table["finish"] <= 3) & table["ran"]
    expected = (share * 3).clip(upper=0.95)
    return (placed.astype(float) - expected).where(share.notna())


def past_mean(table: pd.DataFrame, keys: list[str], value: str, days: bool = True) -> pd.Series:
    """同じ ``keys`` の、前の日までの ``value`` の平均（少ない数は 0 に寄せる）。

    前の日までの合計は、その日の合計を計算に通さずに作る（積み上げた合計を、同じ ``keys`` の中で1行ずらす）。
    「積み上げた合計 − その日の合計」で作ると、その日の結果が丸めの誤差（1e-16 ほど）として値に残る。
    """
    daily = table.groupby([*keys, "race_date"])[value].agg(["sum", "count"]).reset_index().sort_values("race_date")
    grouped = daily.groupby(keys)
    daily["total"] = grouped["sum"].cumsum()
    daily["before_sum"] = daily.groupby(keys)["total"].shift(1).fillna(0.0)
    daily["before_count"] = grouped["count"].cumsum() - daily["count"]          # 数は整数なので、引き直しても誤差は出ない
    daily["mean"] = daily["before_sum"] / (daily["before_count"] + SHRINK)
    return table[[*keys, "race_date"]].merge(daily[[*keys, "race_date", "mean"]], on=[*keys, "race_date"], how="left")["mean"].fillna(0.0)


def today(table: pd.DataFrame) -> pd.DataFrame:
    """同じ日・同じ場の、結果の出ている前のレースだけで数えた、その日の傾向。"""
    work = table[["race_id", "race_date", "venue", "post", "horse_no", "jockey_code", "resid", "win_odds", "f_post_share", "f_early_rank_in_field"]].copy()
    work["rank"] = work.groupby("race_id")["win_odds"].rank(method="first")
    size = work.groupby("race_id")["horse_no"].transform("size")
    work["fav"] = work["resid"].where(work["rank"] <= 2)
    work["inside"] = work["resid"].where(work["f_post_share"] <= 0.4) - 0.0
    work["outside"] = work["resid"].where(work["f_post_share"] >= 0.6)
    work["front"] = work["resid"].where(work["f_early_rank_in_field"] / size <= 0.35)
    races = work.groupby("race_id").agg(race_date=("race_date", "first"), venue=("venue", "first"), post=("post", "first"), fav=("fav", "sum"), inside=("inside", "sum"), outside=("outside", "sum"), front=("front", "sum")).reset_index()
    pairs = races[["race_id", "race_date", "venue", "post"]].merge(races.drop(columns="race_id"), on=["race_date", "venue"], suffixes=("", "_before"))
    pairs = pairs[pairs["post_before"] <= pairs["post"] - RESULT_LAG]
    mean = pairs.groupby("race_id").agg(n=("fav", "size"), fav=("fav", "sum"), inside=("inside", "sum"), outside=("outside", "sum"), front=("front", "sum"))
    for name in ("fav", "inside", "outside", "front"):
        mean[f"d_{name}"] = mean[name] / (mean["n"] + 3.0)
    rides = work[["race_id", "race_date", "venue", "post", "jockey_code", "resid"]]
    own = rides.merge(rides.drop(columns="race_id"), on=["race_date", "venue", "jockey_code"], suffixes=("", "_before"))
    own = own[own["post_before"] <= own["post"] - RESULT_LAG].groupby(["race_id", "jockey_code"])["resid_before"].sum().rename("d_jockey").reset_index()
    out = work[["race_id", "jockey_code"]].merge(mean[["d_fav", "d_inside", "d_outside", "d_front"]], left_on="race_id", right_index=True, how="left").merge(own, on=["race_id", "jockey_code"], how="left")
    return out[["d_fav", "d_inside", "d_outside", "d_front", "d_jockey"]].fillna(0.0)


def build(table: pd.DataFrame) -> pd.DataFrame:
    table = table.copy()
    table["resid"] = residuals(table)
    group = table.groupby("horse_id")
    last_cls, last_grp = group["cls"].shift(1), group["grp"].shift(1)
    out = table[["race_id", "horse_no"]].copy()
    out["g_cls"], out["g_grp"] = table["cls"], table["grp"]
    out["g_cls_change"] = table["cls"] - last_cls
    out["g_cls_change3"] = table["cls"] - (last_cls + group["cls"].shift(2).fillna(last_cls) + group["cls"].shift(3).fillna(last_cls)) / 3
    out["g_grp_change"] = (table["grp"] - last_grp).where((table["cls"].round() == last_cls.round()))
    out["g_cls_last_vs_field"] = last_cls - last_cls.groupby(table["race_id"]).transform("mean")
    out["g_moves_up_after_win"] = ((group["finish"].shift(1) == 1) & (out["g_cls_change"] > 0.2)).astype(float)
    # 4場の移動
    here, all_south = past_mean(table, ["horse_id", "venue"], "resid"), past_mean(table, ["horse_id"], "resid")
    out["g_venue_fit"] = here - all_south
    out["g_horse_resid"] = all_south
    last_venue = group["venue"].shift(1)
    out["g_moved"] = ((last_venue != table["venue"]) & last_venue.notna()).astype(float)
    trainer_day = table.groupby(["trainer_code", "venue"]).cumcount()
    out["g_home_share"] = trainer_day / (table.groupby("trainer_code").cumcount() + 5.0)
    out["g_home_vs_field"] = out["g_home_share"] - out["g_home_share"].groupby(table["race_id"]).transform("mean")
    # 転入
    runs_south = group.cumcount()
    out["g_south_runs"] = runs_south.clip(upper=10)
    out["g_first_south"] = ((runs_south == 0) & (table["f_runs_before"] > 0)).astype(float)
    out["g_first_from_jra"] = out["g_first_south"] * table["f_from_jra"].fillna(0)
    out["g_second_third"] = (runs_south.between(1, 2) & (table["f_runs_before"] > runs_south)).astype(float)
    trainer_first = table.assign(value=table["resid"].where(out["g_first_south"] == 1))
    out["g_trainer_first"] = past_mean(trainer_first, ["trainer_code"], "value") * out["g_first_south"]
    # 当日の傾向
    day = today(table)
    share, early = table["f_post_share"].fillna(0.5), table["f_early_rank_in_field"] / table.groupby("race_id")["horse_no"].transform("size")
    out["g_day_fav"] = day["d_fav"]
    out["g_day_post"] = np.where(share <= 0.4, day["d_inside"], np.where(share >= 0.6, day["d_outside"], 0.0))
    out["g_day_front"] = day["d_front"] * (0.5 - early.fillna(0.5))
    out["g_day_jockey"] = day["d_jockey"]
    # ナイター
    night = (table["post"] >= 17 * 60).astype(int)
    out["g_hour"] = (table["post"] - 17 * 60) / 60.0
    out["g_night_fit"] = past_mean(table.assign(night=night), ["horse_id", "night"], "resid") - all_south
    # 休み明け・連闘・騎手
    gap = table["f_interval_days"]
    out["g_rest"], out["g_quick"] = (gap >= 90).astype(float), (gap <= 8).astype(float)
    out["g_trainer_rest"] = past_mean(table.assign(value=table["resid"].where(gap >= 90)), ["trainer_code"], "value") * out["g_rest"]
    ride = past_mean(table, ["jockey_code"], "resid")
    out["g_jockey_resid"] = ride
    out["g_jockey_change"] = (ride - ride.groupby(table["horse_id"]).shift(1)).fillna(0.0) * (table["f_jockey_same_as_last"] == 0)
    return out[table["year"] >= 2019].reset_index(drop=True)


def main() -> None:
    common.lower_priority()
    table = build(base_rows())
    table.to_parquet(setup.DATA / "materials.parquet", index=False)
    print(table.describe().T[["count", "mean", "std", "min", "max"]].round(3).to_string())


if __name__ == "__main__":
    sys.exit(main())
