"""特徴量の表を作る（1行 = 1頭。オッズを使わない材料だけ。発走前に分かることだけ）。

    uv run python "research/地方の予想の作り直し/analysis/a01_features.py"

材料は事実表の写し（``common.FACTS``）だけ。元DB は開かない。

未来の情報を混ぜないための決まり:
- 馬・騎手・調教師の過去の成績は、そのレースの開催日より前のレースだけから作る（同じ日のほかのレースの結果は、当日の傾向の材料だけに使い、
  それも同じ競馬場の、2つ前までのレースだけ。直前のレースの結果は、買い目を決める時刻に届いていないことが多い）。
- スピード指数の基準（コースごとの平均と散らばり）は、そのレースの年より前の年だけから作る（2018 年までは、始めの数年をまとめて使う。
  2018 年までの行は、学習の材料の「過去走」にしかならない）。
- その日の馬場差（その日の時計の出方）は、過去走の指数にだけ使う（過去の開催日のものは、今日の時点で全部分かっている）。
- 出走取消（異常区分 1）の馬は、発売の前に抜けることが多いので、出走馬の顔ぶれから除く。発走除外・競走除外（2・3）の馬は、買い目を決める時刻には
  まだ出走馬なので残す（結果は「負け」。その馬を含む馬券は返還として別に数える）。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402

#: 過去走を何走ぶん見るか。
LAGS = 5
#: 基準を作るのに要る、前の年までの走破タイムの数。
PAR_MIN = 30
#: 始めの年（この年までは、前の年が足りないので、この年までをまとめて基準にする）。
WARMUP_UNTIL = 2018
#: 騎手・調教師の成績を見る期間（日）。
PERSON_DAYS = 365
#: 逃げ・先行と見る、最初のコーナーの位置（頭数に対する割合）の線。
FRONT_SHARE = 0.2
#: 当日の傾向に使うのは、このレース番号だけ前のレースまで（2 = 2つ前まで）。買い目を決めるのは発走の 10 分前で、直前のレースの発走から 20〜25 分しか
#: たっていないことが多い。通知の記録で数えると、直前のレースの結果は、発走から 20 分では1度も届いておらず、25 分でも半分より少なかった。
#: 届くかどうかがレースで変わる値を使うと、過去の確かめだけが「届いている」前提の良い材料で数えることになる。
KNOWN_BEFORE = 2

AREA = {"浦和": "南関東", "船橋": "南関東", "大井": "南関東", "川崎": "南関東", "小林": "南関東", "門別": "北海道", "北海道": "北海道",
        "盛岡": "岩手", "水沢": "岩手", "金沢": "石川", "名古屋": "東海", "笠松": "東海", "園田": "兵庫", "姫路": "兵庫", "西脇": "兵庫",
        "高知": "高知", "佐賀": "佐賀"}


def load(facts: Path = common.FACTS) -> pd.DataFrame:
    columns = ["race_id", "race_date", "month", "venue_code", "venue", "race_no", "track_code", "surface", "distance_m", "condition_code",
               "grade_code", "field_size", "frame_no", "horse_no", "horse_id", "sex", "age", "jockey_code", "trainer_code", "carried",
               "body_weight", "weight_change", "popularity", "win_odds", "abnormal", "ran", "finish", "finish_time", "time_diff",
               "corner4", "last3f", "first_corner_rank", "win_payout", "place_payout", "trainer_area", "class_order", "class_name",
               "affiliation", "blinker", "apprentice", "weight_type", "last3f_rank", "year", "sire", "damsire"]
    frame = pd.read_parquet(facts, columns=columns)
    frame = frame[frame["abnormal"] != "1"].copy()
    frame["date"] = pd.to_datetime(frame["race_date"])
    frame["ran"] = frame["ran"].astype(bool)
    frame["late_scratch"] = frame["abnormal"].isin(["2", "3"])
    frame = frame.sort_values(["horse_id", "date", "race_id"]).reset_index(drop=True)
    #: 顔ぶれの頭数（出走取消を除く）。
    frame["field"] = frame.groupby("race_id")["horse_no"].transform("size").astype("int16")
    return frame


def totals_before(yearly: pd.DataFrame) -> pd.DataFrame:
    """コースと年の表（古い年から順）の、その年より前の年の合計（走の数・タイム・タイムの2乗）。前の年が無ければ欠損値。

    累計から今年の分を引くと、小数の丸めの誤差に今年の時計が残るので、前の年までの累計をずらして使う。
    """
    return yearly.groupby("unit")[["n", "s", "ss"]].cumsum().groupby(yearly["unit"]).shift(1)


def speed_figures(frame: pd.DataFrame) -> pd.Series:
    """スピード指数: コース（競馬場・トラック・距離）の基準より、散らばり何個ぶん速く走ったか。その日の馬場差を引く。大きいほど速い。"""
    timed = frame["ran"] & frame["finish_time"].gt(0) & frame["finish"].notna()
    unit = frame["venue_code"] + "-" + frame["track_code"] + "-" + frame["distance_m"].astype(str)
    runs = frame.loc[timed, ["year", "finish_time"]].assign(unit=unit[timed])
    # 大きく遅れた馬（基準を引っぱる）を、コースの中央の 12% より遅い分で切る
    middle = runs.groupby("unit")["finish_time"].transform("median")
    runs = runs[(runs["finish_time"] - middle).abs() <= middle * 0.12]
    yearly = runs.groupby(["unit", "year"])["finish_time"].agg(n="size", s="sum", ss=lambda v: float((v * v).sum())).reset_index()
    yearly = yearly.sort_values(["unit", "year"])
    before = totals_before(yearly)
    warm = yearly[yearly["year"] <= WARMUP_UNTIL].groupby("unit")[["n", "s", "ss"]].sum()
    warm = warm.reindex(yearly["unit"]).to_numpy()
    use_warm = (yearly["year"] <= WARMUP_UNTIL).to_numpy()[:, None]
    stats = np.where(use_warm, warm, before.to_numpy())
    n, s, ss = stats[:, 0], stats[:, 1], stats[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.where(n >= PAR_MIN, s / n, np.nan)
        sd = np.where(n >= PAR_MIN, np.sqrt(np.maximum(ss / n - (s / n) ** 2, 1e-9)), np.nan)
    par = yearly[["unit", "year"]].assign(par_mean=mean, par_sd=sd)
    joined = pd.DataFrame({"unit": unit, "year": frame["year"]}).merge(par, on=["unit", "year"], how="left")
    raw = pd.Series(np.where(timed, (joined["par_mean"].to_numpy() - frame["finish_time"].to_numpy()) / joined["par_sd"].to_numpy(), np.nan), index=frame.index)
    raw = raw.clip(-6, 6)
    figure = raw.copy()
    day = [frame["race_date"], frame["venue_code"], frame["surface"]]
    for _ in range(2):
        shifted = [figure.groupby(frame["horse_id"]).shift(k) for k in range(1, 4)]
        prior = pd.concat(shifted, axis=1).mean(axis=1, skipna=True).where(pd.concat(shifted, axis=1).notna().sum(axis=1) >= 2)
        deviation = raw - prior
        deviation = deviation - deviation.median()
        counted = deviation.groupby(day).transform("count")
        variant = deviation.groupby(day).transform("median").where(counted >= 8, 0.0).fillna(0.0)
        figure = raw - variant
    return figure.astype("float32")


def lagged(frame: pd.DataFrame, column: str, lags: int = LAGS) -> np.ndarray:
    """同じ馬の、1走前〜``lags`` 走前の値（行 × 走）。出走しなかった行の値は欠損にしてあるので、そのまま穴になる。"""
    group = frame.groupby("horse_id", sort=False)[column]
    return np.column_stack([group.shift(k).to_numpy(dtype="float64") for k in range(1, lags + 1)])


def first_valid(values: np.ndarray) -> np.ndarray:
    """行ごとの、いちばん近い走の値（穴を飛ばす）。"""
    out = np.full(len(values), np.nan)
    for k in range(values.shape[1] - 1, -1, -1):
        out = np.where(np.isnan(values[:, k]), out, values[:, k])
    return out


def nan_stat(values: np.ndarray, how: str, top: int) -> np.ndarray:
    part = values[:, :top]
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return {"mean": np.nanmean, "max": np.nanmax, "min": np.nanmin, "std": np.nanstd}[how](part, axis=1)


def run_history(frame: pd.DataFrame, out: dict[str, np.ndarray]) -> None:
    """近走（指数・着順・着差・位置取り・人気）の材料。"""
    ran = frame["ran"]
    field = frame["field"].astype("float64")
    work = pd.DataFrame({"horse_id": frame["horse_id"]})
    work["fig"] = frame["fig"]
    work["finish_share"] = (frame["finish"] / field).where(ran)
    work["out_of_race"] = np.where(ran & frame["finish"].isna(), 1.0, np.where(ran, 0.0, np.nan))   # 競走中止・失格
    work["time_diff"] = frame["time_diff"].clip(lower=0, upper=6).where(ran)
    work["early_share"] = (frame["first_corner_rank"] / field).where(ran)
    work["corner4_share"] = (frame["corner4"] / field).where(ran)
    work["last3f_share"] = (frame["last3f_rank"] / field).where(ran)
    work["log_odds"] = np.log(frame["win_odds"].where(frame["win_odds"] > 0)).where(ran)
    work["pop_share"] = (frame["popularity"] / field).where(ran)
    work["class_order"] = frame["class_order"].where(frame["class_order"] < 99).where(ran)
    work["distance_m"] = frame["distance_m"].where(ran)
    work["carried"] = frame["carried"].where(ran)
    work["body_weight"] = frame["body_weight"].where(ran)
    work["field"] = field.where(ran)
    work["won"] = (frame["finish"] == 1).astype(float).where(ran)
    work["top3"] = (frame["finish"] <= 3).astype(float).where(ran)
    work["venue_no"] = frame["venue_code"].astype(float).where(ran)
    work["wet"] = (frame["condition_code"].isin(["3", "4"])).astype(float).where(ran)
    work["strength"] = frame["race_strength"].where(ran)
    work["day_no"] = (frame["date"] - pd.Timestamp("2000-01-01")).dt.days.astype(float).where(ran)
    work["jockey_no"] = pd.to_numeric(frame["jockey_code"], errors="coerce").where(ran)
    lag = {name: lagged(work, name) for name in work.columns if name != "horse_id"}

    fig = lag["fig"]
    out["fig_last"] = first_valid(fig)
    out["fig_mean3"] = nan_stat(fig, "mean", 3)
    out["fig_mean5"] = nan_stat(fig, "mean", 5)
    out["fig_best3"] = nan_stat(fig, "max", 3)
    out["fig_best5"] = nan_stat(fig, "max", 5)
    out["fig_worst3"] = nan_stat(fig, "min", 3)
    out["fig_std5"] = nan_stat(fig, "std", 5)
    out["fig_trend"] = fig[:, 0] - nan_stat(fig[:, 1:], "mean", 3)
    out["fig_count5"] = np.sum(~np.isnan(fig), axis=1).astype(float)
    out["fig_2nd"] = fig[:, 1]
    out["fig_3rd"] = fig[:, 2]
    out["finish_share_last"] = first_valid(lag["finish_share"])
    out["finish_share_mean3"] = nan_stat(lag["finish_share"], "mean", 3)
    out["finish_share_mean5"] = nan_stat(lag["finish_share"], "mean", 5)
    out["finish_share_best5"] = nan_stat(lag["finish_share"], "min", 5)
    out["wins_last5"] = np.nansum(lag["won"], axis=1)
    out["top3_last5"] = np.nansum(lag["top3"], axis=1)
    out["top3_last3"] = np.nansum(lag["top3"][:, :3], axis=1)
    out["out_of_race_last5"] = np.nansum(lag["out_of_race"], axis=1)
    out["time_diff_last"] = first_valid(lag["time_diff"])
    out["time_diff_mean3"] = nan_stat(lag["time_diff"], "mean", 3)
    out["time_diff_best5"] = nan_stat(lag["time_diff"], "min", 5)
    out["early_share_last"] = first_valid(lag["early_share"])
    out["early_share_mean3"] = nan_stat(lag["early_share"], "mean", 3)
    out["early_share_best5"] = nan_stat(lag["early_share"], "min", 5)
    out["corner4_share_mean3"] = nan_stat(lag["corner4_share"], "mean", 3)
    out["closing_gain_mean3"] = nan_stat(lag["corner4_share"] - lag["finish_share"], "mean", 3)   # 4コーナーから着順までに上げた分
    out["last3f_share_mean3"] = nan_stat(lag["last3f_share"], "mean", 3)
    out["last3f_share_best5"] = nan_stat(lag["last3f_share"], "min", 5)
    out["log_odds_last"] = first_valid(lag["log_odds"])
    out["log_odds_mean3"] = nan_stat(lag["log_odds"], "mean", 3)
    out["log_odds_min5"] = nan_stat(lag["log_odds"], "min", 5)
    out["pop_share_last"] = first_valid(lag["pop_share"])
    out["pop_share_mean3"] = nan_stat(lag["pop_share"], "mean", 3)
    out["beat_market_mean5"] = nan_stat(lag["pop_share"] - lag["finish_share"], "mean", 5)       # 人気より上の着順に来た分
    out["beat_market_last"] = first_valid(lag["pop_share"] - lag["finish_share"])
    out["class_last"] = first_valid(lag["class_order"])
    out["class_mean3"] = nan_stat(lag["class_order"], "mean", 3)
    out["class_max5"] = nan_stat(lag["class_order"], "max", 5)
    won_class = np.where(lag["won"] == 1, lag["class_order"], np.nan)
    placed_class = np.where(lag["top3"] == 1, lag["class_order"], np.nan)
    out["class_won_max5"] = nan_stat(won_class, "max", 5)
    out["class_placed_max5"] = nan_stat(placed_class, "max", 5)
    out["distance_last"] = first_valid(lag["distance_m"])
    out["distance_mean3"] = nan_stat(lag["distance_m"], "mean", 3)
    out["carried_last"] = first_valid(lag["carried"])
    out["body_weight_mean3"] = nan_stat(lag["body_weight"], "mean", 3)
    out["field_last"] = first_valid(lag["field"])
    out["strength_last"] = first_valid(lag["strength"])
    out["strength_mean3"] = nan_stat(lag["strength"], "mean", 3)
    out["fig_vs_strength_last"] = fig[:, 0] - lag["strength"][:, 0]
    out["wet_runs5"] = np.nansum(lag["wet"], axis=1)
    venue_now = frame["venue_code"].astype(float).to_numpy()[:, None]
    out["same_venue_runs5"] = np.nansum(lag["venue_no"] == venue_now, axis=1).astype(float)
    out["venue_last"] = first_valid(lag["venue_no"])
    day_now = (frame["date"] - pd.Timestamp("2000-01-01")).dt.days.to_numpy(dtype=float)
    out["interval_days"] = day_now - first_valid(lag["day_no"])
    out["interval_prev"] = lag["day_no"][:, 0] - lag["day_no"][:, 1]
    out["runs_in_90d"] = np.nansum((day_now[:, None] - lag["day_no"]) <= 90, axis=1).astype(float)
    jockey_now = pd.to_numeric(frame["jockey_code"], errors="coerce").to_numpy(dtype=float)
    out["jockey_same_as_last"] = (first_valid(lag["jockey_no"]) == jockey_now).astype(float)
    out["jockey_rides5"] = np.nansum(lag["jockey_no"] == jockey_now[:, None], axis=1).astype(float)
    # 指数の高かった走が、今回と近い条件か
    distance_now = frame["distance_m"].to_numpy(dtype=float)[:, None]
    near = np.abs(lag["distance_m"] - distance_now) <= 200
    out["fig_best5_near_distance"] = nan_stat(np.where(near, fig, np.nan), "max", 5)
    out["fig_best5_same_venue"] = nan_stat(np.where(lag["venue_no"] == venue_now, fig, np.nan), "max", 5)
    wet_now = frame["condition_code"].isin(["3", "4"]).to_numpy()[:, None]
    out["fig_best5_same_going"] = nan_stat(np.where((lag["wet"] == 1) == wet_now, fig, np.nan), "max", 5)


def career(frame: pd.DataFrame, out: dict[str, np.ndarray]) -> None:
    """通算の成績（今回より前）と、条件ごとの成績。"""
    ran = frame["ran"].astype(float)
    won = ((frame["finish"] == 1) & frame["ran"]).astype(float)
    top3 = ((frame["finish"] <= 3) & frame["ran"]).astype(float)

    def before(values: pd.Series, keys: list[pd.Series]) -> np.ndarray:
        total = values.groupby(keys, sort=False).cumsum()
        return (total - values).to_numpy()

    horse = [frame["horse_id"]]
    runs = before(ran, horse)
    out["runs_before"] = runs
    out["win_rate_career"] = np.where(runs > 0, before(won, horse) / np.maximum(runs, 1), np.nan)
    out["top3_rate_career"] = np.where(runs > 0, before(top3, horse) / np.maximum(runs, 1), np.nan)
    best = frame["fig"].groupby(frame["horse_id"], sort=False).cummax()
    out["fig_best_career"] = best.groupby(frame["horse_id"], sort=False).shift(1).to_numpy(dtype=float)
    first_day = frame.groupby("horse_id", sort=False)["date"].transform("min")
    out["days_since_debut"] = (frame["date"] - first_day).dt.days.to_numpy(dtype=float)
    for name, keys in (("venue", [frame["horse_id"], frame["venue_code"]]),
                       ("distance", [frame["horse_id"], frame["venue_code"], frame["distance_m"]]),
                       ("going", [frame["horse_id"], frame["condition_code"].isin(["3", "4"])]),
                       ("jockey", [frame["horse_id"], frame["jockey_code"]])):
        count = before(ran, keys)
        out[f"{name}_runs"] = count
        out[f"{name}_top3_rate"] = np.where(count > 0, before(top3, keys) / np.maximum(count, 1), np.nan)
        out[f"{name}_wins"] = before(won, keys)


def person_rates(frame: pd.DataFrame, key: str, prefix: str, out: dict[str, np.ndarray], extra: list[str] | None = None) -> None:
    """騎手・調教師の、直近 ``PERSON_DAYS`` 日の成績（その日より前）。``extra`` があれば、その列も合わせた組ごと（例: 競馬場ごと）。"""
    ran = frame["ran"]
    share = 1.0 / frame["win_odds"].where(frame["win_odds"] > 0)
    market = (share / share.groupby(frame["race_id"]).transform("sum")).where(ran)
    keys = [key, *(extra or [])]
    daily = pd.DataFrame({**{name: frame[name] for name in keys}, "date": frame["date"], "runs": ran.astype(float),
                          "wins": ((frame["finish"] == 1) & ran).astype(float), "top3": ((frame["finish"] <= 3) & ran).astype(float),
                          "expected": market.fillna(0.0)})
    daily = daily.groupby([*keys, "date"], sort=True)[["runs", "wins", "top3", "expected"]].sum().reset_index()
    rolled = (daily.set_index("date").groupby(keys, sort=False)[["runs", "wins", "top3", "expected"]]
              .rolling(f"{PERSON_DAYS}D", closed="left").sum().reset_index())
    merged = frame[[*keys, "date"]].merge(rolled, on=[*keys, "date"], how="left")
    runs = merged["runs"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[f"{prefix}_runs"] = np.nan_to_num(runs)
        out[f"{prefix}_win_rate"] = np.where(runs >= 10, merged["wins"] / runs, np.nan)
        out[f"{prefix}_top3_rate"] = np.where(runs >= 10, merged["top3"] / runs, np.nan)
        if not extra:
            out[f"{prefix}_beat_market"] = np.where(runs >= 30, (merged["wins"] - merged["expected"]) / runs, np.nan)


def race_context(frame: pd.DataFrame, out: dict[str, np.ndarray]) -> None:
    """レースの条件と、その馬の今回の条件（近走との違い）。"""
    out["field"] = frame["field"].to_numpy(dtype=float)
    out["distance_m"] = frame["distance_m"].to_numpy(dtype=float)
    out["class_order"] = frame["class_order"].where(frame["class_order"] < 99).to_numpy(dtype=float)
    out["month"] = frame["month"].to_numpy(dtype=float)
    out["race_no"] = frame["race_no"].to_numpy(dtype=float)
    out["condition_no"] = pd.to_numeric(frame["condition_code"], errors="coerce").to_numpy(dtype=float)
    out["is_turf"] = (frame["surface"] == "芝").to_numpy(dtype=float)
    out["frame_no"] = frame["frame_no"].to_numpy(dtype=float)
    out["post_share"] = (frame["horse_no"] / frame["field"]).to_numpy(dtype=float)
    out["age"] = frame["age"].to_numpy(dtype=float)
    out["is_female"] = (frame["sex"] == "牝").to_numpy(dtype=float)
    out["is_gelding"] = (frame["sex"] == "セ").to_numpy(dtype=float)
    out["carried"] = frame["carried"].to_numpy(dtype=float)
    out["body_weight"] = frame["body_weight"].to_numpy(dtype=float)
    out["weight_change"] = frame["weight_change"].to_numpy(dtype=float)
    out["blinker"] = (frame["blinker"] == "あり").to_numpy(dtype=float)
    out["apprentice"] = (frame["apprentice"] == "減量あり").to_numpy(dtype=float)
    out["is_graded"] = (frame["grade_code"].fillna("").str.strip() != "").to_numpy(dtype=float)
    venue_area = frame["venue"].map(AREA)
    trainer_area = frame["trainer_area"].map(AREA)
    out["visitor"] = np.where(trainer_area.isna(), np.nan, (trainer_area != venue_area).astype(float))
    out["from_jra"] = frame["affiliation"].isin(["美浦", "栗東"]).to_numpy(dtype=float)
    out["carried_change"] = out["carried"] - out["carried_last"]
    out["carried_vs_field"] = out["carried"] - frame.groupby("race_id")["carried"].transform("mean").to_numpy(dtype=float)
    out["body_weight_vs_usual"] = out["body_weight"] - out["body_weight_mean3"]
    out["distance_change"] = out["distance_m"] - out["distance_last"]
    out["distance_vs_usual"] = out["distance_m"] - out["distance_mean3"]
    out["class_change"] = out["class_order"] - out["class_last"]
    out["class_vs_won"] = out["class_order"] - out["class_won_max5"]
    out["class_vs_placed"] = out["class_order"] - out["class_placed_max5"]
    out["venue_changed"] = np.where(np.isnan(out["venue_last"]), np.nan, (out["venue_last"] != frame["venue_code"].astype(float).to_numpy()).astype(float))
    out["field_change"] = out["field"] - out["field_last"]


def pace(frame: pd.DataFrame, out: dict[str, np.ndarray]) -> None:
    """展開: 前に行く馬の数と、その中でのこの馬の位置。"""
    early = pd.Series(out["early_share_mean3"], index=frame.index)
    race = frame["race_id"]
    front = (early <= FRONT_SHARE).astype(float)
    out["front_runners"] = front.groupby(race).transform("sum").to_numpy()
    out["front_share_of_field"] = out["front_runners"] / out["field"]
    out["early_rank_in_field"] = early.groupby(race).rank(method="min").to_numpy(dtype=float)
    out["early_known_share"] = (early.notna().astype(float).groupby(race).transform("mean")).to_numpy()
    best = early.groupby(race).transform("min")
    second = early.where(early > best).groupby(race).transform("min")
    out["lone_leader_gap"] = np.where(early == best, (second - best).to_numpy(), np.nan)   # いちばん前に行く馬と、次の馬との差
    out["inside_and_fast"] = (1 - out["post_share"]) * (1 - np.nan_to_num(out["early_share_mean3"], nan=0.5))


def known_total(values: pd.DataFrame) -> pd.DataFrame:
    """行が開催日と競馬場、列がレース番号（1 から欠けなく並ぶ）の表から、``KNOWN_BEFORE`` つ前のレースまでの合計。無い値は足さない。

    累計をずらして取る。「累計 − 後ろのレースの値」にすると、小数の丸めの誤差に、後ろのレースの結果が残る。
    """
    return values.fillna(0.0).cumsum(axis=1).shift(KNOWN_BEFORE, axis=1).fillna(0.0)


def day_bias(frame: pd.DataFrame, out: dict[str, np.ndarray]) -> None:
    """当日の傾向: 同じ日・同じ競馬場の、2つ前（``KNOWN_BEFORE``）までのレースの勝ち馬の位置取りと枠（そのレースが無ければ欠損）。

    4コーナーの位置の無い勝ち馬（当日の速報で、着順だけが先に届いたレース）は、位置取りの平均に数えない。
    """
    field = frame["field"].astype(float)
    winners = frame[(frame["finish"] == 1) & frame["ran"]].assign(
        w_corner=lambda t: t["corner4"] / field[t.index], w_post=lambda t: t["horse_no"] / field[t.index])
    day, keys = ["race_date", "venue_code"], ["race_date", "venue_code", "race_no"]
    races = winners.groupby(keys, sort=True)[["w_corner", "w_post"]].mean().reset_index()
    numbers = pd.RangeIndex(1, int(frame["race_no"].max()) + 1, name="race_no")
    wide = {name: races.pivot(index=day, columns="race_no", values=name).astype(float).reindex(columns=numbers) for name in ("w_corner", "w_post")}
    counts = {name: known_total(values.notna().astype(float)) for name, values in wide.items()}
    before = pd.DataFrame({name: (known_total(values) / counts[name].where(counts[name] > 0)).stack() for name, values in wide.items()})
    before["races"] = counts["w_post"].stack()          # 勝ち馬には必ず馬番があるので、結果の届いたレースの数になる
    found = frame[keys].merge(races[keys].merge(before.reset_index(), on=keys, how="left"), on=keys, how="left")
    out["today_winner_corner4"] = found["w_corner"].to_numpy(dtype=float)
    out["today_winner_post"] = found["w_post"].to_numpy(dtype=float)
    out["today_races_before"] = found["races"].to_numpy(dtype=float)
    out["today_front_fit"] = (0.5 - out["today_winner_corner4"]) * (0.5 - np.nan_to_num(out["early_share_mean3"], nan=0.5))
    out["today_post_fit"] = (0.5 - out["today_winner_post"]) * (0.5 - out["post_share"])


def course_bias(frame: pd.DataFrame, out: dict[str, np.ndarray]) -> None:
    """コース（競馬場・距離）の、枠の内外ごとの勝ちやすさ（その日より前）。"""
    third = np.minimum((frame["horse_no"] - 1) * 3 // frame["field"].clip(lower=1), 2).astype("int8")
    won = ((frame["finish"] == 1) & frame["ran"]).astype(float)
    daily = pd.DataFrame({"venue_code": frame["venue_code"], "distance_m": frame["distance_m"], "third": third, "date": frame["date"],
                          "runs": frame["ran"].astype(float), "wins": won, "expected": (1.0 / frame["field"]).where(frame["ran"], 0.0)})
    daily = daily.groupby(["venue_code", "distance_m", "third", "date"], sort=True)[["runs", "wins", "expected"]].sum().reset_index()
    group = daily.groupby(["venue_code", "distance_m", "third"], sort=False)
    for name in ("runs", "wins", "expected"):
        daily[f"{name}_before"] = group[name].cumsum() - daily[name]
    merged = pd.DataFrame({"venue_code": frame["venue_code"], "distance_m": frame["distance_m"], "third": third, "date": frame["date"]}).merge(
        daily[["venue_code", "distance_m", "third", "date", "runs_before", "wins_before", "expected_before"]],
        on=["venue_code", "distance_m", "third", "date"], how="left")
    runs = merged["runs_before"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["post_bias"] = np.where(runs >= 200, merged["wins_before"] / np.maximum(merged["expected_before"], 1e-9), np.nan)


def relative(frame: pd.DataFrame, out: dict[str, np.ndarray], names: list[str]) -> None:
    """レースの中での位置（平均との差を散らばりで割った値と、順位）。"""
    race = frame["race_id"]
    for name in names:
        values = pd.Series(out[name], index=frame.index)
        group = values.groupby(race)
        mean, sd = group.transform("mean"), group.transform("std")
        out[f"{name}_z"] = ((values - mean) / sd.where(sd > 1e-9)).to_numpy(dtype=float)
        out[f"{name}_rank"] = group.rank(method="min", ascending=False).to_numpy(dtype=float)
        out[f"{name}_gap_top"] = (values - group.transform("max")).to_numpy(dtype=float)


def build(facts: Path = common.FACTS) -> pd.DataFrame:
    """事実表（1行 = 1頭の出走）から、特徴量の表を作って返す。"""
    started = time.perf_counter()
    frame = load(facts)
    print(f"読み込み {len(frame):,} 行（{time.perf_counter() - started:.0f} 秒）", flush=True)
    frame["fig"] = speed_figures(frame)
    print(f"指数 {frame['fig'].notna().mean():.3f}（{time.perf_counter() - started:.0f} 秒）", flush=True)
    out: dict[str, np.ndarray] = {}
    # 相手の強さ（そのレースの出走馬の、それまでの指数の平均）を先に作って、過去走の材料にする
    prior = lagged(frame.assign(fig=frame["fig"]), "fig", 3)
    frame["prior_fig"] = nan_stat(prior, "mean", 3)
    frame["race_strength"] = frame.groupby("race_id")["prior_fig"].transform("mean").astype("float32")
    run_history(frame, out)
    career(frame, out)
    print(f"近走と通算（{time.perf_counter() - started:.0f} 秒）", flush=True)
    person_rates(frame, "jockey_code", "jockey", out)
    person_rates(frame, "trainer_code", "trainer", out)
    person_rates(frame, "jockey_code", "jockey_venue", out, ["venue_code"])
    person_rates(frame, "trainer_code", "trainer_venue", out, ["venue_code"])
    person_rates(frame, "jockey_code", "combo", out, ["trainer_code"])
    person_rates(frame, "sire", "sire", out)
    print(f"騎手と調教師（{time.perf_counter() - started:.0f} 秒）", flush=True)
    # 乗り替わりで騎手の格が上がったか（前走の騎手の勝率は、前走の時点のもの）
    rate = pd.Series(out["jockey_win_rate"], index=frame.index).where(frame["ran"])
    out["jockey_upgrade"] = out["jockey_win_rate"] - rate.groupby(frame["horse_id"], sort=False).shift(1).to_numpy(dtype=float)
    race_context(frame, out)
    pace(frame, out)
    day_bias(frame, out)
    course_bias(frame, out)
    relative(frame, out, ["fig_last", "fig_mean3", "fig_best5", "fig_best_career", "fig_best5_near_distance", "log_odds_mean3", "finish_share_mean5",
                          "top3_rate_career", "jockey_win_rate", "trainer_win_rate", "class_won_max5", "time_diff_mean3", "beat_market_mean5",
                          "strength_mean3", "last3f_share_mean3", "body_weight", "carried", "interval_days", "runs_before"])
    out["known_fig_share"] = pd.Series(np.isfinite(out["fig_mean3"]).astype(float), index=frame.index).groupby(frame["race_id"]).transform("mean").to_numpy()
    features = pd.DataFrame({name: np.asarray(values, dtype="float32") for name, values in out.items()}, index=frame.index)
    features = features.replace([np.inf, -np.inf], np.nan)
    keys = frame[["race_id", "race_date", "year", "venue_code", "venue", "horse_no", "frame_no", "horse_id", "jockey_code", "trainer_code", "class_name",
                  "surface", "ran", "late_scratch", "finish", "win_odds", "popularity", "win_payout", "place_payout", "fig"]].copy()
    keys["venue_cat"] = frame["venue_code"].astype("category")
    table = pd.concat([keys, features.add_prefix("f_")], axis=1).sort_values(["race_date", "race_id", "horse_no"]).reset_index(drop=True)
    print(f"特徴量 {features.shape[1]} 個・{len(table):,} 行（{time.perf_counter() - started:.0f} 秒）", flush=True)
    return table


def main() -> None:
    common.lower_priority()
    table = build(common.FACTS)
    table.to_parquet(common.FEATURES, index=False)
    print(f"書きました: {common.FEATURES}", flush=True)


if __name__ == "__main__":
    main()
