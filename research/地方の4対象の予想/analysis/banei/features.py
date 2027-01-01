"""ばんえい専用の材料（オッズを使わない。レースの前に分かるものだけ）を作る純粋な部品。

``build(出走の表, 走る馬の印)`` が、1行 = 1頭の表と、材料の組（組の名前 → 列の名前）を返す。

障害の通過順・一腰かどうか・途中の時計は、元データに無い（01-元データの有無.md）。代わりに、次の近似を使う。
- 止まった疑い: 走った馬の中で勝ち馬から大きく離された走（時計の差がレースの中央の差の 2 倍 かつ 25 秒以上）と、競走中止・失格。
- 障害と重さへの強さ: 重い荷（自分のこれまでの平均より重い）・乾いた馬場（水分の少ない日）での指数。
- 競り合いの強さ: 勝ち馬から 3 秒以内だった走のうち、勝ち切った割合。
過去の走の値は、その走より前の日の分だけ。当日の傾向は、発走の 45 分以上前に発走したレースの分だけ。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

GONE = (1, 2, 3)                      # 取消・発走除外・競走除外
WET = 2.0                             # 軽い馬場の境（水分 %）
STOP_SECONDS, CLOSE_SECONDS = 25.0, 3.0
#: 当日のレースの結果が使える、発走の時刻の差（分）。買い目を決めるのは発走の 10 分前なので、そのレースの発走から 35 分たっている。
#: 通知の記録で数えると、全馬の着順は、発走から 20 分では1度も届いておらず、25 分で約半分、30 分で全部届いていた（30 分は数が少ないので、余裕を見る）。
SEEN_AFTER = 45
RESULT = ["fin_ratio", "tdiff", "index", "logodds", "top3", "win", "gap", "stop", "surprise"]


def sum_before(values: pd.Series, keys: list[pd.Series]) -> pd.Series:
    """同じ ``keys`` の、これより前の行の合計（欠損値は 0 として足す。前の行が無ければ 0）。

    累計を1行ずらして取る。「累計 − 今回の値」にすると、今回の値を足してから引くので、丸めの誤差に今回の結果が残る。
    """
    total = values.fillna(0.0).groupby(keys, sort=False).cumsum()
    return total.groupby(keys, sort=False).shift(1).fillna(0.0)


def level_of(cond: pd.Series, kind: pd.Series, grade: pd.Series) -> pd.Series:
    """クラスの高さ（大きいほど上）。2歳・3歳だけの競走も、同じ物差しに置く（馬は年ごとに上がっていくので、昇級・降級は差で見る）。"""
    text = cond.fillna("").str.normalize("NFKC").str.replace(r"\s+", "", regex=True)
    letter = text.str.extract(r"(OP|オープン|A|B|C|D|新馬|未勝利)", expand=False)
    number = pd.to_numeric(text.str.extract(r"[ABCD](\d)", expand=False), errors="coerce").fillna(1)
    base = letter.map({"OP": 10.0, "オープン": 10.0, "A": 9.0, "B": 7.0, "C": 3.0, "D": 0.0, "新馬": 0.5, "未勝利": -1.0})
    step = letter.map({"A": 1.0, "B": 0.75, "C": 0.6, "D": 0.5}).fillna(0.0)
    return (base - step * (number - 1)).where(base.notna(), np.where(grade.fillna("").str.strip().isin(["P", "Q", "R", "S"]), 11.0, np.nan))


def group_of(cond: pd.Series) -> pd.Series:
    """同じクラスの中の組の番号（小さいほど持ち点の高い組）。"""
    text = cond.fillna("").str.normalize("NFKC").str.replace(r"\s+", "", regex=True).str.replace("－", "-").str.replace("−", "-")
    return pd.to_numeric(text.str.extract(r"-(\d+)", expand=False), errors="coerce")


def results(runs: pd.DataFrame, fit_until: str) -> pd.DataFrame:
    """1走ごとの結果の値。時計の物差し（水分・荷・クラス・季節と時計の関係）は ``fit_until`` より前の走だけで決める。"""
    out = runs.copy()
    out["heads"] = out.groupby("rid")["umaban"].transform("count")
    done = out["abnormal"].eq(0) & out["finish"].gt(0)
    out["place"] = np.where(done, out["finish"], out["heads"])
    out["fin_ratio"] = (out["place"] - 1) / (out["heads"] - 1).clip(lower=1)
    for name, last in (("win", 1), ("top2", 2), ("top3", 3)):
        out[name] = (done & out["finish"].le(last)).astype(float)
    out["time"] = out["time"].where(done)
    out["tdiff"] = (out["time"] - out.groupby("rid")["time"].transform("min")).clip(upper=120).fillna(120.0)
    middle = out.groupby("rid")["tdiff"].transform("median")
    out["stop"] = (~done | ((out["tdiff"] >= STOP_SECONDS) & (out["tdiff"] >= 2 * middle))).astype(float)
    out["close"] = (out["tdiff"] <= CLOSE_SECONDS).astype(float)
    out["close_win"] = out["close"] * out["win"]
    out["level"] = level_of(out["cond_name"], out["kind"], out["grade"])
    out["index"], out["day_speed"] = time_index(out, fit_until)
    share = 1 / out["win_odds"].where(out["win_odds"] > 0)
    out["share"] = share / share.groupby(out["rid"]).transform("sum")
    out["logodds"] = np.log(out["win_odds"].where(out["win_odds"] > 0))
    out["gap"] = (out["pop"] - out["place"]) / out["heads"]
    out["surprise"] = out["win"] - out["share"].fillna(0.0)
    absent = out["abnormal"].isin(GONE)          # 買う時刻には売っていたが走らなかった馬（競走除外）。その走を、馬の過去の成績に数えない
    out.loc[absent, [name for name in RESULT if name in out] + ["close", "close_win"]] = np.nan
    return out


def time_index(runs: pd.DataFrame, fit_until: str) -> tuple[pd.Series, pd.Series]:
    """走破時計の指数（大きいほど速い）: 水分・荷・クラス・月から見込んだ時計との差から、その日の全体の速さのずれを引いたもの。"""
    logt = np.log(runs["time"])
    level = runs["level"].fillna(3.0)
    water = runs["water"].fillna(2.0).clip(0, 8)
    month = runs["date"].dt.month
    x = np.column_stack([np.ones(len(runs)), water, np.sqrt(water), np.maximum(water - 1.5, 0), np.maximum(water - 3, 0), runs["load"] / 100, (runs["load"] / 100) ** 2,
                         water * runs["load"] / 100, level, runs["age"].clip(2, 8), *[month == at for at in range(2, 13)]]).astype(float)
    use = (logt.notna() & runs["load"].notna() & (runs["date"] < fit_until)).to_numpy()
    weight = np.linalg.lstsq(x[use], logt.to_numpy()[use], rcond=None)[0]
    rest = logt - x @ weight
    rest = rest.clip(-0.6, 0.8)
    day = rest.groupby(runs["date"])
    shift = day.transform("sum") / (day.transform("count") + 10)
    index = -(rest - shift)
    return index.fillna(-0.5), -shift


def history(runs: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """馬ごとの過去の走から作る材料（今回の走は入れない）。"""
    runs = runs.sort_values(["hid", "date", "race_no"], kind="stable").reset_index(drop=True)
    horse = runs.groupby("hid", sort=False)
    new: dict[str, pd.Series] = {}
    groups: dict[str, list[str]] = {}

    def put(group: str, name: str, values) -> None:
        new[name] = pd.Series(np.asarray(values, dtype=float), index=runs.index)
        groups.setdefault(group, []).append(name)

    def before(values: pd.Series) -> pd.Series:
        """その走より前の合計。"""
        return sum_before(values, [runs["hid"]])

    where = {"index": "時計の指数", "tdiff": "着順と着差", "fin_ratio": "着順と着差", "top3": "着順と着差", "win": "着順と着差", "logodds": "過去の人気", "gap": "過去の人気", "surprise": "過去の人気",
             "stop": "障害の近似"}
    for column in RESULT:
        shifted = horse[column].shift(1)
        for back in (1, 2, 3):
            put(where[column], f"{column}_l{back}", horse[column].shift(back))
        rolled = shifted.groupby(runs["hid"], sort=False)
        for window in (3, 5, 10):
            put(where[column], f"{column}_m{window}", rolled.rolling(window, min_periods=1).mean().reset_index(level=0, drop=True))
    shifted = horse["index"].shift(1).groupby(runs["hid"], sort=False)
    put("時計の指数", "index_max5", shifted.rolling(5, min_periods=1).max().reset_index(level=0, drop=True))
    put("時計の指数", "index_max10", shifted.rolling(10, min_periods=1).max().reset_index(level=0, drop=True))
    put("安定", "index_sd10", shifted.rolling(10, min_periods=3).std().reset_index(level=0, drop=True))
    put("安定", "fin_sd10", horse["fin_ratio"].shift(1).groupby(runs["hid"], sort=False).rolling(10, min_periods=3).std().reset_index(level=0, drop=True))
    put("安定", "index_trend", new["index_m3"] - new["index_m10"])
    starts = horse.cumcount()
    put("経験と実績", "starts", starts)
    many = starts.where(starts > 0)
    put("経験と実績", "career_win_rate", before(runs["win"]) / many)
    put("経験と実績", "career_top3_rate", before(runs["top3"]) / many)
    earned = np.where(runs["place"] == 1, runs["prize1"], np.where(runs["place"] == 2, runs["prize1"] * 0.36, np.where(runs["place"] == 3, runs["prize1"] * 0.2, 0)))
    put("経験と実績", "earned_per_start", before(pd.Series(earned, index=runs.index)) / many)
    # 休み明け・使い込み
    put("間隔", "days_since", (runs["date"] - horse["date"].shift(1)).dt.days)
    put("間隔", "days_since2", (horse["date"].shift(1) - horse["date"].shift(2)).dt.days)
    put("間隔", "days_since5", (runs["date"] - horse["date"].shift(5)).dt.days)
    # 荷・馬体重
    past_load = before(runs["load"]) / many
    put("荷と馬体重", "load", runs["load"])
    put("荷と馬体重", "bw", runs["bw"])
    put("荷と馬体重", "bw_change", runs["bw_change"])
    put("荷と馬体重", "load_per_bw", runs["load"] / runs["bw"])
    put("荷と馬体重", "bw_vs_m5", runs["bw"] - horse["bw"].shift(1).groupby(runs["hid"], sort=False).rolling(5, min_periods=1).mean().reset_index(level=0, drop=True))
    put("荷と馬体重", "load_change", runs["load"] - horse["load"].shift(1))
    put("荷と馬体重", "load_change2", horse["load"].shift(1) - horse["load"].shift(2))
    put("荷と馬体重", "load_vs_mean", runs["load"] - past_load)
    good_load = runs["load"].where(runs["top3"] == 1)
    best_load = good_load.groupby(runs["hid"], sort=False).cummax().groupby(runs["hid"], sort=False).shift(1).groupby(runs["hid"], sort=False).ffill()
    put("荷と馬体重", "load_vs_best", runs["load"] - best_load)
    # 障害・重さ・馬場の近似
    heavy = runs["load"] > past_load
    wet = runs["water"] >= WET
    put("障害の近似", "stop_rate", (before(runs["stop"]) + 0.6) / (starts + 5))
    put("障害の近似", "close_win_rate", (before(runs["close_win"]) + 1.0) / (before(runs["close"]) + 3.0))
    put("障害の近似", "close_rate", before(runs["close"]) / many)
    for name, mask in (("heavy", heavy), ("light", ~heavy)):
        put("障害の近似", f"index_{name}", before(runs["index"].where(mask)) / (before(mask.astype(float)) + 2))
        put("障害の近似", f"stop_{name}", (before(runs["stop"].where(mask)) + 0.6) / (before(mask.astype(float)) + 5))
    dry_stop = (before(runs["stop"].where(~wet)) + 0.6) / (before((~wet).astype(float)) + 5)
    wet_stop = (before(runs["stop"].where(wet)) + 0.6) / (before(wet.astype(float)) + 5)
    put("障害の近似", "stop_same_water", np.where(wet, wet_stop, dry_stop))
    # 馬場（水分）
    water = runs["water"].fillna(2.0)
    count = {"wet": before(wet.astype(float)), "dry": before((~wet).astype(float))}
    for name, mask in (("wet", wet), ("dry", ~wet)):
        for column in ("fin_ratio", "index", "surprise"):
            put("馬場の向き", f"{column}_{name}", before(runs[column].where(mask)) / count[name].where(count[name] > 0))
    put("馬場の向き", "n_same_water", np.where(wet, count["wet"], count["dry"]))
    for column in ("fin_ratio", "index"):
        same = np.where(wet, new[f"{column}_wet"], new[f"{column}_dry"])
        put("馬場の向き", f"{column}_same_water", same)
        put("馬場の向き", f"{column}_water_edge", np.where(wet, 1, -1) * (new[f"{column}_wet"] - new[f"{column}_dry"]))
    # 水分と着順の割合の傾き（馬ごとの1次の当てはめ。回数が少ないほど 0 に寄せる）
    centred, bad = water - 2.0, runs["fin_ratio"] - 0.5
    put("馬場の向き", "water_slope", -before(centred * bad) / (before(centred ** 2) + 20.0))
    put("馬場の向き", "water_fit", new["water_slope"] * centred)
    put("馬場の向き", "water", water)
    put("馬場の向き", "water_change", water - horse["water"].shift(1))
    # クラス
    put("クラス", "level", runs["level"])
    put("クラス", "level_change", runs["level"] - horse["level"].shift(1))
    put("クラス", "level_vs_m5", runs["level"] - horse["level"].shift(1).groupby(runs["hid"], sort=False).rolling(5, min_periods=1).mean().reset_index(level=0, drop=True))
    put("クラス", "prize_change", np.log(runs["prize1"].clip(lower=1)) - np.log(horse["prize1"].shift(1).clip(lower=1)))
    put("クラス", "prize_log", np.log(runs["prize1"].clip(lower=1)))
    put("クラス", "class_group", group_of(runs["cond_name"]))
    # 騎手と馬の組
    pair = runs.groupby(["hid", "jockey"], sort=False)
    met = pair.cumcount()
    put("騎手と馬の組", "pair_n", met)
    pair_keys = [runs["hid"], runs["jockey"]]
    put("騎手と馬の組", "pair_top3", (sum_before(runs["top3"], pair_keys).where(runs["top3"].notna()) + 0.33 * 3) / (met + 3))
    put("騎手と馬の組", "pair_surprise", sum_before(runs["surprise"], pair_keys).where(runs["surprise"].notna()) / (met + 5))
    put("騎手と馬の組", "jockey_changed", (runs["jockey"] != horse["jockey"].shift(1)).astype(float).where(starts > 0))
    return pd.concat([runs.drop(columns=[name for name in new if name in runs]), pd.DataFrame(new)], axis=1), groups


def people(runs: pd.DataFrame, person: str, group: str, groups: dict[str, list[str]]) -> pd.DataFrame:
    """騎手・調教師の、その日より前の成績（1年・60日・軽い馬場／重い馬場）。"""
    daily = runs.assign(n=1.0).groupby([person, "date"])[["n", "win", "top3", "surprise"]].sum().reset_index().sort_values([person, "date"])
    for days in (365, 60):
        rolled = daily.set_index("date").groupby(person)[["n", "win", "top3", "surprise"]].rolling(f"{days}D", closed="left").sum().reset_index()
        few = rolled["n"].fillna(0)
        part = pd.DataFrame({person: rolled[person], "date": rolled["date"], f"{person}_n{days}": few, f"{person}_win{days}": (rolled["win"].fillna(0) + 0.11 * 20) / (few + 20),
                             f"{person}_top3{days}": (rolled["top3"].fillna(0) + 0.33 * 20) / (few + 20), f"{person}_surprise{days}": rolled["surprise"].fillna(0) / (few + 30)})
        runs = runs.merge(part, on=[person, "date"], how="left")
        groups.setdefault(group, []).extend(part.columns[2:])
    return runs


def water_people(runs: pd.DataFrame, groups: dict[str, list[str]]) -> pd.DataFrame:
    """騎手の、今日と同じ側の馬場（軽い・重い）での、人気と比べた勝ち（その日より前の全部）。"""
    wet = (runs["water"].fillna(2.0) >= WET).astype(int)
    daily = runs.assign(wet=wet, n=1.0).groupby(["jockey", "wet", "date"])[["n", "surprise"]].sum().reset_index().sort_values(["jockey", "wet", "date"])
    person = [daily["jockey"], daily["wet"]]
    sums = pd.DataFrame({name: sum_before(daily[name], person) for name in ("n", "surprise")})
    daily["jockey_water_surprise"] = sums["surprise"] / (sums["n"] + 50)
    out = runs.assign(wet=wet).merge(daily[["jockey", "wet", "date", "jockey_water_surprise"]], on=["jockey", "wet", "date"], how="left").drop(columns=["wet"])
    groups["騎手"].append("jockey_water_surprise")
    return out


def rating(runs: pd.DataFrame, groups: dict[str, list[str]], step: float = 0.22, start: float = -0.6) -> pd.DataFrame:
    """相手の強さを入れた持ち点（着順の並びから、強い順に抜く形で少しずつ直す）。その日の始まりの持ち点を材料にする。"""
    order = runs.sort_values(["date", "race_no", "place"], kind="stable")
    horses, races = order["hid"].to_numpy(), order["rid"].to_numpy()
    points: dict[str, float] = {}
    counts: dict[str, int] = {}
    seen = np.empty(len(order))
    edges = np.flatnonzero(np.append(True, races[1:] != races[:-1]))
    for first, end in zip(edges, [*edges[1:], len(order)]):
        names = horses[first:end]
        value = np.array([points.get(name, start) for name in names])
        seen[first:end] = value
        strength, move = np.exp(value), np.zeros(end - first)
        for at in range(min(3, end - first - 1)):          # 1〜3着の並びだけで直す
            share = strength[at:] / strength[at:].sum()
            move[at:] -= share
            move[at] += 1.0
        for at, name in enumerate(names):
            tried = counts.get(name, 0)
            points[name] = value[at] + step * (1 + 2.0 / (1 + tried)) * move[at]
            counts[name] = tried + 1
    order["rating"] = seen
    groups["相手の強さと持ち点"] = ["rating", "rating_field", "rating_top"]
    order["rating_field"] = order.groupby("rid")["rating"].transform("mean")
    order["rating_top"] = order.groupby("rid")["rating"].transform("max")
    return order


def today(runs: pd.DataFrame, groups: dict[str, list[str]]) -> pd.DataFrame:
    """当日の、発走の 45 分以上前（``SEEN_AFTER``）に発走したレースの結果から: 馬場の速さ・内外・人気どおりか・騎手の当日の成績。"""
    minutes = runs["post"].str[:2].astype(int) * 60 + runs["post"].str[2:].astype(int)
    runs = runs.assign(minutes=minutes)
    logt = np.log(runs["time"])
    runs["raw_speed"] = -(logt - logt.groupby([runs["level"].fillna(3).round()]).transform("median"))
    top = runs["top3"].where(runs["top3"] == 1)
    runs["top_number"] = runs["umaban"] * top
    race = runs.groupby(["date", "rid", "minutes"], as_index=False).agg(top_number=("top_number", "mean"), number=("umaban", "mean"), fav=("share", "max"))
    first = runs[runs["pop"] == 1].groupby("rid")["surprise"].sum()
    race["bias"], race["favourite"] = race["top_number"] - race["number"], race["rid"].map(first).fillna(0.0)
    small = race[["date", "rid", "minutes"]].merge(race[["date", "minutes", "bias", "favourite"]].rename(columns={"minutes": "earlier"}), on="date")
    small = small[small["earlier"] <= small["minutes"] - SEEN_AFTER].groupby("rid").agg(day_n=("bias", "size"), day_bias=("bias", "mean"), day_favourite=("favourite", "sum"))
    out = runs.merge(small, left_on="rid", right_index=True, how="left")
    out["gate_x_bias"] = (out["umaban"] - (out["heads"] + 1) / 2) * out["day_bias"]
    ride = runs[["date", "jockey", "minutes", "surprise", "top3"]].rename(columns={"minutes": "earlier", "surprise": "s", "top3": "t"})
    ride = runs[["rid", "date", "jockey", "minutes"]].merge(ride, on=["date", "jockey"])
    ride = ride[ride["earlier"] <= ride["minutes"] - SEEN_AFTER].groupby(["rid", "jockey"], as_index=False).agg(jockey_day_n=("s", "size"), jockey_day_surprise=("s", "sum"), jockey_day_top3=("t", "sum"))
    out = out.merge(ride, on=["rid", "jockey"], how="left")
    groups["当日の傾向"] = ["day_n", "day_bias", "day_favourite", "gate_x_bias", "jockey_day_n", "jockey_day_surprise", "jockey_day_top3"]
    return out.drop(columns=["raw_speed", "top_number"])


RELATIVE = ["index_m3", "index_m5", "index_max5", "index_l1", "fin_ratio_m3", "fin_ratio_m5", "tdiff_m3", "logodds_m3", "logodds_l1", "load", "bw", "load_per_bw", "career_top3_rate", "stop_rate",
            "jockey_top3365", "jockey_surprise365", "trainer_top3365", "index_same_water", "water_fit", "load_change", "days_since", "age", "rating", "level_change", "earned_per_start", "index_heavy"]


def build(runs: pd.DataFrame, present: pd.Series | None = None, fit_until: str = "2019-01-01") -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """``runs`` は runs.confirmed の形。``present`` は、取消・除外の印があっても買う時刻には売っていた馬（真なら残す）。"""
    keep = ~runs["abnormal"].isin(GONE)
    table = results(runs[keep | present] if present is not None else runs[keep], fit_until)
    table, groups = history(table)
    table = people(table, "jockey", "騎手", groups)
    table = water_people(table, groups)
    table = people(table, "trainer", "調教師", groups)
    table = rating(table, groups)
    table = today(table, groups)
    table["month"] = table["date"].dt.month
    table["season"] = np.cos((table["date"].dt.dayofyear - 20) / 365.25 * 2 * np.pi)
    table["sex_code"] = pd.to_numeric(table["sex"], errors="coerce")
    table["kind_code"] = pd.to_numeric(table["kind"], errors="coerce")
    table["rule_code"] = pd.to_numeric(table["weight_rule"], errors="coerce")
    table["grade_code"] = table["grade"].fillna("").str.strip().map({"": 0, "E": 1, "T": 2, "R": 3, "Q": 4, "P": 5})
    table["gate_ratio"] = (table["umaban"] - 1) / (table["heads"] - 1).clip(lower=1)
    groups["季節と天候"] = ["month", "season", "weather"]
    groups["レースの条件"] = ["heads", "race_no", "kind_code", "rule_code", "grade_code"]
    groups["馬番"] = ["umaban", "gate_ratio"]
    groups["馬の年齢と性別"] = ["age", "sex_code"]
    race, extra = table.groupby("rid"), {}
    owner = {name: group for group, names in groups.items() for name in names}
    for column in RELATIVE:
        extra[f"{column}_rk"] = race[column].rank(pct=True)
        extra[f"{column}_df"] = table[column] - race[column].transform("mean")
        groups[owner[column]] += [f"{column}_rk", f"{column}_df"]
    table = pd.concat([table, pd.DataFrame(extra)], axis=1).sort_values(["date", "race_no", "umaban"], kind="stable").reset_index(drop=True)
    names = [name for some in groups.values() for name in some]
    assert len(names) == len(set(names)), "同じ材料が2つの組にある"
    table[names] = table[names].astype("float32")
    return table.rename(columns={"rid": "race_id", "umaban": "horse_no"}).assign(umaban=lambda t: t["horse_no"].astype("float32")), groups
