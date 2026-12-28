"""有力候補が買った組の表（3期間）を、分析のために作る部品。1行 = 1点。買った額・払戻・見込みと、レースの条件の列を付ける。

読むのは有力候補の写しだけ（kept.use() のあとに使う）。買い目は、判断を作り直して保存済みのものと同じことを確かめてから使う。
水分・負担重量・クラスは、確定した記録の値（買う時刻の発表ではない）。オッズと人気は、買う時刻に見えていたもの。
"""

from __future__ import annotations

import pandas as pd

import runs
import backtest
import base
import decision
import evaluate_final as last
import money
import odds
import outsiders

KEYS = ["race_id", "ticket", "a", "b", "c"]
PERIODS = ("作る", "選ぶ", "最後")
GRADED = ("P", "Q", "R", "S")
LEVELS = {2.4: "C2", 3.0: "C1", 4.75: "B4", 5.5: "B3", 6.25: "B2", 7.0: "B1", 8.0: "A2", 9.0: "A1", 10.0: "オープン"}
CLASSES = ("2歳", "3歳", *LEVELS.values(), "重賞")


def main_tables(minutes: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """3期間の（馬の表, 混ぜた組の表のうち買う券種だけ）。"""
    tail = "" if minutes == last.MINUTES else f"-K{minutes}"
    kinds = [("ticket", "in", list(last.strategy.PLAN.tickets))]
    horses = pd.concat([pd.read_parquet(runs.DATA / f"main-mix{name}{tail}-horses.parquet") for name in ("", "-最後")], ignore_index=True)
    table = pd.concat([pd.read_parquet(runs.DATA / f"cand-main-mix{name}{tail}.parquet", filters=kinds) for name in ("", "-最後")], ignore_index=True)
    return horses, table


def class_of(races: pd.DataFrame) -> pd.Series:
    """クラスの名前。2歳・3歳だけのレースは年齢でまとめ、ほかは持ち点の級で分ける（級の文字が無い条件は「オープン」）。知らない持ち点があれば止まる。"""
    text = races["condition"].fillna("").str.normalize("NFKC").str.replace(r"\s+", "", regex=True)
    young, graded = text.str.extract(r"^([23]歳)(?!上|以上)", expand=False), races["grade"].str.strip().isin(GRADED)
    level = races["level"].astype("float64").round(2)          # 材料の表は float32 なので、丸め直さないと 2.4（C2）が同じ値にならない
    name = young.fillna(level.map(LEVELS))
    if (name.isna() & level.notna() & ~graded).any():
        raise ValueError(f"クラスの分からない持ち点があります: {sorted(level[name.isna() & level.notna() & ~graded].unique())}")
    return name.fillna("オープン").where(~graded, "重賞")


def race_table(horses: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """レースごとの条件。"""
    facts = pd.read_parquet(runs.DATA / "features-最後.parquet", columns=["race_id", "date", "load", "water", "heads", "level", "weather"], filters=[("date", ">=", pd.Timestamp("2024-01-01"))])
    out = facts.groupby("race_id").agg(水分=("water", "first"), 頭数=("heads", "first"), level=("level", "first"), 天候=("weather", "first"), 荷の平均=("load", "mean"), low=("load", "min"), high=("load", "max"))
    races = pd.read_parquet(base.DATA / "races.parquet")
    out = out.join(races[races["target"] == base.BANEI].set_index("race_id")[["date", "race_no", "grade", "condition", "name"]], how="inner")
    out["荷の差"], out["クラス"], out["曜日"] = out["high"] - out["low"], class_of(out), pd.to_datetime(out["date"]).dt.dayofweek
    out["格"] = out["grade"].str.strip().map({"E": "特別", "T": "準重賞", **{name: "重賞" for name in GRADED}}).fillna("一般")
    ages = pd.concat([odds.live(base.BANEI, period, minutes)[2] for period in ("作る＋選ぶ", "最後")]).set_index("race_id")["age"]
    out["断面の古さ"] = ages.reindex(out.index)
    return out.join(horses.groupby("race_id")["win"].agg(["min", "size"]).rename(columns={"min": "1番人気のオッズ", "size": "売っていた頭数"}))


def favourite_role(one: decision.Decision, favourite: int) -> str:
    """買ったレースでの、1番人気の馬の扱い。"""
    used = {number for _, *numbers, _ in one.bets for number in numbers if number}
    return "消にした" if one.marks.get(favourite) == "消" else "買い目に入れた" if favourite in used else "買い目に入れない"


def decided(horses: pd.DataFrame, table: pd.DataFrame, book: money.Book, minutes: int) -> dict[str, list[decision.Decision]]:
    """期間 → 買ったレースの判断。買い目が保存済みのものと同じでなければ止まる。"""
    out = {}
    for period in PERIODS:
        made = [one for one in backtest.decisions(period, horses, table, book)[0] if one.bets]
        saved = pd.read_parquet(base.DATA / f"bets-{base.BANEI}-{period}-K{minutes}.parquet")
        pd.testing.assert_frame_equal(saved[[*KEYS, "stake"]], decision.bet_table(made)[[*KEYS, "stake"]])
        out[period] = made
    return out


def bets(minutes: int) -> pd.DataFrame:
    """買った組の表。``back`` は 100 円あたりの払戻÷100、``odds`` は払戻の見込み、``p``・``ev`` は買う時刻の見込み、``余り`` は期待値÷買う線。返還は ``stake`` が 0。"""
    horses, table = main_tables(minutes)
    book = money.Book.read()
    made = decided(horses, table, book, minutes)
    kept_ones = pd.concat([pd.read_parquet(base.DATA / f"bets-{base.BANEI}-{period}-K{minutes}.parquet").assign(期間=period) for period in PERIODS], ignore_index=True)
    out = money.settle(kept_ones, book).merge(table[[*KEYS, "p", "ev"]].astype({"a": int, "b": int, "c": int}), on=KEYS, how="left", validate="one_to_one")
    out["back"], out["hit"] = out["payout"] / 100, out["paid"] > 0
    out["余り"] = out["ev"] / out["ticket"].map({ticket: line for ticket, (_, line, _) in last.strategy.PLAN.tickets.items()})
    favourite = horses.loc[horses.groupby("race_id")["win"].idxmin()].set_index("race_id")["horse_no"].astype(int)
    rank = horses.assign(人気=horses.groupby("race_id")["win"].rank(method="first")).set_index(["race_id", "horse_no"])["人気"]
    decisions = {one.race_id: one for some in made.values() for one in some}
    top = {race: next(number for number, mark in one.marks.items() if mark == "◎") for race, one in decisions.items()}
    info = pd.DataFrame({"1番人気の扱い": {race: favourite_role(one, favourite[race]) for race, one in decisions.items()}, "◎": top, "◎の人気": {race: rank[(race, number)] for race, number in top.items()},
                         "点数": {race: len(one.bets) for race, one in decisions.items()}, "券種の組": {race: "＋".join(dict.fromkeys(bet[0] for bet in one.bets)) for race, one in decisions.items()}})
    return outsiders.marked(out, horses).merge(race_table(horses, minutes).join(info, how="inner"), left_on="race_id", right_index=True, validate="many_to_one").sort_values(["date", "race_id"], kind="stable").reset_index(drop=True)


def per_race(table: pd.DataFrame) -> pd.DataFrame:
    """レースごとの、買った額・払戻・点数・当たったか（返還だけのレースは除く）。走った順。"""
    some = table[table["stake"] > 0]
    out = some.groupby("race_id", sort=False).agg(期間=("期間", "first"), date=("date", "first"), stake=("stake", "sum"), paid=("paid", "sum"), 点=("stake", "size"))
    return out.assign(hit=out["paid"] > 0, gain=out["paid"] - out["stake"]).sort_values("date", kind="stable")
