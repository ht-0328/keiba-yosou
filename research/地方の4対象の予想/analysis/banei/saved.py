"""4対象の合算（analysis/summary/）に渡す、買い目・予想できなかったレース・見送りの表を、決まった形で保存する部品。

data/bets-ばんえい-<期間>-K<分>.parquet … race_id・ticket・a・b・c・stake・kind・confidence・rank（軸の馬の買う時刻の人気）・odds（その組の払戻の見込み）
data/missing-….json … 予想できなかったレース → 理由。 data/skips-….json … 見送ったレース → 理由。
軸の馬 = その組の中で、勝つ確率がいちばん高い馬。
"""

from __future__ import annotations

import json

import pandas as pd

import runs  # noqa: F401
import base
import decision


def with_axis(bets: pd.DataFrame, horses: pd.DataFrame) -> pd.Series:
    """買い目ごとの、軸の馬の人気（単勝のオッズが無いレースは、締め切りの見込みの順）。"""
    info = horses[["race_id", "horse_no", "p"]].copy()
    price = horses["win"].where(horses["win"].notna(), 0.8 / horses["m"])
    info["rank"] = price.groupby(horses["race_id"]).rank(method="first")
    long = bets.reset_index(names="at").melt(id_vars=["at", "race_id"], value_vars=["a", "b", "c"], value_name="horse_no")
    long = long[long["horse_no"] > 0].astype({"horse_no": int}).merge(info.astype({"horse_no": int}), on=["race_id", "horse_no"])
    return long.sort_values("p").groupby("at")["rank"].last().astype(int)


def table(made: list[decision.Decision], horses: pd.DataFrame, whole: pd.DataFrame) -> pd.DataFrame:
    """決まった列の、買い目の表。"""
    bets = decision.bet_table(made)
    keys = ["race_id", "ticket", "a", "b", "c"]
    hats = whole[whole["race_id"].isin(set(bets["race_id"]))][[*keys, "odds_hat"]].astype({"a": int, "b": int, "c": int})
    bets = bets.merge(hats.rename(columns={"odds_hat": "odds"}), on=keys, how="left", validate="one_to_one")
    bets["rank"] = with_axis(bets, horses)
    bets = bets[[*keys, "stake", "kind", "confidence", "rank", "odds"]]
    if bets[["rank", "odds"]].isna().any().any():
        raise ValueError("人気か見込みの払戻が付かない買い目があります")
    return bets


def skipped(made: list[decision.Decision]) -> dict[str, str]:
    return {one.race_id: "・".join(one.reasons) for one in made if one.kind == decision.SKIP}


def save(period: str, minutes: int, made: list[decision.Decision], missing: dict[str, str], horses: pd.DataFrame, whole: pd.DataFrame) -> pd.DataFrame:
    bets, tail = table(made, horses, whole), f"{base.BANEI}-{period}-K{minutes}"
    bets.to_parquet(base.DATA / f"bets-{tail}.parquet", index=False)
    for name, reasons in (("missing", missing), ("skips", skipped(made))):
        (base.DATA / f"{name}-{tail}.json").write_text(json.dumps(dict(sorted(reasons.items())), ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    return bets
