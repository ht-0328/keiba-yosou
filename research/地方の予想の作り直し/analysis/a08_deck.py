"""買い目を決める時刻の表（1行 = その時刻にオッズのあった1頭）を作る。

    uv run python "research/地方の予想の作り直し/analysis/a08_deck.py" 12      # 発走の何分前の断面か（省くと 12）

- 元は a05 の断面の表。顔ぶれは「その断面にオッズのあった馬」全部（あとで取消・除外になった馬も入る。その馬の馬券は返還）。
- 付けるもの: その時刻の市場の材料（m_*）、オッズを使わない能力の予想（a03 の出力。a_*。使う種類は data/ability-use.json）、レースの条件、答え（着順・確定オッズ・払戻）。
- m_* と a_* は、その時刻までに分かることだけで作る。答えの列（finish・final_odds・win_payout など）は材料に使わない。
出力は data/deck-K<K>.parquet。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402

CONTEXT = ["f_distance_m", "f_class_order", "f_month", "f_race_no", "f_condition_no", "f_is_turf", "f_is_graded", "f_age", "f_runs_before", "f_known_fig_share",
           "f_fig_mean3_z", "f_fig_best5_z", "f_log_odds_mean3", "f_log_odds_mean3_z", "f_beat_market_mean5", "f_jockey_win_rate", "f_jockey_beat_market",
           "f_trainer_win_rate", "f_trainer_beat_market", "f_interval_days", "f_visitor", "f_from_jra", "f_class_change", "f_jockey_upgrade", "f_front_runners",
           "f_early_rank_in_field", "f_post_share", "f_weight_change", "f_body_weight"]


def race_sum(frame: pd.DataFrame, name: str) -> pd.Series:
    return frame.groupby("race_key")[name].transform("sum")


def market_columns(deck: pd.DataFrame) -> pd.DataFrame:
    """その時刻の市場の材料。"""
    inverse = 1.0 / deck["win"]
    deck["m_book"] = inverse.groupby(deck["race_key"]).transform("sum")
    deck["m_prob"] = inverse / deck["m_book"]
    deck["m_log_prob"] = np.log(deck["m_prob"])
    deck["m_log_odds"] = np.log(deck["win"])
    deck["m_rank"] = deck.groupby("race_key")["win"].rank(method="first")
    deck["m_field"] = deck.groupby("race_key")["horse_no"].transform("size")
    deck["m_rank_share"] = (deck["m_rank"] - 1) / (deck["m_field"] - 1).clip(lower=1)
    deck["m_log_place_low"] = np.log(deck["plo"].where(deck["plo"] > 0))
    deck["m_log_place_high"] = np.log(deck["phi"].where(deck["phi"] > 0))
    deck["m_place_width"] = deck["m_log_place_high"] - deck["m_log_place_low"]
    # 複勝が単勝のわりに売れているか（複勝の下限の逆数を、レースの中の割合にして、単勝の割合と比べる）
    place_inverse = 1.0 / deck["plo"].where(deck["plo"] > 0)
    place_share = place_inverse / place_inverse.groupby(deck["race_key"]).transform("sum")
    deck["m_place_vs_win"] = np.log(place_share / deck["m_prob"])
    for back in (5, 10, 20, 45):
        deck[f"m_move{back}"] = np.log(deck["win"] / deck[f"win_b{back}"].where(deck[f"win_b{back}"] > 0))
    deck["m_move_first"] = np.log(deck["win"] / deck["win_first"].where(deck["win_first"] > 0))
    deck["m_top1"] = deck.groupby("race_key")["m_prob"].transform("max")
    deck["m_top3"] = deck["m_prob"].where(deck["m_rank"] <= 3, 0.0).groupby(deck["race_key"]).transform("sum")
    deck["m_entropy"] = (-(deck["m_prob"] * deck["m_log_prob"])).groupby(deck["race_key"]).transform("sum")
    deck["m_gap_top"] = deck["m_log_prob"] - np.log(deck["m_top1"])
    deck["m_age"] = deck["age"].clip(upper=120)
    deck["m_snaps"] = deck["snaps"]
    return deck


BASE = ["race_id", "race_date", "year", "venue_code", "venue", "horse_no", "frame_no", "class_name", "surface", "ran", "late_scratch", "finish", "win_odds", "popularity",
        "win_payout", "place_payout", "venue_cat"]
RACE_COLUMNS = ["race_date", "year", "venue_code", "venue", "venue_cat", "class_name", "surface"]


def build(snap: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """断面の表（a05）と、特徴量の表（BASE と CONTEXT の列に、能力の予想 a_* を付けたもの）から、買う時刻の表を作る。"""
    snap = snap[snap["win"] > 0].copy()
    features = features.copy()
    features["race_key"] = features["race_id"].str[:10] + features["race_id"].str[14:16]
    ids = features.drop_duplicates("race_key")[["race_key", "race_id", *RACE_COLUMNS]]
    deck = snap.drop(columns=["k", "ref", "at", "t_first"]).merge(ids, on="race_key", how="inner")
    deck = deck.merge(features.drop(columns=["race_key", *RACE_COLUMNS]), on=["race_id", "horse_no"], how="left")
    deck["known"] = deck["ran"].notna()          # 特徴量の表にいる馬（断面のあとに出走取消になった馬は False）
    deck["ran"] = deck["ran"].fillna(False).astype(bool)
    deck["late_scratch"] = deck["late_scratch"].fillna(False).astype(bool)
    deck = market_columns(deck)
    # 能力の予想を、レースの中の相対の値にする（平均との差・順位・市場の確率との差）
    for name in [name for name in deck.columns if name.startswith("a_")]:
        centered = deck[name] - deck.groupby("race_key")[name].transform("mean")
        deck[f"{name}_c"] = centered
        deck[f"{name}_rank"] = deck.groupby("race_key")[name].rank(ascending=False, method="first")
    if "a_lgb_win" in deck.columns:
        share = deck["a_lgb_win"] / race_sum(deck, "a_lgb_win")
        deck["a_win_share"] = share
        deck["a_vs_market"] = np.log(share.clip(lower=1e-6) / deck["m_prob"])
    deck["won"] = ((deck["finish"] == 1) & deck["ran"]).astype("int8")
    deck["top2"] = ((deck["finish"] <= 2) & deck["ran"]).astype("int8")
    deck["top3"] = ((deck["finish"] <= 3) & deck["ran"]).astype("int8")
    deck["final_odds"] = deck["win_odds"].where(deck["win_odds"] > 0, deck["final_win"])
    deck["drift"] = np.log(deck["final_odds"] / deck["win"])
    deck["race_date"] = deck["race_date"].astype(str).str[:10]
    return deck.sort_values(["race_date", "race_id", "horse_no"]).reset_index(drop=True)


def abilities() -> list[str]:
    """2段目に入れる能力の予想の種類。data/ability-use.json があればその並び、無ければ、できている予想を全部。"""
    chosen = common.DATA / "ability-use.json"
    if chosen.exists():
        return list(json.loads(chosen.read_text(encoding="utf-8")))
    return sorted(path.stem.split("-", 1)[1] for path in common.DATA.glob("ability-*.parquet") if path.stem != "ability-use")


def main() -> None:
    common.lower_priority()
    offset = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    snap = pd.read_parquet(common.DATA / f"snap-K{offset}.parquet")
    names = pd.read_parquet(common.FEATURES).columns
    features = pd.read_parquet(common.FEATURES, columns=BASE + [name for name in CONTEXT if name in names], filters=[("year", ">=", 2024)])
    for family in abilities():
        features = features.merge(pd.read_parquet(common.DATA / f"ability-{family}.parquet").rename(columns={"score": f"a_{family}"}), on=["race_id", "horse_no"], how="left")
    deck = build(snap, features)
    deck.to_parquet(common.DATA / f"deck-K{offset}.parquet", index=False)
    races = deck.drop_duplicates("race_id")
    print(f"K={offset}: {len(deck):,} 頭・{len(races):,} レース・{races['race_date'].min()}〜{races['race_date'].max()}")
    print(f"特徴量の表にいない馬 {(~deck['known']).mean():.4f}・出走しなかった馬 {(~deck['ran']).mean():.4f}・確定オッズの無い出走馬 {(deck['ran'] & deck['final_odds'].isna()).mean():.4f}")
    print(f"|log(確定÷そのとき)| の平均 {deck['drift'].abs().mean():.3f}・a_ の列 {[name for name in deck.columns if name.startswith('a_')]}")


if __name__ == "__main__":
    main()
