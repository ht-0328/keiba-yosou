"""買う時刻の表（前の研究の deck）と、そこから作った予想を、別のやり方で確かめる。最後の評価の期間は読まない。

    uv run python "research/地方の4対象の予想/analysis/audit/a06_deck_check.py"

1. オッズの照合: deck-K10 の単勝を、この研究が元ファイルから取り直した断面（raw-0B41.parquet）と、レースを無作為に選んで比べる。
2. 消えた馬: 断面では売っていたのに、表に無い・走っていない馬（買う時刻のあとの取消）。買う時刻には分からないので、表から落とすと小さな未来の情報になる。
3. 出来すぎの確かめ: 勝ち馬に付けた確率の対数の平均を、買う時刻の市場・確定の市場・予想で並べる。予想が確定の市場を大きく超えたら、答えが混ざった疑いがある。
出力は画面だけ（結果.md に写す）。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import base  # noqa: E402
import common  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import raw_odds  # noqa: E402

SAMPLE, SEED = 400, 1228


def share(odds: pd.Series, race: pd.Series) -> pd.Series:
    """オッズ → レースの中で合計 1 の割合。"""
    inverse = 1.0 / odds.where(odds > 0)
    return inverse / inverse.groupby(race).transform("sum")


def won_log(table: pd.DataFrame, column: str) -> pd.Series:
    """勝ち馬に付けた確率の対数（レースごと）。"""
    won = table[table["finish"] == 1].drop_duplicates("race_id").set_index("race_id")
    return np.log(won[column].clip(lower=1e-6))


def compare_odds(deck: pd.DataFrame) -> tuple[int, int, int, float]:
    """（比べたレース・比べた馬・違う馬・断面にあって表に無い馬の数）を返す。"""
    raw = pd.read_parquet(base.DATA / "raw-0B41.parquet", filters=[("which", "==", "K10")])
    both = np.intersect1d(raw["race_id"].unique(), deck["race_id"].unique())
    chosen = np.random.default_rng(SEED).choice(both, min(SAMPLE, len(both)), replace=False)
    raw = raw[raw["race_id"].isin(chosen)].reset_index(drop=True)
    win = raw_odds.parse_o1(raw["raw"])["win"]
    row, at = np.nonzero(np.isfinite(win))
    seen = pd.DataFrame({"race_id": raw["race_id"].to_numpy()[row], "horse_no": at + 1, "seen": win[row, at]})
    joined = seen.merge(deck[["race_id", "horse_no", "win"]], on=["race_id", "horse_no"], how="left")
    missing = int(joined["win"].isna().sum())
    known = joined.dropna(subset=["win"])
    return len(chosen), len(known), int((np.abs(known["win"] - known["seen"]) > 0.051).sum()), missing


def gone_after(deck: pd.DataFrame) -> pd.DataFrame:
    """対象ごとの、断面で売っていたのに走らなかった馬の数とレースの数。"""
    lost = deck[(deck["win"] > 0) & ~deck["ran"].astype(bool)]
    return pd.DataFrame({"馬": lost.groupby("target").size(), "レース": lost.groupby("target")["race_id"].nunique(), "全レース": deck.groupby("target")["race_id"].nunique()})


def main() -> None:
    common.lower_priority()
    races = pd.read_parquet(base.DATA / "races.parquet", columns=["race_id", "date", "target"])
    deck = pd.read_parquet(common.DATA / "deck-K10.parquet", columns=["race_id", "race_date", "horse_no", "win", "final_win", "ran", "finish"], filters=[("race_date", "<", base.FINAL_FROM)])
    deck = deck.merge(races[["race_id", "target"]], on="race_id")
    print("オッズの照合（レース・馬・違う馬・表に無い馬）:", compare_odds(deck))
    print(gone_after(deck).to_string())
    deck = deck[deck["ran"].astype(bool) & (deck["win"] > 0)].copy()
    deck["買う時刻の市場"], deck["確定の市場"] = share(deck["win"], deck["race_id"]), share(deck["final_win"], deck["race_id"])
    moved = pd.read_parquet(common.DATA / "transfer-K10-b5.parquet")
    deck = deck.merge(moved, on=["race_id", "horse_no"], how="inner")
    for name in ("p_now", "p_close"):
        deck[name] = deck[name] / deck.groupby("race_id")[name].transform("sum")
    columns = ["買う時刻の市場", "確定の市場", "p_now", "p_close"]
    for target, part in deck.groupby("target"):
        logs = pd.concat({name: won_log(part, name) for name in columns}, axis=1).dropna()
        gap = logs["p_close"] - logs["確定の市場"]
        print(target, len(logs), logs.mean().round(4).to_dict(), "予想−確定の市場 ÷ 標準誤差", round(gap.mean() / (gap.std() / len(gap) ** 0.5), 1))


if __name__ == "__main__":
    main()
