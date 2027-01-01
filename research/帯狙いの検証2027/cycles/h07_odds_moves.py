"""入口 H07: 発走前の単勝オッズの動き（120分前 → 60分前 → 30分前 → 10分前）が、確定の単勝の市場に足して効くかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h07_odds_moves.py

前の期間で重みを決めて、後の期間（3か月ずつ）に当てる。発走前の単勝の市場に足した形（買う時刻に作れる形）も並べる。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H07-発走前の単勝の動き.md``。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.paths import CACHE, HORSES, LATE, OUT, REPORTS  # noqa: E402
from 帯狙いの検証2027.cycles.conditional_logit import ConditionalLogit  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval  # noqa: E402
from 帯狙いの検証2027.cycles.decision_loader import DecisionLoader  # noqa: E402
from 帯狙いの検証2027.cycles.horse_rows import horse_rows  # noqa: E402
from 帯狙いの検証2027.cycles.relearned_model_horses import RelearnedModelHorses  # noqa: E402

#: 発走の何分前の断面か（研究「的中実績の公開ルール」が取り出した表）。
_MINUTES = (120, 60, 30)
_SNAPSHOTS = REPORTS / "tmp" / "公開ルール"
_MORE_SNAPSHOTS = OUT / "cache" / "単勝の断面"
_TEST_STARTS = ("2026-01-01", "2026-04-01", "2026-07-01", "2026-10-01", "2027-01-01")
_RATIO_BOUNDS = (0.2, 5.0)
#: 重みを決めるのに要るレースの数（足りない区切りは当てない）。
_MIN_TRAIN_RACES = 300
_SPECS = {
    "確定の単勝だけ": ["確定"],
    "確定の単勝＋動き3つ": ["確定", "30→10", "60→30", "120→60"],
    "確定の単勝＋120分前から10分前の動き": ["確定", "120→10"],
    "確定の単勝＋1着の比": ["確定", "1着の比"],
    "確定の単勝＋1着の比＋動き3つ": ["確定", "1着の比", "30→10", "60→30", "120→60"],
    "発走前の単勝だけ": ["発走前"],
    "発走前の単勝＋動き3つ": ["発走前", "30→10", "60→30", "120→60"],
    "発走前の単勝＋1着の比": ["発走前", "1着の比"],
    "発走前の単勝＋1着の比＋動き3つ": ["発走前", "1着の比", "30→10", "60→30", "120→60"],
}


def main() -> None:
    horses = snapshot_horses()
    materials = {
        "確定": np.log(horses["q_final"].to_numpy()), "発走前": np.log(horses["q10"].to_numpy()),
        "30→10": np.log(horses["q10"] / horses["q30"]).to_numpy(), "60→30": np.log(horses["q30"] / horses["q60"]).to_numpy(),
        "120→60": np.log(horses["q60"] / horses["q120"]).to_numpy(), "120→10": np.log(horses["q10"] / horses["q120"]).to_numpy(),
        "1着の比": np.log(np.clip(horses["model_win"] / horses["market_win"], *_RATIO_BOUNDS).to_numpy()),
    }
    race, won, date = horses["race"].to_numpy(), horses["won"].to_numpy(), horses["date"].to_numpy()
    rows = []
    for name, names in _SPECS.items():
        features = np.column_stack([materials[item] for item in names])
        probability, fitted = np.full(len(horses), np.nan), []
        for first, last in zip(_TEST_STARTS[:-1], _TEST_STARTS[1:]):
            train, test = np.flatnonzero(date < np.datetime64(first)), np.flatnonzero((date >= np.datetime64(first)) & (date < np.datetime64(last)))
            if len(np.unique(race[train])) < _MIN_TRAIN_RACES or len(test) == 0:
                continue
            weights = ConditionalLogit().fit(features[train], won[train], race_starts(race[train]), start=np.eye(len(names))[0])
            probability[test] = ConditionalLogit.probability(features[test], weights, race_starts(race[test]))
            fitted.append(np.round(weights, 2).tolist())
        tested = np.isfinite(probability) & won
        gain = pd.Series(np.log(probability[tested]) - materials[names[0]][tested], index=race[tested]).groupby(level=0).mean()
        days = pd.Series(date[tested], index=race[tested]).groupby(level=0).first()
        row = day_mean_interval(gain.to_numpy(), days.to_numpy())
        rows.append({"材料": name, **{key: round(value, 5) if isinstance(value, float) else value for key, value in row.items()}, "決めた重み（最後の期間）": str(fitted[-1])})
    text = ["# H07 発走前の単勝の動き（前の期間で重みを決めて、後の期間に当てた。馬の単位）", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            f"断面のそろったレース: {horses['race'].nunique()}（{horses['date'].min():%Y-%m-%d}〜{horses['date'].max():%Y-%m-%d}）。「平均」は、勝ち馬に付けていた確率の対数の、最初の材料（確定の単勝か発走前の単勝）そのままとの差。", "",
            pd.DataFrame(rows).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H07-発走前の単勝の動き.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(text))


def snapshot_horses() -> pd.DataFrame:
    """発走 120・60・30分前の断面が全部の馬でそろったレースの馬の表（``horse_rows`` の列 ＋ race_id・q120・q60・q30。レースごとにまとまった並び）。"""
    folder = REPORTS / "発走前のオッズで学び直す"
    decision = DecisionLoader(RelearnedModelHorses(folder / "印の成績の予測", LATE, HORSES, folder), LATE, CACHE).load()
    horses = horse_rows(decision)
    horses["race_id"] = decision.combos.rids[horses["race"].to_numpy()].astype(str)
    for minutes in _MINUTES:
        horses = horses.merge(snapshot_share(minutes), on=["race_id", "no"], how="left")
    complete = horses.groupby("race")[[f"q{minutes}" for minutes in _MINUTES]].transform(lambda column: column.notna().all()).all(axis=1)
    return horses[complete].reset_index(drop=True)


def snapshot_share(minutes: int) -> pd.DataFrame:
    """発走の ``minutes`` 分前の単勝オッズの逆数を、レースで合計 1 にそろえた値（列 ``q<分>``）。

    前に取り出してあった断面（2026年9月まで）と、``tools/帯狙い/win_snapshots.py`` が取り出した断面の両方を読む（同じレースは後者を使う）。
    """
    files = [folder / f"pre{minutes}_win.parquet" for folder in (_SNAPSHOTS, _MORE_SNAPSHOTS)]
    frame = pd.concat([pd.read_parquet(file) for file in files if file.exists()], ignore_index=True)
    frame = frame[frame["odds"] > 0].drop_duplicates(["race_id", "combo"], keep="last")
    inverse = 1.0 / frame["odds"].astype(float)
    return pd.DataFrame({"race_id": frame["race_id"].astype(str).to_numpy(), "no": frame["combo"].astype(int).to_numpy(),
                         f"q{minutes}": (inverse / inverse.groupby(frame["race_id"]).transform("sum")).to_numpy()})


def race_starts(race: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.append(True, race[1:] != race[:-1]))


if __name__ == "__main__":
    main()
