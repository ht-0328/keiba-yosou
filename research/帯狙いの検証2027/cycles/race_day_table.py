"""研究「既存モデルの改善」の学習用の表から、馬の単位の表（確定の単勝の市場と着順）を作る。元DB は読まない。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

#: 学習用の表の置き場（``reports/既存モデルの改善`` からの道）。
TABLE = Path("tables") / "ascore_race_day"


def race_day_horses(folder: Path) -> pd.DataFrame:
    """列: race_id・date・no・won（1着か）・final_odds（確定の単勝オッズ）・q_final（その逆数をレースで合計 1 にそろえた値）。行の順は学習用の表のまま。

    確定の単勝オッズの無い馬（取消など）は q_final が NaN。``row`` は学習用の表の行の番号（特徴量の表と合わせるのに使う）。
    """
    ids = pd.read_pickle(folder / TABLE / "ids.pkl")
    evaluation = pd.read_pickle(folder / TABLE / "evaluation.pkl")
    targets = pd.read_pickle(folder / TABLE / "targets.pkl")
    frame = pd.DataFrame({
        "row": range(len(ids)), "race_id": ids["レースID"].to_numpy(), "date": ids["開催日"].to_numpy().astype("datetime64[D]"),
        "no": ids["馬番"].to_numpy(), "won": targets["1着"].to_numpy() == 1, "final_odds": evaluation["確定の単勝オッズ"].to_numpy(dtype=float),
    })
    inverse = 1.0 / frame["final_odds"].where(frame["final_odds"] > 0)
    frame["q_final"] = inverse / inverse.groupby(frame["race_id"]).transform("sum")
    return frame


def complete_races(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """``columns`` が全部の馬でそろい、勝ち馬がちょうど1頭いるレースだけを、レース・馬番の順に並べて返す。"""
    known = frame[columns].notna().all(axis=1)
    by_race = pd.DataFrame({"known": known, "won": frame["won"]}).groupby(frame["race_id"]).agg(known=("known", "all"), winners=("won", "sum"))
    keep = by_race.index[by_race["known"] & (by_race["winners"] == 1)]
    return frame[frame["race_id"].isin(keep)].sort_values(["date", "race_id", "no"], kind="stable").reset_index(drop=True)
