"""本番と同じモデルを発走前のオッズで動かした予測（研究「発走前のオッズで学び直す」の ``予測-*.pkl``）を、馬の単位の表にする。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

_MODEL, _WIN_KIND, _TOP3_KIND = "本番のモデル", "1着", "3着以内"


class ProductionModelHorses:
    """``folder`` は予測の表の置き場。期間は 2026年4月4日〜12月13日。

    予測の表の「確定の単勝オッズ」の列には発走前の単勝オッズが入っている（その研究が列を差し替えて予測した）。本当の確定は「確定のときの単勝オッズ」。
    **注意:** 本番のモデルは券種の支持を6つ使うが、2026年9月までは、ワイド・馬単・3連複・3連単の発走前の断面が無く、この4つが欠けたまま予測されている
    （通知の予想より悪い）。欠けの無い材料で比べるときは ``RelearnedModelHorses`` を使う。
    """

    cache_name = "発走前の入力の組.npz"

    def __init__(self, folder: Path) -> None:
        self._folder = folder

    def horses(self) -> pd.DataFrame:
        """1行 = 1頭。列は race_id・no・model_win・model_top3・win10（発走前の単勝オッズ）・win_final（確定の単勝オッズ）。"""
        parts = []
        for path in sorted(self._folder.glob("予測-????-??-??.pkl")):
            frame = pd.read_pickle(path)
            parts.append(frame[(frame["学び方"] == _MODEL) & frame["種類"].isin([_WIN_KIND, _TOP3_KIND])])
        frame = pd.concat(parts, ignore_index=True)
        wide = frame.pivot_table(index=["レースID", "馬番"], columns="種類", values="確率", aggfunc="first")
        odds = frame[frame["種類"] == _WIN_KIND].set_index(["レースID", "馬番"])[["確定の単勝オッズ", "確定のときの単勝オッズ"]]
        merged = wide.join(odds).reset_index()
        return merged.rename(columns={"レースID": "race_id", "馬番": "no", _WIN_KIND: "model_win", _TOP3_KIND: "model_top3",
                                      "確定の単勝オッズ": "win10", "確定のときの単勝オッズ": "win_final"})
