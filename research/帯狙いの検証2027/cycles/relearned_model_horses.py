"""発走前に全部の材料が見えるモデル（券種の支持は複勝と馬連だけ）を発走前のオッズで動かした予測を、馬の単位の表にする。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

_WIN = "単勝"
_SCALE = 10.0


class RelearnedModelHorses:
    """``folder`` は研究「発走前のオッズで学び直す」の ``印の成績の予測``（``発走前``・``確定`` の下に ``1着.pkl``・``3着以内.pkl``）。期間は 2025年9月6日〜2026年12月13日。

    確定オッズの表で学び直したモデルを5つの区切りで作り、学習にも検証にも使っていない行だけを予測したもの。``kind`` が「発走前」なら発走前のオッズで、
    「確定」なら確定オッズで予測した行（比べるための参考。買い目を決める材料にはしない）。
    発走前の単勝オッズは ``late`` の ``10分前.pkl``、確定の単勝オッズは ``marked``（2026年9月まで）と ``production``（10月から）の表から読む。
    """

    def __init__(self, folder: Path, late: Path, marked: Path, production: Path, kind: str = "発走前") -> None:
        self._folder = folder / kind
        self._final_inputs = kind == "確定"
        self._late = late
        self._marked = marked
        self._production = production
        self.cache_name = f"学び直したモデルの組（{kind}）.npz"

    def horses(self) -> pd.DataFrame:
        """1行 = 1頭。列は race_id・no・model_win・model_top3・win10・win_final。発走前か確定の単勝オッズの無い馬は入れない。"""
        win = pd.read_pickle(self._folder / "1着.pkl")[["レースID", "馬番", "確率"]].rename(columns={"確率": "model_win"})
        top3 = pd.read_pickle(self._folder / "3着以内.pkl")[["レースID", "馬番", "確率"]].rename(columns={"確率": "model_top3"})
        frame = win.merge(top3, on=["レースID", "馬番"]).rename(columns={"レースID": "race_id", "馬番": "no"})
        frame = frame.merge(self._early(), on=["race_id", "no"], how="left").merge(self._final(), on=["race_id", "no"], how="left")
        frame = frame.dropna(subset=["win10", "win_final"]).reset_index(drop=True)
        if self._final_inputs:
            frame["win10"] = frame["win_final"]  # 確定オッズで予測した行は、比べる市場の見立ても確定の単勝から作る
        return frame

    def _early(self) -> pd.DataFrame:
        board = pd.read_pickle(self._late / "10分前.pkl")
        board = board[(board["kind"] == _WIN) & (board["odds"] > 0)]
        return pd.DataFrame({"race_id": board["rid"].astype(str).to_numpy(), "no": board["combo"].to_numpy(dtype=np.int32),
                             "win10": board["odds"].to_numpy() / _SCALE}).drop_duplicates(["race_id", "no"])

    def _final(self) -> pd.DataFrame:
        marked = pd.read_parquet(self._marked, columns=["race_id", "horse_no", "win_odds"])
        marked = pd.DataFrame({"race_id": marked["race_id"].astype(str), "no": marked["horse_no"].astype(np.int32), "win_final": marked["win_odds"].astype(float)})
        parts = [marked]
        for path in sorted(self._production.glob("予測-????-??-??.pkl")):
            later = pd.read_pickle(path)[["レースID", "馬番", "確定のときの単勝オッズ"]].drop_duplicates(["レースID", "馬番"])
            parts.append(pd.DataFrame({"race_id": later["レースID"].astype(str), "no": later["馬番"].astype(np.int32), "win_final": later["確定のときの単勝オッズ"].astype(float)}))
        final = pd.concat(parts, ignore_index=True)
        return final[final["win_final"] > 0].drop_duplicates(["race_id", "no"])
