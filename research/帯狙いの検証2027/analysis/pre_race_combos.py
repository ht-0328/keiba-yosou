"""発走前の期間の組の表を作る: 発走10分前の3連単の板と、当時の通知が保存した予想から組の確率を作り、確定の払戻と確定オッズを付ける。"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ..cycles.research_period import check_before_fix
from .combo_year import ComboYear

#: 比の上限と下限、1着の確率の下限（本番の ``yosou.shared.combo_value.horse_strength`` と同じ）。
_RATIO_BOUNDS = (0.2, 5.0)
_MIN_WIN = 1e-6
_TRIFECTA = "3連単"
#: 板と払戻のオッズは 10倍した整数で入っている。
_SCALE = 10.0


class PreRaceCombos:
    """``late`` は発走10分前の板（``10分前.pkl``）・確定の板（``板_3連単.npz``）・払戻（``払戻.pkl``）の置き場、``forecasts`` は予想の JSON の置き場。

    ``build`` は（組の表, 確定オッズ, 除いたレースの理由ごとの数）を返す。組の表の ``odds`` は発走10分前のオッズ、``payout`` は確定の払戻。
    予想が発走のあとに作られたレース、予想の無いレース、板の馬と予想の馬が合わないレースは除く。
    """

    def __init__(self, late: Path, forecasts: Path) -> None:
        self._late = late
        self._forecasts = forecasts

    def build(self) -> tuple[ComboYear, np.ndarray, dict[str, int]]:
        board = pd.read_pickle(self._late / "10分前.pkl")
        board = board[board["kind"] == _TRIFECTA]
        check_before_fix(pd.to_datetime(board["rid"].astype(str).str[:8], format="%Y%m%d"), "発走10分前の板")
        payouts = pd.read_pickle(self._late / "払戻.pkl")
        payouts = payouts[payouts["kind"] == _TRIFECTA]
        final = self._final(set(board["rid"].astype(np.int64)))
        dropped: dict[str, int] = {}
        parts = []
        for rid, race in board.groupby("rid", sort=True):
            horses, reason = self._horses(rid)
            part = None if reason else self._race(rid, race, horses, payouts[payouts["rid"] == rid], final.get(int(rid)))
            reason = reason or ("" if part is not None else "板の馬と予想の馬が合わないか、確定の板が無い")
            if reason:
                dropped[reason] = dropped.get(reason, 0) + 1
                continue
            parts.append(part)
        return self._stack(parts), np.concatenate([part["final"] for part in parts]), dropped

    def _final(self, rids: set[int]) -> dict[int, pd.Series]:
        with np.load(self._late / "板_3連単.npz") as saved:
            keep = np.isin(saved["rid"], np.fromiter(rids, dtype=np.int64))
            frame = pd.DataFrame({"rid": saved["rid"][keep], "combo": saved["combo"][keep], "odds": saved["odds"][keep] / _SCALE})
        return {int(rid): part.set_index("combo")["odds"] for rid, part in frame.groupby("rid")}

    def _horses(self, rid: str) -> tuple[pd.DataFrame | None, str]:
        day = f"{rid[:4]}-{rid[4:6]}-{rid[6:8]}"
        path = self._forecasts / day / f"{rid}.json"
        if not path.exists():
            return None, "予想の JSON が無い"
        forecast = json.loads(path.read_text(encoding="utf-8"))
        post = datetime.fromisoformat(f"{day}T{forecast['header']['発走']}:00")
        if datetime.fromisoformat(forecast["made_at"]) >= post:
            return None, "予想が発走のあとに作られた"
        horses = pd.DataFrame(forecast["horses"])
        needed = ["horse_no", "probability", "win_probability", "market_top3", "market_win", "popularity", "mark"]
        if any(name not in horses.columns for name in needed) or horses[needed[:5]].isna().any().any():
            return None, "予想に1着の確率か市場の見立てが無い"
        return horses[needed], ""

    def _race(self, rid: str, board: pd.DataFrame, horses: pd.DataFrame, payouts: pd.DataFrame, final: pd.Series | None) -> dict[str, np.ndarray] | None:
        combo = board["combo"].to_numpy(dtype=np.int64)
        odds = board["odds"].to_numpy(dtype=np.float64) / _SCALE
        keep = odds > 0
        combo, odds = combo[keep], odds[keep]
        numbers = np.column_stack([combo // 10000, combo // 100 % 100, combo % 100])
        table = horses.set_index(horses["horse_no"].astype(int))
        if final is None or not np.isin(numbers, table.index.to_numpy()).all():
            return None
        win = table["win_probability"].clip(lower=_MIN_WIN)
        share = (win / win.sum()).reindex(range(0, 19)).to_numpy()
        win_ratio = (table["win_probability"] / table["market_win"].where(table["market_win"] > 0)).clip(*_RATIO_BOUNDS).reindex(range(0, 19)).to_numpy()
        top3_ratio = (table["probability"] / table["market_top3"].where(table["market_top3"] > 0)).clip(*_RATIO_BOUNDS).reindex(range(0, 19)).to_numpy()
        w1, w2, w3 = share[numbers[:, 0]], share[numbers[:, 1]], share[numbers[:, 2]]
        harville = w1 * w2 / np.maximum(1 - w1, _MIN_WIN) * w3 / np.maximum(1 - w1 - w2, _MIN_WIN)
        ratio = win_ratio[numbers[:, 0]] * top3_ratio[numbers[:, 1]] * top3_ratio[numbers[:, 2]]
        if np.isnan(ratio).any():
            return None
        pay = payouts.set_index("combo")["pay"].reindex(combo).fillna(0.0).to_numpy(dtype=np.float64)
        popularity = table["popularity"].reindex(range(0, 19)).fillna(0).to_numpy()
        return {
            "rid": np.full(len(combo), int(rid), dtype=np.int64), "odds": odds, "payout": pay,
            "q": (1.0 / odds) / (1.0 / odds).sum(), "hv": harville / harville.sum(), "lr": np.log(ratio),
            "h": numbers.astype(np.uint8), "pop": popularity[numbers].astype(np.uint8),
            "final": final.reindex(combo).fillna(0.0).to_numpy(dtype=np.float64),
        }

    @staticmethod
    def _stack(parts: list[dict[str, np.ndarray]]) -> ComboYear:
        merged = {name: np.concatenate([part[name] for part in parts]) for name in parts[0] if name != "final"}
        rids, starts = np.unique(merged["rid"], return_index=True)
        dates = np.array([f"{str(rid)[:4]}-{str(rid)[4:6]}-{str(rid)[6:8]}" for rid in rids], dtype="datetime64[D]")
        return ComboYear(2026, rids, np.append(starts, len(merged["rid"])).astype(np.int64), dates, merged["odds"], merged["payout"],
                         merged["q"], merged["hv"], merged["lr"], merged["h"], np.zeros_like(merged["h"]), merged["pop"])
