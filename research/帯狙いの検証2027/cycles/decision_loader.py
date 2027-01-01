"""保存済みの表から、発走前の入力で作った組の表（``DecisionSet``）を作ってとっておく。元DB は読まない。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from yosou.shared.feature.odds import MarketPlaces
from yosou.shared.feature.odds.column_names import TOP3_RATE, WIN_RATE

from ..analysis.combo_year import ComboYear
from .decision_set import DecisionSet

_TRIFECTA = "3連単"
#: 板と払戻のオッズは 10倍した整数で入っている。
_SCALE = 10.0
#: 比の上限と下限、1着の確率の下限（本番の ``yosou.shared.combo_value.horse_strength`` と同じ）。
_RATIO_BOUNDS = (0.2, 5.0)
_MIN_WIN = 1e-6
_MAX_NO = 18
_HORSE_TABLES = ("win10", "win_final", "market_win", "market_top3", "model_win", "model_top3")
_COMBO_ARRAYS = ("rids", "starts", "dates", "odds", "payout", "q", "hv", "lr", "h", "pop")


class DecisionLoader:
    """``source`` は馬の単位の表を出すもの（``ProductionModelHorses``・``RelearnedModelHorses``。``horses()`` と ``cache_name`` を持つ）、
    ``late`` は確定の板（``板_3連単.npz``）・払戻（``払戻.pkl``）・発走10分前の板（``10分前.pkl``）の置き場、``cache`` はとっておく npz の置き場。
    """

    def __init__(self, source, late: Path, cache: Path) -> None:
        self._source = source
        self._late = late
        self._path = cache / source.cache_name

    def load(self) -> DecisionSet:
        if not self._path.exists():
            self._build()
        with np.load(self._path, allow_pickle=True) as saved:
            combos = ComboYear(2026, *(saved[name] for name in _COMBO_ARRAYS[:9]), np.zeros_like(saved["h"]), saved["pop"])
            horse = {name: saved[f"horse_{name}"] for name in _HORSE_TABLES}
            return DecisionSet(combos, saved["board10"], horse, dict(saved["dropped"].tolist()))

    def _build(self) -> None:
        horses = self._horses()
        rids = np.sort(horses["rid"].unique())
        tables = self._tables(horses, rids)
        board = self._final_board(rids)
        at = np.searchsorted(rids, board["rid"].to_numpy())
        numbers = np.column_stack([board["combo"] // 10000, board["combo"] // 100 % 100, board["combo"] % 100]).astype(np.int64)
        known = np.isfinite(tables["model_win"][at[:, None], numbers]).all(axis=1) & np.isfinite(tables["market_win"][at[:, None], numbers]).all(axis=1)
        bad = np.unique(at[~known])
        keep = ~np.isin(at, bad)
        board, at, numbers = board[keep].reset_index(drop=True), at[keep], numbers[keep]
        dropped = {"確定の板の馬が発走前の予想に無い": int(len(bad)), "確定の板が無い": int(len(rids) - len(np.unique(board["rid"])) - len(bad))}
        pay = self._merge(board, self._payouts(), "pay").fillna(0.0).to_numpy(dtype=np.float64)
        board10 = self._merge(board, self._pre_board(), "odds10").to_numpy(dtype=np.float64)
        odds = board["odds"].to_numpy(dtype=np.float64)
        kept_rids, starts = np.unique(board["rid"].to_numpy(), return_index=True)
        starts = np.append(starts, len(board)).astype(np.int64)
        harville, ratio = self._model(tables, at, numbers)
        dates = np.array([f"{str(rid)[:4]}-{str(rid)[4:6]}-{str(rid)[6:8]}" for rid in kept_rids], dtype="datetime64[D]")
        rows = np.searchsorted(rids, kept_rids)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            self._path, rids=kept_rids, starts=starts, dates=dates, odds=odds.astype(np.float32), payout=pay.astype(np.float32),
            q=self._share(1.0 / odds, starts).astype(np.float32), hv=self._share(harville, starts).astype(np.float32), lr=np.log(ratio).astype(np.float32),
            h=numbers.astype(np.uint8), pop=self._popularity(tables["win10"])[at[:, None], numbers].astype(np.uint8), board10=board10.astype(np.float32),
            dropped=np.array(dropped, dtype=object), **{f"horse_{name}": tables[name][rows].astype(np.float32) for name in _HORSE_TABLES},
        )

    def _horses(self) -> pd.DataFrame:
        """1行 = 1頭。``source`` の表に、発走前の単勝から見た勝率・3着以内率と、整数の rid を足す。"""
        merged = self._source.horses()
        merged = merged[(merged["win10"] > 0) & merged["model_win"].notna() & merged["model_top3"].notna()].reset_index(drop=True)
        market = MarketPlaces().of(merged.rename(columns={"win10": "win_odds"})[["race_id", "win_odds"]])
        merged["market_win"], merged["market_top3"] = market[WIN_RATE].to_numpy(), market[TOP3_RATE].to_numpy()
        merged["rid"] = merged["race_id"].astype(np.int64)
        return merged

    @staticmethod
    def _tables(horses: pd.DataFrame, rids: np.ndarray) -> dict[str, np.ndarray]:
        at, no = np.searchsorted(rids, horses["rid"].to_numpy()), horses["no"].to_numpy(dtype=np.int64)
        tables = {}
        for name in _HORSE_TABLES:
            table = np.full((len(rids), _MAX_NO + 1), np.nan)
            table[at, no] = horses[name].to_numpy(dtype=np.float64)
            tables[name] = table
        return tables

    def _final_board(self, rids: np.ndarray) -> pd.DataFrame:
        """確定の3連単の板（オッズのある組だけ）。rid・combo の順。"""
        with np.load(self._late / "板_3連単.npz") as saved:
            rid = saved["rid"]
            keep = (rid >= rids.min()) & (rid <= rids.max())
            frame = pd.DataFrame({"rid": rid[keep], "combo": saved["combo"][keep].astype(np.int64), "odds": saved["odds"][keep] / _SCALE})
        frame = frame[frame["rid"].isin(rids) & (frame["odds"] > 0)]
        return frame.sort_values(["rid", "combo"], kind="stable").reset_index(drop=True)

    def _payouts(self) -> pd.DataFrame:
        frame = pd.read_pickle(self._late / "払戻.pkl")
        frame = frame[frame["kind"] == _TRIFECTA]
        return pd.DataFrame({"rid": frame["rid"].astype(np.int64), "combo": frame["combo"].astype(np.int64), "pay": frame["pay"].astype(np.float64)})

    def _pre_board(self) -> pd.DataFrame:
        frame = pd.read_pickle(self._late / "10分前.pkl")
        frame = frame[(frame["kind"] == _TRIFECTA) & (frame["odds"] > 0)]
        return pd.DataFrame({"rid": frame["rid"].astype(np.int64), "combo": frame["combo"].astype(np.int64), "odds10": frame["odds"] / _SCALE})

    @staticmethod
    def _merge(board: pd.DataFrame, other: pd.DataFrame, column: str) -> pd.Series:
        other = other.drop_duplicates(["rid", "combo"])
        return board[["rid", "combo"]].merge(other, on=["rid", "combo"], how="left")[column]

    @staticmethod
    def _model(tables: dict[str, np.ndarray], at: np.ndarray, numbers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """（予想の Harville の確率（そろえる前）, 1着の馬の1着の比 × 2・3着の馬の3着以内の比）。式は本番の組の確率と同じ。"""
        win = np.clip(tables["model_win"], _MIN_WIN, None)
        share = win / np.nansum(win, axis=1, keepdims=True)
        w1, w2, w3 = (share[at, numbers[:, place]] for place in range(3))
        harville = w1 * w2 / np.maximum(1 - w1, _MIN_WIN) * w3 / np.maximum(1 - w1 - w2, _MIN_WIN)
        win_ratio = np.clip(tables["model_win"] / tables["market_win"], *_RATIO_BOUNDS)
        top3_ratio = np.clip(tables["model_top3"] / tables["market_top3"], *_RATIO_BOUNDS)
        return harville, win_ratio[at, numbers[:, 0]] * top3_ratio[at, numbers[:, 1]] * top3_ratio[at, numbers[:, 2]]

    @staticmethod
    def _share(values: np.ndarray, starts: np.ndarray) -> np.ndarray:
        """レースごとに合計 1 にそろえる。"""
        return values / np.repeat(np.add.reduceat(values, starts[:-1]), np.diff(starts))

    @staticmethod
    def _popularity(win10: np.ndarray) -> np.ndarray:
        """発走前の単勝オッズの小さい順の順位（1 始まり。いない馬は 0）。"""
        filled = np.where(np.isfinite(win10), win10, np.inf)
        rank = filled.argsort(axis=1, kind="stable").argsort(axis=1, kind="stable") + 1
        return np.where(np.isfinite(win10), rank, 0)
