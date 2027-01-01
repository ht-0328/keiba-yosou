"""レース単位の表: 開催日・◎ の期待値と単複の払戻・印の馬・荒れ具合の予想・馬単の払戻（保存済みの表から作る）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .obi_rules import MARK_CODES, OLD_POOL

#: 馬番の上限（配列の長さ）。
MAX_HORSE_NO = 18
#: 荒れ具合の予想で、3連単の払戻が 10万円以上になる段（大荒れ・超荒れ）。
_BIG_LEVELS = ["大荒れ", "超荒れ"]


class RaceTable:
    """1行 = 1レース（添字は rid の整数）。

    - ``date``・``year``・``race_no``・``venue``（rid から読む）・``field``
    - ``top``: ◎ の馬番、``top_value``: ◎ の単勝の期待値、``top_win``・``top_place``: ◎ の単勝・複勝の払戻（100円あたり。外れは 0）
    - ``upset_big``: 荒れ具合の予想の、3連単が 10万円以上になる確率（無いレースは NaN）
    ``marks`` は rid → 馬番ごとの印の番号（長さ 19。添字が馬番）、``pool`` は rid → 3着以内の確率の上位8頭の馬番、
    ``exacta`` は rid → 馬単の当たり（1着の馬番, 2着の馬番, 払戻）の並び。
    """

    def __init__(self, horses_path: Path, upset_path: Path, exacta_path: Path) -> None:
        horses = pd.read_parquet(horses_path, columns=[
            "race_id", "race_date", "horse_no", "mark", "probability", "win_probability", "win_value", "win_payout", "place_payout",
            "finish", "popularity", "win_odds", "is_danger", "field_size", "market_top3", "market_win", "out_probability", "market_out",
        ])
        horses["rid"] = horses["race_id"].astype(np.int64)
        self.horses = horses
        self.frame = self._races(horses).join(self._upset(upset_path), how="left")
        self.marks = self._marks(horses)
        self.pool = self._pool(horses)
        self.exacta = self._exacta(exacta_path)

    @staticmethod
    def _races(horses: pd.DataFrame) -> pd.DataFrame:
        top = horses[horses["mark"] == "◎"].set_index("rid")
        frame = pd.DataFrame({
            "date": top["race_date"].dt.normalize(),
            "field": top["field_size"],
            "top": top["horse_no"],
            "top_value": top["win_value"],
            "top_win": top["win_payout"],
            "top_place": top["place_payout"],
        })
        frame["year"] = frame["date"].dt.year
        frame["race_no"] = frame.index.to_numpy() % 100
        frame["venue"] = frame.index.to_numpy() // 1_000_000 % 100
        return frame.sort_index()

    @staticmethod
    def _upset(path: Path) -> pd.DataFrame:
        upset = pd.read_parquet(path)
        trifecta = upset[upset["券種"] == "3連単"]
        return pd.DataFrame({"upset_big": trifecta[_BIG_LEVELS].sum(axis=1).to_numpy()}, index=trifecta["race_id"].astype(np.int64).to_numpy())

    @staticmethod
    def _marks(horses: pd.DataFrame) -> dict[int, np.ndarray]:
        codes = horses["mark"].map(MARK_CODES).to_numpy(dtype=np.uint8)
        table: dict[int, np.ndarray] = {}
        for rid, horse_no, code in zip(horses["rid"].to_numpy(), horses["horse_no"].to_numpy(), codes):
            table.setdefault(int(rid), np.zeros(MAX_HORSE_NO + 1, dtype=np.uint8))[int(horse_no)] = code
        return table

    @staticmethod
    def _pool(horses: pd.DataFrame) -> dict[int, np.ndarray]:
        ranked = horses.sort_values(["rid", "probability"], ascending=[True, False])
        head = ranked.groupby("rid").head(OLD_POOL)
        return {int(rid): group.to_numpy() for rid, group in head.groupby("rid")["horse_no"]}

    @staticmethod
    def _exacta(path: Path) -> dict[int, list[tuple[int, int, float]]]:
        frame = pd.read_parquet(path)
        table: dict[int, list[tuple[int, int, float]]] = {}
        for rid, first, second, payout in zip(frame["rid"].to_numpy(), frame["h1"].to_numpy(), frame["h2"].to_numpy(), frame["payout"].to_numpy()):
            table.setdefault(int(rid), []).append((int(first), int(second), float(payout)))
        return table
