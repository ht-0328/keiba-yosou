"""帯狙いの仮想運用の記録・発走前の板・精算を、ファイルに書く・読む。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

#: 既定の置き場所（指示書の決まりで、帯狙いの 2027年の検証の結果はここにだけ書く）。
DEFAULT_FOLDER = Path(__file__).resolve().parents[2] / "reports" / "帯狙い" / "2027検証" / "仮想運用"
_RECORDS, _BOARDS, _SETTLEMENTS, _SCORES = "記録", "板", "精算", "点数"
#: 成績の表のファイル名。
REPORT_PAGE = "成績.md"


class VirtualStore:
    """置き場所の下に、開催日ごとのフォルダで持つ。

    - ``記録/<開催日>/<rid>.json``: 発走前の入力だけで決めた買い目（1レース1つ。**書いたら上書きしない**）
    - ``板/<開催日>/<rid>.parquet``: そのとき見えていた3連単の全部の組のオッズと確率
    - ``精算/<開催日>/<rid>.json``: 確定の払戻で精算した結果（払戻が届いてから書く。書いたら上書きしない）
    - ``点数/<開催日>.parquet``: その日の馬ごとの段ごとの点数（列 race_id・no・s1・s2・s3。オッズを使わない点数。**書いたら上書きしない**）
    """

    def __init__(self, folder: Path = DEFAULT_FOLDER) -> None:
        self._folder = Path(folder)

    @property
    def folder(self) -> Path:
        return self._folder

    def has_record(self, race_id: str) -> bool:
        return self._path(_RECORDS, race_id, "json").is_file()

    def has_settlement(self, race_id: str) -> bool:
        return self._path(_SETTLEMENTS, race_id, "json").is_file()

    def write_record(self, record: dict[str, Any], board: pd.DataFrame | None) -> None:
        """記録と板を書く。同じレースの記録がもうあれば ``FileExistsError``（上書きしない）。"""
        self._write_once(self._path(_RECORDS, record["rid"], "json"), record)
        if board is not None:
            path = self._path(_BOARDS, record["rid"], "parquet")
            path.parent.mkdir(parents=True, exist_ok=True)
            board.to_parquet(path, compression="zstd", index=False)

    def write_settlement(self, settlement: dict[str, Any]) -> None:
        self._write_once(self._path(_SETTLEMENTS, settlement["rid"], "json"), settlement)

    def records(self, day: str | None = None) -> list[dict[str, Any]]:
        """記録の並び（開催日・rid の順）。``day`` を渡すとその日だけ。"""
        return self._load(_RECORDS, day)

    def settlements(self) -> dict[str, dict[str, Any]]:
        """rid → 精算。"""
        return {item["rid"]: item for item in self._load(_SETTLEMENTS, None)}

    def board(self, race_id: str) -> pd.DataFrame | None:
        path = self._path(_BOARDS, race_id, "parquet")
        return pd.read_parquet(path) if path.is_file() else None

    def has_scores(self, day: str) -> bool:
        return self._scores_path(day).is_file()

    def write_scores(self, day: str, scores: pd.DataFrame) -> None:
        """その日の点数を書く。もうあれば ``FileExistsError``（上書きしない）。"""
        path = self._scores_path(day)
        if path.is_file():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        scores.to_parquet(path, compression="zstd", index=False)

    def scores(self, day: str) -> pd.DataFrame | None:
        """その日の点数（無ければ None）。"""
        path = self._scores_path(day)
        return pd.read_parquet(path) if path.is_file() else None

    def days(self) -> list[str]:
        root = self._folder / _RECORDS
        return sorted(path.name for path in root.iterdir() if path.is_dir()) if root.is_dir() else []

    def _load(self, kind: str, day: str | None) -> list[dict[str, Any]]:
        root = self._folder / kind
        pattern = f"{day}/*.json" if day else "*/*.json"
        return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(root.glob(pattern))] if root.is_dir() else []

    def _path(self, kind: str, race_id: str, suffix: str) -> Path:
        day = f"{race_id[:4]}-{race_id[4:6]}-{race_id[6:8]}"
        return self._folder / kind / day / f"{race_id}.{suffix}"

    def _scores_path(self, day: str) -> Path:
        return self._folder / _SCORES / f"{day}.parquet"

    @staticmethod
    def _write_once(path: Path, content: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8", newline="\n") as file:
            json.dump(content, file, ensure_ascii=False, indent=1)
