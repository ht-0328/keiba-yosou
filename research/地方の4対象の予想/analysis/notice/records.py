"""通知に添える「この買い方の過去の成績」の1行。数字は reports/ の data/notice-record.json から読む（n04_records.py が作る）。"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import base

FILE = base.DATA / "notice-record.json"


def line(record: Mapping[str, float | str]) -> str:
    """1行の文。払戻の大きい5件を除いた回収率を、必ず並べる（大きい当たり頼みの成績を、良く見せないため）。"""
    return (f"過去の成績（{record['kind']}の買い目・{record['span']}・発走{record['minutes']}分前のオッズ{record.get('note', '')}）: {record['races']:,}レース・的中率 {record['hit']:.1%}・回収率 {record['rate']:.1%}"
            f"（払戻の大きい5件を除くと {record['without5']:.1%}）")


def texts(target: str, path: Path = FILE) -> dict[str, str]:
    """買い目の種類（通常・代替）→ 1行の文。まだ数えていなければ空。"""
    saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return {kind: line(record) for kind, record in saved.get(target, {}).items()}
