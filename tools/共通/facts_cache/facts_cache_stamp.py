"""事実表の写しの見出し（どの日のために、どの元DB の中身と作り方で作ったか）。"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

#: Parquet の付帯情報に見出しを書くときの鍵。
METADATA_KEY = b"keiba_yosou_facts_cache"


@dataclass(frozen=True)
class FactsCacheStamp:
    """写しが今の元DB で使えるかを見分ける見出し。

    - ``day``: 写しに入れたのは、この日（``YYYY-MM-DD``）より前の行。
    - ``races``・``runners``: 元DB の、この日より前の確定成績のレースの行と出走の行の数と中身の指紋（``PastRowsFingerprintRepository``）。
      前の日の成績が足されたり直されたりすると変わる。
    - ``sql``: 事実表を作る SQL の指紋。事実表の作り方（コード）や元DB の表の有無が変わると変わる。
    全部が同じときだけ、写しを使う。
    """

    day: str
    races: str
    runners: str
    sql: str

    def to_metadata(self) -> dict[bytes, bytes]:
        return {METADATA_KEY: json.dumps(asdict(self), ensure_ascii=False).encode("utf-8")}

    @classmethod
    def from_metadata(cls, metadata: dict[bytes, bytes] | None) -> FactsCacheStamp | None:
        """付帯情報に見出しが無い（ほかの道具が書いた Parquet）か、形が違えば None。"""
        raw = (metadata or {}).get(METADATA_KEY)
        if raw is None:
            return None
        try:
            return cls(**json.loads(raw.decode("utf-8")))
        except (TypeError, ValueError):
            return None
