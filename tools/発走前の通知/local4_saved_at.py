"""予想の結果が作られた時刻を、これまでの予想と 4対象の判断のどちらか新しい方で答える。"""

from __future__ import annotations

from datetime import datetime

from 発走前の通知.day_notifier_protocols import SavedAt
from 発走前の通知.local4_store import Local4Store


class Local4SavedAt:
    """通知の流れは、予想の前後でこの時刻が変わったかを見て、予想が作られたかを確かめる。これまでの予想が失敗しても、
    4対象の判断が新しく作られていれば、作られたと答える。"""

    def __init__(self, inner: SavedAt, store: Local4Store | None = None) -> None:
        self._inner = inner
        self._store = store or Local4Store()

    def saved_at(self, rid: str) -> datetime | None:
        times = [found for found in (self._inner.saved_at(rid), self._store.saved_at(rid)) if found is not None]
        return max(times) if times else None
