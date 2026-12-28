"""地方の4対象（ばんえい・交流重賞・高知ファイナル・南関東）のレースの通知の文を、決めた方式のものにする。"""

from __future__ import annotations

from dataclasses import replace

from 発走前の通知.day_notifier_protocols import Message
from 発走前の通知.local4_store import FAILURE, OTHER, TARGET, TEXT, UNKNOWN, Local4Store
from 発走前の通知.race_notice import RaceNotice

#: 4対象のレースなのに、決めた方式の判断を作れなかったときに、これまでの文に添える行。
FAILED_NOTE = "※ 4対象の予想（決めた方式）を作れなかったので、これまでの予想を出しています。"


class Local4Message:
    """4対象のレースは、決めた方式の文（``Local4Store`` の記録の「文」。印・買い目・推奨度・根拠）だけを出す。これまでの文と画像は出さない
    （同じレースに、2つの予想を並べない）。4対象でないレースと、記録の無いレースは、これまでの文（``inner``）のまま。
    4対象のレースで判断が失敗していたら（時間切れで止めたときも）、これまでの文に注意書きを添える。
    対象を調べる前に失敗したレース（「不明」）は、4対象かどうか分からないので、これまでの文のまま。"""

    def __init__(self, inner: Message, store: Local4Store | None = None) -> None:
        self._inner = inner
        self._store = store or Local4Store()

    def build(self, rid: str) -> RaceNotice:
        record = self._store.load(rid)
        if record is None or record.get(TARGET) in (None, OTHER, UNKNOWN):
            return self._inner.build(rid)
        if record.get(TEXT) and not record.get(FAILURE):
            return RaceNotice(str(record[TEXT]))
        notice = self._inner.build(rid)
        return replace(notice, text=f"{notice.text}\n{FAILED_NOTE}")
