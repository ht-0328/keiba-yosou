"""地方の4対象（ばんえい・交流重賞・高知ファイナル・南関東）のレースの通知の文を、決めた方式のものにする。"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from 発走前の通知.banei_trifecta import BaneiTrifecta
from 発走前の通知.day_notifier_protocols import Message
from 発走前の通知.local4_race_card import Local4RaceCard
from 発走前の通知.local4_store import FAILURE, OTHER, TARGET, TEXT, UNKNOWN, Local4Store
from 発走前の通知.race_image import RaceImage
from 発走前の通知.race_notice import RaceNotice
from 発走前の通知.race_styles import RaceStyles
from 発走前の通知.venue_route import is_banei

#: 4対象のレースなのに、決めた方式の判断を作れなかったときに、これまでの文に添える行。
FAILED_NOTE = "※ 4対象の予想（決めた方式）を作れなかったので、これまでの予想を出しています。"
#: 表の画像を描けなかったときに受ける例外（文だけを出す）。
_IMAGE_FAILURES = (KeyError, ValueError, TypeError, OSError)


def _stderr(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


class Local4Message:
    """4対象のレースは、決めた方式の文（``Local4Store`` の記録の「文」。印・買い目・推奨度・根拠）と、決めた方式の印を付けた全頭の表の画像
    （``Local4RaceCard``。これまでの通知と同じ形の表。印の無い馬も載る）を出す。これまでの文と画像は出さない（同じレースに、2つの予想を並べない）。
    ただし、ばんえいのレースには、これまでの通知に出していた3連単の推奨買目（ばんえいの予想）を、文の終わりと画像の買い目の欄に添える（``trifecta``。渡したときだけ）。
    推定脚質の列は ``styles``（渡したときだけ。ばんえいには脚質が無いので読まない）。画像を描けなかったら、文だけを出す。4対象でないレースと、記録の無いレースは、これまでの文（``inner``）のまま。
    4対象のレースで判断が失敗していたら（時間切れで止めたときも）、これまでの文に注意書きを添える。
    対象を調べる前に失敗したレース（「不明」）は、4対象かどうか分からないので、これまでの文のまま。"""

    def __init__(self, inner: Message, store: Local4Store | None = None, *, image: RaceImage | None = None,
                 styles: RaceStyles | None = None, trifecta: BaneiTrifecta | None = None, log: Callable[[str], None] = _stderr) -> None:
        self._inner = inner
        self._store = store or Local4Store()
        self._image = image or RaceImage()
        self._styles = styles
        self._trifecta = trifecta
        self._log = log

    def build(self, rid: str) -> RaceNotice:
        record = self._store.load(rid)
        if record is None or record.get(TARGET) in (None, OTHER, UNKNOWN):
            return self._inner.build(rid)
        if record.get(TEXT) and not record.get(FAILURE):
            extra = self._trifecta.text(rid) if self._trifecta else []
            return RaceNotice("\n".join([str(record[TEXT]), *extra]), self._table_image(rid, record))
        notice = self._inner.build(rid)
        return replace(notice, text=f"{notice.text}\n{FAILED_NOTE}")

    def _table_image(self, rid: str, record: dict[str, Any]) -> tuple[Path, ...]:
        """全頭の表の画像を描いて、その場所を返す。描けなければ空（文だけを出す）。"""
        path = self._store.image_path(rid)
        try:
            card = Local4RaceCard.from_record(record, self._running_styles(rid))
            if self._trifecta:
                card = replace(card, footer=self._trifecta.footer(rid, card.footer))
            self._image.draw(card).save(path)
        except _IMAGE_FAILURES as error:
            self._log(f"{rid}: 4対象の全頭の表の画像を描けませんでした（文だけを出します）。{type(error).__name__}: {error}")
            return ()
        return (path,)

    def _running_styles(self, rid: str) -> dict[int, str]:
        """馬番 → 推定脚質。読めなければ空（表には「-」と出る。脚質が無いだけで、通知は止めない）。"""
        if self._styles is None or is_banei(rid):
            return {}
        try:
            return self._styles.read(rid)
        except Exception as error:  # noqa: BLE001 — 元DB を開けないなど。脚質の列を空にして続ける
            self._log(f"{rid}: 推定脚質を読めませんでした（表の脚質の列は空にします）。{type(error).__name__}: {error}")
            return {}
