"""1レースの通知（投稿する文と添付ファイル）。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from 発走前の通知.notice_receipt import NoticeReceipt


@dataclass(frozen=True)
class RaceNotice:
    #: 投稿する文（見出し・印・買い目）。
    text: str
    #: 添付するファイル（全頭の表の画像と、中央は全頭の予想根拠の Markdown）。無ければ空。
    attachments: tuple[Path, ...] = ()
    #: 続けて別に投稿する文（中央の AI＋ロジック予想と、高配当の買い目。AI だけの予想を先に出し、そのあとにこの順で出す）。無ければ空。
    follow_ups: tuple[str, ...] = ()
    #: 投稿の結果を通知の記録に書くための控え（中央のレースの通知だけ。ほかは None）。
    receipt: NoticeReceipt | None = None
