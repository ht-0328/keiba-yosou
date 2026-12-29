"""通知に添える「この ◎ の単勝の、過去の成績」の1行。

◎ を、レースの型（race_kind.py）と、決めた方式がその馬の単勝を買ったかで分けて、単勝を 100 円ずつ買ったときの回収率を数えたもの。
数字は reports/地方の4対象の予想/data/notice-top-single.json から読む（summary/s04_race_kind.py が、通知と同じ型の決まりで数えて書く）。
単勝で買ってよい ◎ かどうかを、レースごとに見分けるための行。線（``FLOOR``・``STRONG``）は、どの期間も超えているときだけ言う。
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import base
import decision

#: 数えた値の置き場。本番の通知や並行記録の計算（base.DATA が作業フォルダになる）でも、研究の reports/ の同じファイルを読む。
#: 過去の成績の数字で、その日の表やモデルとは関係が無く、読むだけなので、作業フォルダへ写さない（数え直したら、次のレースから新しい値が出る）。
FILE = base.PROJECT / "reports" / "地方の4対象の予想" / "data" / "notice-top-single.json"
SINGLE = "単勝"
BUY, NO_BUY = "単勝も買う", "単勝は買わない"
#: 「単勝を買える」「単勝で勝負できる」と言う線（回収率。数えた期間のどれも超えていること）。
FLOOR, STRONG = 1.2, 1.5
#: これより頭数の少ない期間があれば、良し悪しを言わない。
FEW = 30


def bought(made: decision.Decision, top: int) -> bool:
    """決めた方式の買い目に、その馬の単勝が入っているか。"""
    return any(ticket == SINGLE and first == top for ticket, first, *_ in made.bets)


def key(kind: str, with_single: bool) -> str:
    return f"{kind}・{BUY if with_single else NO_BUY}"


def verdict(spans: list[Mapping[str, float]]) -> str:
    if min(span["count"] for span in spans) < FEW:
        return "頭数が少なくて、良し悪しは言えない"
    low = min(span["rate"] for span in spans)
    if low >= STRONG:
        return f"単勝で勝負できる（どの期間も {STRONG:.0%} 以上）"
    if low >= FLOOR:
        return f"単勝を買える（どの期間も {FLOOR:.0%} 以上）"
    return f"単勝は割に合わない（{FLOOR:.0%} に届かない期間がある）"


def line(name: str, spans: list[Mapping[str, float]]) -> str:
    """1行の文。払戻の大きい5件を除いた回収率を、必ず並べる（大きい当たり頼みの成績を、良く見せないため）。"""
    parts = [f"{span['name']} {span['rate']:.0%}（大きい5件を除くと {span['without5']:.0%}・{int(span['count']):,}頭）" for span in spans]
    return f"◎ の単勝の過去の成績（{name}の ◎）: {'・'.join(parts)} → {verdict(spans)}"


def texts(target: str, path: Path = FILE) -> dict[str, str]:
    """``key`` → 1行の文。まだ数えていなければ空。1頭も無かった期間のある分け方は入れない。"""
    saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return {name: line(name, spans) for name, spans in saved.get(target, {}).items() if all(span["count"] for span in spans)}
