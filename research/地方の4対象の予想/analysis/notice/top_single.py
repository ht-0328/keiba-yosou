"""通知に添える「この ◎ の単勝の、過去の成績」の1行。

◎ を、レースの型（race_kind.py）と、決めた方式がその馬の単勝を買ったかで分けて、単勝を 100 円ずつ買ったときの回収率を数えたもの。
数字は reports/地方の4対象の予想/data/notice-top-single.json から読む（summary/s04_race_kind.py が、通知と同じ型の決まりで数えて書く）。
単勝で買ってよい ◎ かどうかを、レースごとに見分けるための行。「買える」「勝負できる」は、線（``FLOOR``・``STRONG``）をどの期間も超えているときだけ言う。
南関東・高知ファイナル・交流重賞には、単勝の狙い馬（close_value.py）の選び方の成績の行もある（``AIMED``。数えるのは single/aimed_record.py）。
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
#: 単勝の狙い馬の選び方の成績の、置き場の中の名前。
AIMED = "単勝の狙い馬"
#: 単勝の狙い馬の成績の行の最後に添える断り（選び方を、成績を数えた期間の結果を見てから決めた対象）。
AIMED_NOTES = {base.KOCHI_FINAL: "全部の年の結果を見てから選んだ形なので、これからの成績は下がる見込み",
               base.GRADED: "全部の年の結果を見てから選んだ形で、年に約 10 頭しかいないので、これからの成績は下がる見込み"}
#: 「単勝を買える」「単勝で勝負できる」と言う線（回収率。数えた期間のどれも超えていること）。
FLOOR, STRONG = 1.2, 1.5
#: これより頭数の少ない期間があれば、良し悪しを言わない。
FEW = 30


def bought(made: decision.Decision, top: int) -> bool:
    """決めた方式の買い目に、その馬の単勝が入っているか。"""
    return any(ticket == SINGLE and first == top for ticket, first, *_ in made.bets)


def key(kind: str, with_single: bool) -> str:
    return f"{kind}・{BUY if with_single else NO_BUY}"


def through(spans: list[Mapping[str, float]]) -> float:
    """全部の期間を通した回収率（頭数の重みで平均する）。"""
    return sum(span["rate"] * span["count"] for span in spans) / sum(span["count"] for span in spans)


def verdict(spans: list[Mapping[str, float]]) -> str:
    """言えること。通しで線を超えていても、線に届かない期間があれば「買える」とは言わず、そのまま両方を言う。"""
    if min(span["count"] for span in spans) < FEW:
        return "頭数が少なくて、良し悪しは言えない"
    low = min(span["rate"] for span in spans)
    if low >= STRONG:
        return f"単勝で勝負できる（どの期間も {STRONG:.0%} 以上）"
    if low >= FLOOR:
        return f"単勝を買える（どの期間も {FLOOR:.0%} 以上）"
    if through(spans) >= FLOOR and low >= 1.0:
        return f"通しでは {through(spans):.0%}。ただし {FLOOR:.0%} に届かない期間がある（どの期間も 100% 以上）"
    return f"単勝は割に合わない（{FLOOR:.0%} に届かない期間がある）"


def percent(value: float) -> str:
    """値が無ければ（5頭以下の期間の「大きい5件を除く」など）「－」。"""
    return "－" if value != value else f"{value:.0%}"


def line(name: str, spans: list[Mapping[str, float]]) -> str:
    """1行の文。払戻の大きい5件を除いた回収率を、必ず並べる（大きい当たり頼みの成績を、良く見せないため）。"""
    parts = [f"{span['name']} {span['rate']:.0%}（大きい5件を除くと {percent(span['without5'])}・{int(span['count']):,}頭）" for span in spans]
    head = f"{AIMED}の単勝の過去の成績" if name == AIMED else f"◎ の単勝の過去の成績（{name}の ◎）"
    return f"{head}: {'・'.join(parts)} → {verdict(spans)}"


def texts(target: str, path: Path = FILE) -> dict[str, str]:
    """``key`` → 1行の文。まだ数えていなければ空。1頭も無かった期間のある分け方は入れない。"""
    saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    found = {name: line(name, spans) for name, spans in saved.get(target, {}).items() if all(span["count"] for span in spans)}
    if AIMED in found and target in AIMED_NOTES:
        found[AIMED] += f"（{AIMED_NOTES[target]}）"
    return found
