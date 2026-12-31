"""通知に添える「この ◎ の単勝の、過去の成績」の1行。

◎ を、レースの型（race_kind.py）と、決めた方式がその馬の単勝を買ったかで分けて、単勝を 100 円ずつ買ったときの回収率を数えたもの。
数字は reports/地方の4対象の予想/data/notice-top-single.json から読む（summary/s04_race_kind.py が、通知と同じ型の決まりで数えて書く）。
単勝で買ってよい ◎ かどうかを、レースごとに見分けるための行。「買える」「勝負できる」は、線（``FLOOR``・``STRONG``）をどの期間も超えているときだけ言う。
南関東・高知ファイナル・交流重賞には、単勝の狙い馬（close_value.py）の選び方の成績の行もある（``AIMED``。数えるのは single/aimed_record.py）。
狙い馬の複勝も買う南関東には、その複勝の成績の行もある（``AIMED_PLACE``）。
競馬場だけの決まり（close_value.VENUE_RULES。南関東の大井）の成績は、名前に競馬場を足して別に持つ（``aimed_key``。例「単勝の狙い馬（大井）」）。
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
#: 単勝の狙い馬の選び方の成績の、置き場の中の名前（単勝の成績と、その馬の複勝の成績）。
AIMED = "単勝の狙い馬"
AIMED_PLACE = "単勝の狙い馬・複勝"
#: 狙い馬の成績の行の見出し。
AIMED_HEADS = {AIMED: f"{AIMED}の単勝の過去の成績", AIMED_PLACE: f"{AIMED}の複勝の過去の成績"}
#: 競馬場だけの決まりの成績の名前の、競馬場を足す書き方。
PLACE_OPEN, PLACE_CLOSE = "（", "）"
#: 単勝の狙い馬の成績の行の最後に添える断り（選び方を、成績を数えた期間の結果を見てから決めた対象）。
AIMED_NOTES = {base.KOCHI_FINAL: "全部の年の結果を見てから選んだ形なので、これからの成績は下がる見込み",
               base.GRADED: "全部の年の結果を見てから選んだ形で、年に約 10 頭しかいないので、これからの成績は下がる見込み"}
#: 競馬場だけの決まりの、単勝の成績の行の最後に添える断り（対象・競馬場の名前 → 文）。
PLACE_NOTES = {(base.SOUTH, "大井"): "大井だけ決まりを分けると決めたのは、全部の年の競馬場ごとの成績を見たあと"}
#: 「単勝を買える」「単勝で勝負できる」と言う線（回収率。数えた期間のどれも超えていること）。
FLOOR, STRONG = 1.2, 1.5
#: これより頭数の少ない期間があれば、良し悪しを言わない。
FEW = 30


def bought(made: decision.Decision, top: int) -> bool:
    """決めた方式の買い目に、その馬の単勝が入っているか。"""
    return any(ticket == SINGLE and first == top for ticket, first, *_ in made.bets)


def key(kind: str, with_single: bool) -> str:
    return f"{kind}・{BUY if with_single else NO_BUY}"


def aimed_key(name: str, place: str = "") -> str:
    """狙い馬の成績の、置き場の中の名前。``place``（競馬場の名前）があれば、その競馬場だけの決まりの成績の名前。"""
    return f"{name}{PLACE_OPEN}{place}{PLACE_CLOSE}" if place else name


def aimed_parts(name: str) -> tuple[str, str] | None:
    """狙い馬の成績の名前を、種類（``AIMED`` か ``AIMED_PLACE``）と競馬場の名前（無ければ空）に分ける。狙い馬の成績の名前でなければ None。"""
    for kind in (AIMED_PLACE, AIMED):
        if name == kind:
            return kind, ""
        if name.startswith(kind + PLACE_OPEN) and name.endswith(PLACE_CLOSE):
            return kind, name[len(kind) + len(PLACE_OPEN):-len(PLACE_CLOSE)]
    return None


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


def place_verdict(spans: list[Mapping[str, float]]) -> str:
    """複勝の成績で言えること。単勝の線（120%）は当てない。どの期間も 100% を超えているかと、通しの値だけを言う。"""
    if min(span["count"] for span in spans) < FEW:
        return "頭数が少なくて、良し悪しは言えない"
    low = min(span["rate"] for span in spans)
    if low > 1.0:
        return f"通しでは {through(spans):.0%}（どの期間も 100% を超える）"
    return f"通しでは {through(spans):.0%}。ただし 100% に届かない期間がある"


def aimed_head(kind: str, place: str) -> str:
    """狙い馬の成績の行の見出し。競馬場だけの決まりの成績には、競馬場の名前を添える。"""
    return f"{AIMED_HEADS[kind]}{PLACE_OPEN}{place}{PLACE_CLOSE}" if place else AIMED_HEADS[kind]


def place_line(spans: list[Mapping[str, float]], place: str = "") -> str:
    """狙い馬の複勝の成績の1行。当たった割合を並べる（複勝は、当たる回数を見るための券種）。"""
    parts = [f"{span['name']} {span['rate']:.0%}（的中 {percent(span['hit'])}・{int(span['count']):,}頭）" for span in spans]
    return f"{aimed_head(AIMED_PLACE, place)}: {'・'.join(parts)} → {place_verdict(spans)}"


def line(name: str, spans: list[Mapping[str, float]]) -> str:
    """1行の文。払戻の大きい5件を除いた回収率を、必ず並べる（大きい当たり頼みの成績を、良く見せないため）。"""
    aimed = aimed_parts(name)
    if aimed is not None and aimed[0] == AIMED_PLACE:
        return place_line(spans, aimed[1])
    parts = [f"{span['name']} {span['rate']:.0%}（大きい5件を除くと {percent(span['without5'])}・{int(span['count']):,}頭）" for span in spans]
    head = aimed_head(*aimed) if aimed is not None else f"◎ の単勝の過去の成績（{name}の ◎）"
    return f"{head}: {'・'.join(parts)} → {verdict(spans)}"


def texts(target: str, path: Path = FILE) -> dict[str, str]:
    """``key`` → 1行の文。まだ数えていなければ空。1頭も無かった期間のある分け方は入れない。"""
    saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    found = {name: line(name, spans) for name, spans in saved.get(target, {}).items() if all(span["count"] for span in spans)}
    if AIMED in found and target in AIMED_NOTES:
        found[AIMED] += f"（{AIMED_NOTES[target]}）"
    for (owner, place), note in PLACE_NOTES.items():
        if owner == target and aimed_key(AIMED, place) in found:
            found[aimed_key(AIMED, place)] += f"（{note}）"
    return found
