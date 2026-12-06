"""レースの型（``RaceType``）と、型ごとの印（``TypeMarks``）・買い目（``TypeBets``）のテスト。値は架空。"""

from __future__ import annotations

from 今週の予想.race_type import CONFIDENT, OPEN, UPSET, RaceType
from 今週の予想.tests.typed_sample import big_upset, huge_upset, typed_forecast
from 今週の予想.type_bets import TypeBets
from 今週の予想.type_marks import TypeMarks
from 今週の予想.typed_forecast import TypedForecast

#: 抜けた馬がいる（1位 0.45・2位 0.20）。
CLEAR = {3: 0.45, 7: 0.20, 1: 0.15, 5: 0.10, 9: 0.06, 2: 0.04}
#: 抜けた馬がいない（1位 0.28・2位 0.24）。
FLAT = {3: 0.28, 7: 0.24, 1: 0.18, 5: 0.14, 9: 0.10, 2: 0.06}
ODDS = {3: 2.5, 7: 4.0, 1: 6.0, 5: 9.0, 9: 15.0, 2: 30.0}
#: 8頭のレース。人気は馬番の順（1番が1番人気）。
EIGHT = {1: 0.22, 2: 0.20, 3: 0.16, 4: 0.12, 5: 0.10, 6: 0.08, 7: 0.07, 8: 0.05}
EIGHT_ODDS = {1: 3.0, 2: 3.5, 3: 5.0, 4: 7.0, 5: 9.0, 6: 12.0, 7: 20.0, 8: 25.0}
#: 見立て（1着の確率, 3着以内の確率）: 1着の順は 5・4・1・7・3・8・6・2、3着以内の順も同じ。2番人気の 2 は見立てで最下位（消）。
VIEW = {5: (0.25, 0.60), 4: (0.20, 0.50), 1: (0.15, 0.45), 7: (0.12, 0.40), 3: (0.10, 0.35), 8: (0.08, 0.25), 6: (0.06, 0.20), 2: (0.04, 0.15)}
#: 抜けた馬がいる8頭（1位 0.45・2位 0.15）。
EIGHT_CLEAR = {1: 0.45, 2: 0.15, 3: 0.10, 4: 0.08, 5: 0.07, 6: 0.06, 7: 0.05, 8: 0.04}


def test_型は_自信あり_荒れる_混戦_の順に先に当てはまったものに決める() -> None:
    assert RaceType.of(typed_forecast(CLEAR, ODDS, payout_rate=0.90)).kind == CONFIDENT   # 荒れる見込みが高くても、抜けた馬がいれば自信あり
    assert RaceType.of(typed_forecast(FLAT, ODDS, payout_rate=0.77)).kind == UPSET
    assert RaceType.of(typed_forecast(FLAT, ODDS, payout_rate=0.76)).kind == OPEN
    assert RaceType.of(typed_forecast(FLAT, ODDS, payout_rate=None)).kind == OPEN        # 配当率の無いレースは混戦
    # 1位が線以上でも、2番手との差が線に届かなければ自信ありにしない
    close = {3: 0.38, 7: 0.33, 1: 0.29}
    assert RaceType.of(typed_forecast(close, ODDS, payout_rate=0.5)).kind == OPEN
    found = RaceType.of(typed_forecast(FLAT, ODDS, payout_rate=0.55))
    assert found.text() == "型: 混戦 → 期待値狙い（勝つ確率1位 28%・2番手との差 4ポイント・荒れる見込み 55%）"


def test_確率はレースの中で合計1にそろえてから線と比べる() -> None:
    doubled = {number: probability * 0.5 for number, probability in CLEAR.items()}   # 合計 0.5 でも、そろえれば 1位は 0.45
    assert RaceType.of(typed_forecast(doubled, ODDS)).kind == CONFIDENT


def test_直した確率の無い予想は_型を判定できない() -> None:
    before = typed_forecast({}, ODDS)
    found = RaceType.of(before)
    assert not found.judged and found.text() == "型: 判定できない（単勝・複勝・馬連のオッズがそろわない）"
    assert RaceType.of(typed_forecast({}, ODDS, timing="前日")).reason == "当日の予想で判定する"
    typed = TypedForecast.of(before)
    assert typed.marks == {} and typed.top is None and typed.bets.line() == "買い目: なし（単勝・複勝・馬連のオッズがそろわない）"


def test_混戦で期待値1位が線以上なら_その馬が本命で_相手は見立ての順_消は相手に入れない() -> None:
    typed = TypedForecast.of(typed_forecast(EIGHT, EIGHT_ODDS, payout_rate=0.5, top=6, value=1.30, own=VIEW))
    # ◎ は単勝を買う 6、○▲△△ は見立ての順（5・4・1・7）、注 はその次の 3・8（ひもの候補。買い目には入れない）。
    # 2番人気の 2 は見立てで3着以内が8位なので 消（相手に入れない）
    assert typed.marks == {6: "◎", 5: "○", 4: "▲", 1: "△", 7: "△", 3: "注", 8: "注", 2: "消"}
    assert typed.reasons[3] == "ひもの候補（見立て 5位。買い目には入れない）"
    assert typed.top_reason == "単勝 30倍以下の馬の中で期待値がいちばん高い（1.30。単勝を買う馬）"
    assert typed.reasons[2] == "2番人気だが、見立てでは3着以内が 8位"
    assert typed.bets.stakes() == [("単勝", "06", 100), ("馬単", "0605", 100), ("馬単", "0604", 100), ("馬単", "0601", 100), ("馬単", "0607", 100)]
    assert typed.bets.line() == "買い目（合計 500円）: 単勝 6 100円 ／ 馬単 1着流し 6 → 1・4・5・7 各 100円（5点 500円。◎ の期待値 1.30）"
    assert typed.aim == "期待値狙い" and typed.bet_note() == "" and typed.caution == ""


def test_買わないレースも本命は期待値1位で_相手は見立ての順() -> None:
    typed = TypedForecast.of(typed_forecast(EIGHT, EIGHT_ODDS, payout_rate=0.5, top=6, value=1.10, own=VIEW))
    # 期待値1位の 6 は線に届かないので単勝は買わないが、◎ は 6（6番人気）のまま。○▲△△ は見立ての順で、人気の順（1・2・3・4・5）とは違う
    assert typed.marks == {6: "◎", 5: "○", 4: "▲", 1: "△", 7: "△", 3: "注", 8: "注", 2: "消"}
    assert typed.top_reason == "単勝 30倍以下の馬の中で期待値がいちばん高い（1.10。1.20 以上で単勝を買う）"
    assert typed.stakes() == [] and typed.aim == "見送り"
    assert typed.bets.line() == "買い目: なし（期待値1位の 6 の期待値 1.10。1.20 以上で単勝と馬単を買う）"


def test_荒れるは_穴馬の期待値が線以上なら_星の単勝と_星と本命対抗単穴の3連複を買う() -> None:
    # ◎ は単勝を買う 7（期待値 1.40）。☆ は6番人気以下で期待値が 1.10 以上の馬のうち、◎ を除いていちばん高い 8（0.05 × 25 = 1.25）
    typed = TypedForecast.of(typed_forecast(EIGHT, EIGHT_ODDS, payout_rate=0.80, top=7, value=1.40, own=VIEW))
    assert typed.race_type.kind == UPSET and typed.aim == "高配当狙い"
    assert typed.marks == {7: "◎", 5: "○", 4: "▲", 1: "△", 3: "△", 8: "☆", 6: "注", 2: "消"}
    assert typed.reasons[8] == "8番人気で期待値 1.25（6番人気以下で期待値 1.10 以上の馬の中でいちばん高い）"
    assert typed.bets.stakes() == [("単勝", "07", 100), ("馬単", "0705", 100), ("馬単", "0704", 100), ("馬単", "0701", 100), ("馬単", "0703", 100),
                                   ("単勝", "08", 100), ("3連複", "050708", 100), ("3連複", "040708", 100), ("3連複", "040508", 100)]
    star_part = typed.bets.parts[1]
    assert star_part.startswith("単勝 8 100円 ／ 3連複 ") and star_part.endswith("各 100円（4点 400円。☆ の期待値 1.25）")
    # ◎ を買わないレースでも、☆ がいれば ☆ の買い目だけ買う。◎ は期待値1位の 6、☆ は期待値がいちばん高い 7（0.07 × 20 = 1.40）
    skipped = TypedForecast.of(typed_forecast(EIGHT, EIGHT_ODDS, payout_rate=0.80, top=6, value=1.10, own=VIEW))
    assert skipped.marks == {6: "◎", 5: "○", 4: "▲", 1: "△", 3: "△", 7: "☆", 8: "注", 2: "消"}
    assert skipped.bets.stakes() == [("単勝", "07", 100), ("3連複", "050607", 100), ("3連複", "040607", 100), ("3連複", "040507", 100)]
    assert skipped.aim == "高配当狙い"


def test_荒れるで単勝を買わない本命が大穴なら_本命で星の買い方をする() -> None:
    # 期待値1位の 7（7番人気）は 1.15 で単勝の線に届かないが、6番人気以下で期待値がいちばん高い大穴でもある。印は ◎ のままで、
    # ☆ の買い方（単勝と、3連複 ◎−○▲△ の2頭）を ◎ でする
    typed = TypedForecast.of(typed_forecast(EIGHT, EIGHT_ODDS, payout_rate=0.80, top=7, value=1.15, own=VIEW))
    assert typed.marks == {7: "◎", 5: "○", 4: "▲", 1: "△", 3: "△", 8: "注", 6: "注", 2: "消"}
    assert typed.top_reason == "単勝 30倍以下の馬の中で期待値がいちばん高い（1.15。1.20 以上で単勝を買う）。7番人気の大穴なので、単勝と3連複を買う"
    assert typed.bets.stakes() == [("単勝", "07", 100), ("3連複", "040507", 100), ("3連複", "010507", 100), ("3連複", "010407", 100)]
    assert typed.bets.parts[0].endswith("各 100円（4点 400円。◎ の期待値 1.40）") and typed.aim == "高配当狙い"


def test_荒れるで星がいなければ_理由に添える_混戦には星を付けない() -> None:
    cheap = {**EIGHT_ODDS, 6: 8.0, 7: 9.5, 8: 10.0}   # 6番人気以下の期待値は 0.64・0.67・0.50
    typed = TypedForecast.of(typed_forecast(EIGHT, cheap, payout_rate=0.80, top=6, value=1.10, own=VIEW))
    assert "☆" not in typed.marks.values() and typed.stakes() == []
    assert typed.bets.line() == ("買い目: なし（期待値1位の 6 の期待値 1.10。1.20 以上で単勝と馬単を買う。"
                                 "☆（6番人気以下で期待値 1.10 以上の馬）もいない）")
    # 混戦は、期待値の高い穴馬がいても ☆ を付けない（☆ の買い目は荒れるのレースだけで成績を確かめた）
    flat = TypedForecast.of(typed_forecast(EIGHT, EIGHT_ODDS, payout_rate=0.5, top=6, value=1.10, own=VIEW))
    assert "☆" not in flat.marks.values()


def test_自信ありは_勝つ確率の1位と2位で馬単_ほかの印は見立ての順() -> None:
    typed = TypedForecast.of(typed_forecast(EIGHT_CLEAR, EIGHT_ODDS, payout_rate=0.5, own=VIEW))
    # ◎ は勝つ確率1位の 1、○ は2位の 2（馬単の相手）。▲△△ は見立ての順（5・4・7）
    assert typed.race_type.kind == CONFIDENT and typed.top == 1 and typed.top_reason == "勝つ確率がいちばん高い"
    assert typed.marks == {1: "◎", 2: "○", 5: "▲", 4: "△", 7: "△", 3: "注", 8: "注"}
    # 2 は見立てでは低いが、買い目の馬なので 消 にせず、注意の1行にする
    assert typed.caution == "注意: ○ 2 は 2番人気だが、見立てでは3着以内が 8位（買い目の馬なので ○ にした）"
    assert typed.bets.stakes() == [("馬単", "0102", 100)]
    assert typed.bets.line() == "買い目（合計 100円）: 馬単 1→2 100円（◎ の期待値 1.35）"
    low = TypedForecast.of(typed_forecast(EIGHT_CLEAR, {**EIGHT_ODDS, 1: 2.0}, payout_rate=0.5, own=VIEW))   # 0.45 × 2.0 = 0.90
    assert low.stakes() == [] and low.bets.line() == "買い目: なし（◎ の期待値 0.90。1.05 以上で買う）" and low.aim == "見送り"
    assert low.type_line() == "型: 自信あり → 見送り（勝つ確率1位 45%・2番手との差 30ポイント）"


def test_見立ての無い予想は_勝つ確率の順で印を付け_消は付けない() -> None:
    typed = TypedForecast.of(typed_forecast(EIGHT, EIGHT_ODDS, payout_rate=0.5, top=6, value=1.10))
    assert typed.marks == {6: "◎", 1: "○", 2: "▲", 3: "△", 4: "△"}
    # 期待値1位の馬も決められない予想は、◎ も勝つ確率の1位
    unknown = TypedForecast.of(typed_forecast(EIGHT, EIGHT_ODDS, payout_rate=0.5))
    assert unknown.marks == {1: "◎", 2: "○", 3: "▲", 4: "△", 5: "△"} and unknown.top_reason == "勝つ確率がいちばん高い（見立ての無い予想）"


def test_印の無い馬は買わない() -> None:
    for payout_rate, top, value in ((0.5, 6, 1.30), (0.8, 7, 1.40), (0.8, 6, 1.10), (0.5, None, None)):
        typed = TypedForecast.of(typed_forecast(EIGHT, EIGHT_ODDS, payout_rate=payout_rate, top=top, value=value, own=VIEW))
        bought = {int(combo[index:index + 2]) for _, combo, _ in typed.stakes() for index in range(0, len(combo), 2)}
        assert bought <= set(typed.marks) and typed.bet_note() == ""
    # 型を判定できないレースの印は空のまま（前からの印をそのまま使う）
    assert TypeMarks().of(typed_forecast({}, ODDS), RaceType.of(typed_forecast({}, ODDS))).as_dict() == {}
    assert TypeBets.of(typed_forecast({}, ODDS), RaceType.of(typed_forecast({}, ODDS)), TypeMarks().of(typed_forecast({}, ODDS), RaceType.of(typed_forecast({}, ODDS)))).stakes() == []


def test_危険な人気馬の予想の消も_消にして相手から外す() -> None:
    danger = {1: {"mark": "消", "is_danger": True, "mark_reason": "危険な人気馬（1番人気）"}}
    typed = TypedForecast.of(typed_forecast(EIGHT, EIGHT_ODDS, payout_rate=0.5, top=6, value=1.10, own=VIEW, extras=danger))
    # 1番人気の 1 は見立てでは3位だが、危険な人気馬の予想が 消 にしたので 消。2 は見立てで低い人気馬なので 消。相手は残りの見立ての順
    assert typed.marks == {6: "◎", 5: "○", 4: "▲", 7: "△", 3: "△", 8: "注", 1: "消", 2: "消"}
    assert typed.reasons[1] == "危険な人気馬（1番人気）" and typed.reasons[2] == "2番人気だが、見立てでは3着以内が 8位"
    # 自信ありで ◎（勝つ確率1位）が危険な人気馬なら、買い目の馬なので 消 にせず、注意の1行にする
    held = TypedForecast.of(typed_forecast(EIGHT_CLEAR, EIGHT_ODDS, payout_rate=0.5, own=VIEW, extras=danger))
    assert held.top == 1 and 1 not in [number for number, mark in held.marks.items() if mark == "消"]
    assert held.caution == "注意: ◎ 1 は、人気馬の予想では危険な人気馬（買い目の馬なので ◎ にした）"


def test_大荒れの見込みで本命の見立てが低ければ_本命か対抗を含む印の3連複を広く買い_狙いは大荒れ狙い() -> None:
    typed = TypedForecast.of(big_upset(typed_forecast(EIGHT, EIGHT_ODDS, payout_rate=0.5, top=6, value=1.10, own=VIEW)))
    # ◎6 は単勝の線に届かない（型の買い目は無い）。◎6 は見立て 7位で自信がないので、◎か○（5）を含む印の7頭の3連複のうち、割安でない組を除いて買う
    assert typed.marks == {6: "◎", 5: "○", 4: "▲", 1: "△", 7: "△", 3: "注", 8: "注", 2: "消"}
    stakes = typed.stakes()
    assert stakes and stakes == typed.bets.upset_stakes() and not typed.bets.type_bought
    trios = [{int(combo[index:index + 2]) for index in (0, 2, 4)} for _, combo, _ in stakes]
    assert all(ticket == "3連複" for ticket, _, _ in stakes) and all(trio & {5, 6} and trio <= {1, 3, 4, 5, 6, 7, 8} for trio in trios)
    assert typed.bets.parts[0].startswith("3連複 ")
    assert typed.bets.parts[0].endswith("。3連複は大荒れの見込み。◎ は見立て 7位で自信がないので、◎か○を含む印の組を広く（割安でない組は除く））")
    assert typed.aim == "大荒れ狙い" and typed.type_line().startswith("型: 混戦 → 大荒れ狙い（")
    # 注 は、大荒れの見込みのレースでは買い目の相手に入る
    assert typed.reasons[3] == "ひもの候補（見立て 5位。3連複が大荒れの見込みなので、割安な組なら買い目の相手に入れる）"
    assert typed.bet_note() == ""


def test_大荒れの見込みで本命の見立てが2位以内なら_馬連の本命と印の割安な組に絞り_型の買い目とは別の1行() -> None:
    # 期待値1位の 5 は見立て 1位（自信あり）。単勝の線にも届くので、型の買い目（単勝と馬単）と大荒れの買い目（馬連）の2行になる
    typed = TypedForecast.of(big_upset(typed_forecast(EIGHT, EIGHT_ODDS, payout_rate=0.5, top=5, value=1.30, own=VIEW)))
    upset = typed.bets.upset_stakes()
    assert upset and all(ticket == "馬連" and "05" in (combo[:2], combo[2:]) for ticket, combo, _ in upset)
    assert typed.bets.type_bought and len(typed.bets.parts) == 2 and typed.stakes()[-len(upset):] == upset
    assert typed.bets.parts[1].startswith("馬連 ") and "◎ は見立て 1位で自信ありなので、馬連 ◎−印 の割安な組に絞る" in typed.bets.parts[1]
    assert typed.aim == "期待値狙い・大荒れ狙い" and typed.type_line().startswith("型: 混戦 → 期待値狙い・大荒れ狙い（")


def test_大荒れでも超荒れでもないレースは_荒れの買い目を買わず_注は買い目に入れない() -> None:
    plain = {**huge_upset(big_upset(typed_forecast(EIGHT, EIGHT_ODDS, payout_rate=0.5, top=6, value=1.10, own=VIEW)), probability=HUGE_TOP3),
             "trio_upset": "中荒れ"}
    typed = TypedForecast.of(plain)
    assert typed.stakes() == [] and typed.bets.upset_stakes() == [] and typed.bets.huge_stakes() == [] and typed.aim == "見送り"
    assert typed.reasons[3] == "ひもの候補（見立て 5位。買い目には入れない）"


#: 超荒れのテストの、予想の3着以内の確率の置き換え: 3番・4番（人気馬）を複勝オッズより来ると見る（7番・8番は元の値のままで穴）。
HUGE_TOP3 = {3: 0.55, 4: 0.45}


def test_超荒れの見込みで穴がいれば_馬連の穴と強い人気馬と_3連複の穴と本命対抗単穴と全頭を別の行で買い_狙いは超荒れ狙い() -> None:
    typed = TypedForecast.of(huge_upset(typed_forecast(EIGHT, EIGHT_ODDS, payout_rate=0.5, top=6, value=1.10, own=VIEW), probability=HUGE_TOP3))
    assert typed.marks == {6: "◎", 5: "○", 4: "▲", 1: "△", 7: "△", 3: "注", 8: "注", 2: "消"}
    # ◎6 は単勝の線に届かない（型の買い目は無い）。穴は 7・8、強い人気馬は 3・4（2 は消）
    huge = typed.bets.huge_stakes()
    assert huge and huge == typed.stakes() and not typed.bets.type_bought and typed.bets.upset_stakes() == []
    assert [combo for ticket, combo, _ in huge if ticket == "馬連"] == ["0307", "0308", "0407", "0408"]
    assert sum(1 for ticket, _, _ in huge if ticket == "3連複") == 21
    assert len(typed.bets.parts) == 2 and typed.bets.parts[0].startswith("馬連 ") and typed.bets.parts[1].startswith("3連複 ")
    assert typed.bets.parts[0].endswith("各 100円（4点 400円。3連複は超荒れの見込み。穴 7・8（6番人気以下で、予想が複勝オッズより来ると見ている馬）− 強い人気馬）")
    assert typed.bets.parts[1].endswith("各 100円（21点 2,100円。3連複は超荒れの見込み。穴 − ◎○▲ − 消を除いた全頭）")
    assert typed.aim == "超荒れ狙い" and typed.type_line().startswith("型: 混戦 → 超荒れ狙い（")
    # 超荒れの買い目は穴の馬と全頭を使う決まりなので、印の無い馬の注の行には数えない
    assert typed.bets.mark_tickets == () and typed.bet_note() == ""
    assert typed.reasons[3] == "ひもの候補（見立て 5位。3連複が超荒れの見込みなので、穴の馬がいれば、超荒れの買い目の3連複（3頭目は消を除いた全頭）に入る）"


def test_超荒れの見込みでも穴がいなければ買わず_理由を出す() -> None:
    typed = TypedForecast.of(huge_upset(typed_forecast(EIGHT, EIGHT_ODDS, payout_rate=0.5, top=6, value=1.10, own=VIEW),
                                        probability={**HUGE_TOP3, 7: 0.10, 8: 0.10}))
    assert typed.stakes() == [] and typed.aim == "見送り"
    assert typed.bets.reason.endswith("。3連複は超荒れの見込みだが、穴（6番人気以下で、予想が複勝オッズより来ると見ている馬）がいない")


def test_超荒れの見込みで型の買い目もあれば_型の買い目の後ろに超荒れの買い目を並べる() -> None:
    # 期待値1位の 5 の期待値が線に届く（単勝と馬単を買う）。超荒れの買い目はその後ろの2行
    typed = TypedForecast.of(huge_upset(typed_forecast(EIGHT, EIGHT_ODDS, payout_rate=0.5, top=5, value=1.30, own=VIEW), probability=HUGE_TOP3))
    huge = typed.bets.huge_stakes()
    assert typed.bets.type_bought and len(typed.bets.parts) == 3 and typed.stakes()[-len(huge):] == huge
    assert typed.bets.mark_tickets == tuple(typed.stakes()[:-len(huge)])
    assert typed.aim == "期待値狙い・超荒れ狙い"
