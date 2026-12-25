"""レースの型（``RaceType``）と、型ごとの印（``TypeMarks``）・買い目（``TypeBets``）を1つにまとめた ``TypedForecast`` のテスト。値は架空。"""

from __future__ import annotations

from 今週の予想.combo_bargain import ComboBargain
from 今週の予想.race_type import HIT, UPSET, VALUE, RaceType
from 今週の予想.race_forecaster import RaceForecaster
from 今週の予想.stakes_combo_pick import DANGER_DROPPED, NO_CANDIDATES, ONLY_DANGERS
from 今週の予想.tests.typed_sample import big_upset, huge_upset, stakes_tickets, typed_forecast
from 今週の予想.type_bets import EXACTA_LINE, HIT_REASON, HIT_STAKES_NOTE
from 今週の予想.type_marks import star_of
from 今週の予想.typed_forecast import TypedForecast

#: 8頭のレース。人気は馬番の順（1番が1番人気）。期待値（直した1着の確率 × 単勝オッズ）は 7番 1.40・8番 1.25、ほかは 1.00 未満。
EIGHT = {1: 0.22, 2: 0.20, 3: 0.16, 4: 0.12, 5: 0.10, 6: 0.08, 7: 0.07, 8: 0.05}
EIGHT_ODDS = {1: 3.0, 2: 3.5, 3: 5.0, 4: 7.0, 5: 9.0, 6: 12.0, 7: 20.0, 8: 25.0}
#: 見立て（1着の確率, 3着以内の確率）: 順は 5・4・1・7・3・8・6・2。2番人気の 2 は見立てで最下位（重い印にしない）。
VIEW = {5: (0.25, 0.60), 4: (0.20, 0.50), 1: (0.15, 0.45), 7: (0.12, 0.40), 3: (0.10, 0.35), 8: (0.08, 0.25), 6: (0.06, 0.20), 2: (0.04, 0.15)}
#: 見立てが人気と同じ順（疑う馬がいない）。
PLAIN = {number: (0.30 - 0.03 * number, 0.70 - 0.07 * number) for number in EIGHT}
#: 危険な人気馬の予想が線以上の1番人気（1着の予想は市場の見立てより低い）。
FLAGGED = {"danger_score": 0.15, "danger_line": 0.12, "out_probability": 0.45, "market_out": 0.30, "win_probability": 0.20, "market_win": 0.30}
#: ◎ の 7 を大穴（単勝 23倍で期待値 1.15）にするときの直した1着の確率（8 は 25倍で期待値 1.00 にして、☆ にしない）。
LONGSHOT_TOP = {**EIGHT, 7: 0.05, 8: 0.04}
#: 超荒れのテストの、予想の3着以内の確率の置き換え: 1〜4番（人気馬）を複勝オッズ並みかそれ以上に見る（7番・8番は元の値のままで穴）。
HUGE_TOP3 = {1: 0.70, 2: 0.60, 3: 0.55, 4: 0.45}
#: ◎ 7 の買い目（単勝・複勝・馬単4点・3連単20点）の、精算に使う並びの先頭。
TOP_HEAD = [("単勝", "07", 1000), ("複勝", "07", 1000), ("馬単", "0705", 500), ("馬単", "0704", 500), ("馬単", "0701", 500), ("馬単", "0703", 500)]


def test_型は_的中狙い_高配当狙い_期待値狙い_の順に先に当てはまったものに決める() -> None:
    strong = typed_forecast(EIGHT, EIGHT_ODDS, own=PLAIN, top3={1: 0.72, 2: 0.61}, level="大荒れ")
    found = RaceType.of(strong)          # 荒れる見込みでも、人気上位が強ければ的中狙い
    assert found.kind == HIT and found.strong == (1, 2) and abs(found.heads_rate - 1.33) < 1e-9
    assert found.text(bought=False) == ("型: 的中狙い → 見送り（1・2番人気の 1・2 の3着以内の確率の合計 1.33（1.30 以上）。"
                                        "人気上位で決まる見込みで、配当が見合わないので買い目は出さない）")
    assert RaceType.of(typed_forecast(EIGHT, EIGHT_ODDS, own=PLAIN, top3={1: 0.70, 2: 0.59})).kind == VALUE          # 合計 1.29 は線に届かない
    solo = RaceType.of(typed_forecast(EIGHT, EIGHT_ODDS, own=PLAIN, top3={1: 0.80}))
    assert solo.kind == HIT and solo.strong == (1,)
    assert solo.text(bought=False).startswith("型: 的中狙い → 見送り（1番人気の 1 の3着以内の確率 80%（75% 以上）。")
    for level, kind in (("大荒れ", UPSET), ("超荒れ", UPSET), ("中荒れ", VALUE), ("固い", VALUE), (None, VALUE)):
        assert RaceType.of(typed_forecast(EIGHT, EIGHT_ODDS, own=PLAIN, level=level)).kind == kind
    plain = RaceType.of(typed_forecast(EIGHT, EIGHT_ODDS, own=PLAIN, level="中荒れ"))
    assert plain.text() == "型: 期待値狙い（1・2番人気の3着以内の確率の合計 0.57・3連複は中荒れの見込み）"
    assert plain.text(bought=False) == "型: 期待値狙い → 見送り（1・2番人気の3着以内の確率の合計 0.57・3連複は中荒れの見込み）"


def test_人気上位に消か注の馬がいれば_的中狙いにしない_確率は消を除いて出し直す() -> None:
    strong = {1: 0.50, 2: 0.85}          # 1・2番人気の合計 1.35（何も疑わなければ的中狙い）
    assert RaceType.of(typed_forecast(EIGHT, EIGHT_ODDS, own=PLAIN, top3=strong)).kind == HIT
    assert RaceType.of(typed_forecast(EIGHT, EIGHT_ODDS, own=PLAIN, top3=strong, extras={2: FLAGGED})).kind == VALUE          # 2番人気が 消
    revived = {2: {**FLAGGED, "win_probability": 0.32}}
    assert RaceType.of(typed_forecast(EIGHT, EIGHT_ODDS, own=PLAIN, top3=strong, extras=revived)).kind == VALUE          # 2番人気が 注 止まり
    assert RaceType.of(typed_forecast(EIGHT, EIGHT_ODDS, own=VIEW, top3=strong)).kind == VALUE          # 2番人気は見立てが低く 注 止まり
    # 3番人気の 3 を 消 にすると、3 の3着以内の確率（0.27）を残りに配るので、1・2番人気の合計が上がる（1.29 → 1.43）
    close = {1: 0.70, 2: 0.59}
    assert RaceType.of(typed_forecast(EIGHT, EIGHT_ODDS, own=PLAIN, top3=close)).kind == VALUE
    lifted = RaceType.of(typed_forecast(EIGHT, EIGHT_ODDS, own=PLAIN, top3=close, extras={3: FLAGGED}))
    assert lifted.kind == HIT and 1.42 < lifted.heads_rate < 1.44


def test_直した確率の無い予想は_型を判定できない() -> None:
    before = typed_forecast({}, EIGHT_ODDS)
    found = RaceType.of(before)
    assert not found.judged and found.text() == "型: 判定できない（単勝・複勝・馬連のオッズがそろわない）"
    assert RaceType.of(typed_forecast({}, EIGHT_ODDS, timing="前日")).reason == "当日の予想で判定する"
    typed = TypedForecast.of(before)
    assert typed.marks == {} and typed.top is None and typed.bets.line() == "買い目: なし（単勝・複勝・馬連のオッズがそろわない）"


def test_本命は期待値1位_相手は見立ての順_疑った馬は注_本命の期待値が線以上なら単勝と複勝と馬単と3連単() -> None:
    typed = TypedForecast.of(typed_forecast(EIGHT, EIGHT_ODDS, own=VIEW))
    # ◎ は期待値1位の 7（1.40）、☆ は ◎ を除いて期待値のいちばん高い 8（1.25）、○▲△△ は見立ての順（5・4・1・3）。
    # 2番人気の 2 は見立ての3着以内が8位なので 注 止まり。注 のもう1頭は見立ての順で次の 6
    assert typed.marks == {7: "◎", 5: "○", 4: "▲", 1: "△", 3: "△", 8: "☆", 2: "注", 6: "注"}
    assert typed.top_reason == "単勝 30倍以下の馬の中で期待値がいちばん高い（1.40。◎ の買い目を買う）"
    assert typed.reasons[8] == "単勝 25.0倍（8番人気）で期待値 1.25（単勝 20倍以上で期待値 1.10 以上の馬の中でいちばん高い）"
    assert typed.reasons[2] == "2番人気だが、見立てでは3着以内が 8位なので、相手の重い印にしない（ひもに残す）"
    assert typed.reasons[6] == "ひもの候補（見立て 7位。◎ の3連単の3着に入れる）"
    stakes = typed.stakes()
    assert stakes[:6] == TOP_HEAD
    trifectas = [combo for ticket, combo, yen in stakes if ticket == "3連単" and yen == 100]
    assert len(trifectas) == 20 and all(combo[:2] == "07" and combo[2:4] in ("05", "04", "01", "03") for combo in trifectas)
    assert {combo[4:] for combo in trifectas} == {"05", "04", "01", "03", "02", "06"}          # 3着には 注 の 2・6 も入れる
    assert stakes[26:] == [("単勝", "08", 300), ("複勝", "08", 500), ("3連複", "050708", 300), ("3連複", "040708", 300), ("3連複", "040508", 300)]
    assert typed.bets.parts == (
        "単勝 7 1,000円 ／ 複勝 7 1,000円 ／ 馬単 1着流し 7 → 1・3・4・5 各 500円 ／ "
        "3連単 フォーメーション 1着 7 → 2着 1・3・4・5 → 3着 1・2・3・4・5・6 各 100円（26点 6,000円。◎ の期待値 1.40）",
        "単勝 8 300円 ／ 複勝 8 500円 ／ 3連複 軸1頭流し 軸 8 − 相手 4・5・7 各 300円（5点 1,700円。☆ の期待値 1.25）")
    assert typed.bets.yen == 7700 and typed.bets.type_bought and typed.aim == "期待値狙い" and typed.bet_note() == ""
    assert typed.type_line() == "型: 期待値狙い（1・2番人気に 消 か 注 の馬がいる・3連複の荒れ具合の予測が無い）"


def test_本命の馬単は_割安さが線に届かない組を除き_理由に書く() -> None:
    # 単勝オッズから見た勝率（market_win）があるので割安さを出せる。相手 5・4・1・3 のうち、線に届かない組だけを馬単から除く
    # 1 は、直した確率も見立ても市場よりずっと低い相手
    base = typed_forecast({**EIGHT, 1: 0.10}, EIGHT_ODDS, own={**VIEW, 7: (0.05, 0.40)})
    forecast = {**big_upset(base), "trio_upset": None}
    typed, bargain = TypedForecast.of(forecast), ComboBargain.of(forecast)
    exactas = [combo for ticket, combo, _ in typed.stakes() if ticket == "馬単"]
    mates = [number for number, mark in typed.marks.items() if mark in ("○", "▲", "△")]
    kept = {f"07{mate:02d}" for mate in mates if bargain.ordered_ratio((7, mate)) >= EXACTA_LINE}
    assert set(exactas) == kept and 0 < len(kept) < len(mates)
    assert "0701" not in exactas and "7→1" in typed.bets.line() and "割安でないので除く" in typed.bets.line()
    # 単勝・複勝・3連単は変えない
    assert typed.stakes()[:2] == TOP_HEAD[:2] and sum(ticket == "3連単" for ticket, _, _ in typed.stakes()) == 20


def test_消にした馬は_印にも買い目にも入らない() -> None:
    typed = TypedForecast.of(typed_forecast(EIGHT, EIGHT_ODDS, own=VIEW, extras={1: FLAGGED}))
    assert typed.marks == {7: "◎", 5: "○", 4: "▲", 3: "△", 6: "△", 8: "☆", 2: "注", 1: "消"}
    assert typed.reasons[1].startswith("危険な人気馬（1番人気）。")
    assert all("01" not in (combo[index:index + 2] for index in range(0, len(combo), 2)) for _, combo, _ in typed.stakes())
    # 期待値1位の馬が 消 なら、◎ は 消 を除いた中の期待値1位
    flagged_top = TypedForecast.of(typed_forecast(EIGHT, EIGHT_ODDS, own=VIEW, extras={7: {**FLAGGED, "danger_line": 0.04}}))
    assert flagged_top.marks[7] == "消" and flagged_top.top == 8


def test_AIが消したが取り消した馬は注止まり_本命にも相手にも大穴にもしない() -> None:
    typed = TypedForecast.of(typed_forecast(EIGHT, EIGHT_ODDS, own=VIEW, extras={1: {**FLAGGED, "win_probability": 0.32}}))
    assert typed.marks == {7: "◎", 5: "○", 4: "▲", 3: "△", 6: "△", 8: "☆", 1: "注", 2: "注"}          # 疑った馬が2頭いれば、注 はその2頭
    assert typed.reasons[1] == "AI（危険な人気馬の予想）では消だったが、1着の予想（32.0%）が市場の見立て（30.0%）以上なので、ひもに残す"
    # 期待値1位の馬が取り消した馬なら、◎ は次の馬（取り消した馬は 注 のまま）
    revived_top = TypedForecast.of(typed_forecast(EIGHT, EIGHT_ODDS, own=VIEW, extras={7: {**FLAGGED, "danger_line": 0.04, "win_probability": 0.32}}))
    assert revived_top.marks[7] == "注" and revived_top.top == 8


def test_的中狙いは_人気上位の強い馬が本命と対抗で_買い目は出さない() -> None:
    typed = TypedForecast.of(typed_forecast(EIGHT, EIGHT_ODDS, own=PLAIN, top3={1: 0.72, 2: 0.61}))
    assert typed.marks == {1: "◎", 2: "○", 3: "▲", 4: "△", 5: "△", 6: "注", 7: "注"}
    assert typed.top_reason == "人気上位の強い馬の中で、勝つ確率がいちばん高い"
    assert typed.stakes() == [] and typed.aim == "見送り"
    assert typed.bets.line() == "買い目: なし（的中狙いのレースは、人気上位で決まる見込みで配当が見合わないので、買い目を出さない）"
    assert typed.reasons[6] == "ひもの候補（見立て 6位。このレースの買い目には入れない）"
    # 期待値の高い大穴（7・8）がいても、的中狙いのレースは ☆ を付けない
    assert "☆" not in typed.marks.values()


def test_本命の期待値が線に届かなければ本命の買い目は無く_本命が大穴なら本命で大穴の買い方をする() -> None:
    # 7 の期待値 1.15（単勝 23倍・7番人気）: ◎ の買い目の線（1.20）には届かないが、☆ の線（単勝 20倍以上・期待値 1.10 以上）の大穴
    typed = TypedForecast.of(typed_forecast(LONGSHOT_TOP, {**EIGHT_ODDS, 7: 23.0}, own=VIEW))
    assert typed.marks == {7: "◎", 5: "○", 4: "▲", 1: "△", 3: "△", 2: "注", 8: "注"}
    assert typed.top_reason == ("単勝 30倍以下の馬の中で期待値がいちばん高い（1.15。1.20 以上で ◎ の買い目を買う）。"
                                "単勝 23.0倍（7番人気）の大穴なので、単勝・複勝と3連複を買う")
    assert typed.stakes() == [("単勝", "07", 300), ("複勝", "07", 500), ("3連複", "040507", 300), ("3連複", "010507", 300), ("3連複", "010407", 300)]
    assert typed.bets.line() == "買い目（合計 1,700円）: 単勝 7 300円 ／ 複勝 7 500円 ／ 3連複 軸1頭流し 軸 7 − 相手 1・4・5 各 300円（5点 1,700円。◎ の期待値 1.15）"
    # 期待値 1.05（線に届かず、☆ の期待値の線にも届かない）なら買わない
    none = TypedForecast.of(typed_forecast(EIGHT, {**EIGHT_ODDS, 7: 15.0, 8: 20.0}, own=VIEW))
    assert none.top == 7 and none.stakes() == [] and none.aim == "見送り"
    assert none.bets.line() == "買い目: なし（◎ 7 の期待値 1.05。1.20 以上で ◎ の買い目を買う。☆（単勝 20倍以上で期待値 1.10 以上の馬）もいない）"
    assert none.type_line().startswith("型: 期待値狙い → 見送り（")


def test_大穴は単勝20倍以上の馬だけ_人気が低くても20倍に届かない馬は大穴にしない() -> None:
    # 7 は 7番人気で期待値 1.16 だが、単勝 16.5倍で大穴の線（20倍）に届かない。◎ の買い目の線（1.20）にも届かないので何も買わない
    typed = TypedForecast.of(typed_forecast(EIGHT, {**EIGHT_ODDS, 7: 16.5, 8: 20.0}, own=VIEW))
    assert typed.top == 7 and "☆" not in typed.marks.values() and typed.stakes() == []
    assert typed.bets.line() == "買い目: なし（◎ 7 の期待値 1.16。1.20 以上で ◎ の買い目を買う。☆（単勝 20倍以上で期待値 1.10 以上の馬）もいない）"
    # ☆ は人気の順位を見ずに単勝オッズで選ぶ。20倍ちょうどは大穴（線は 20倍以上）で、期待値 1.10 に届かない馬と除いた馬は選ばない
    values, odds = {3: 1.30, 5: 1.50, 6: 1.20, 9: 1.15}, {3: 21.0, 5: 19.9, 6: 20.0, 9: 120.0}
    assert star_of(values, odds, ()) == 3          # 5 は期待値がいちばん高いが 19.9倍で大穴でない
    assert star_of(values, odds, (3,)) == 6
    assert star_of({**values, 6: 1.05}, odds, (3,)) == 9
    assert star_of(values, odds, (3, 6, 9)) is None


def test_見送りのロジックに当たるレースは_印の理由にも見送りと書き_買い目の文と食い違わない() -> None:
    # G1: 期待値 1.40 の ◎ 7 も ☆ 8 も買わない。◎ の理由は「買う」と言わず、注 の理由も ◎ の3連単に触れない
    graded = TypedForecast.of(typed_forecast(EIGHT, EIGHT_ODDS, own=VIEW, klass="G1"))
    assert graded.top_reason == "単勝 30倍以下の馬の中で期待値がいちばん高い（1.40。1.20 以上だが、◎ の買い目は見送り）"
    assert graded.reasons[6] == "ひもの候補（見立て 7位。このレースの買い目には入れない）"
    assert graded.bets.line() == f"買い目: なし（◎ と ☆ の買い目は見送り（オープン以上のレース（G1）で、◎ が勝ち切りにくい）。{NO_CANDIDATES}）"
    # 展開: ◎ の買い目だけ見送り、☆ の買い目は買う
    slow = TypedForecast.of(typed_forecast(EIGHT, EIGHT_ODDS, own=VIEW, styles={1: "逃げ", **{number: "差し" for number in range(2, 9)}}))
    assert slow.top_reason.endswith("（1.40。1.20 以上だが、◎ の買い目は見送り）") and [ticket for ticket, _, _ in slow.stakes()][:2] == ["単勝", "複勝"]
    assert slow.stakes()[0] == ("単勝", "08", 300) and slow.bet_note().startswith("※ ◎ の買い目は見送り（逃げ・先行が 1頭")
    # ◎ 自身が大穴（☆ の印は無い）でクラスの見送りに当たるレースは、「☆ の買い目」と言わない
    longshot = TypedForecast.of(typed_forecast(LONGSHOT_TOP, {**EIGHT_ODDS, 7: 23.0}, own=VIEW, klass="オープン"))
    assert longshot.top_reason == ("単勝 30倍以下の馬の中で期待値がいちばん高い（1.15。1.20 以上で ◎ の買い目を買う）。"
                                   "単勝 23.0倍（7番人気）の大穴だが、単勝・複勝と3連複は見送り")
    assert longshot.bets.line() == ("買い目: なし（◎ の大穴の買い目（単勝・複勝と3連複）は見送り"
                                    "（オープン以上のレース（オープン）で、◎ が勝ち切りにくい））")


def test_型の行の荒れ具合は_固いのときだけ言い方を変える() -> None:
    solid = TypedForecast.of(typed_forecast(EIGHT, EIGHT_ODDS, own=PLAIN, level="固い"))
    assert solid.type_line().endswith("・3連複は固い見込み）")
    middle = TypedForecast.of(typed_forecast(EIGHT, EIGHT_ODDS, own=PLAIN, level="中荒れ"))
    assert middle.type_line().endswith("・3連複は中荒れの見込み）")


def test_単勝30倍を超える馬は_期待値が1位でも本命にしない() -> None:
    typed = TypedForecast.of(typed_forecast(EIGHT, {**EIGHT_ODDS, 8: 40.0}, own=VIEW))          # 8 の期待値 2.00（40倍）
    assert typed.top == 7 and typed.marks[8] == "☆"


def test_展開の見送りは本命の買い目だけを外し_クラスの見送りは本命と大穴の買い目を外す() -> None:
    slow = {7: "差し", 1: "逃げ", 2: "差し", 3: "追込"}
    pace = TypedForecast.of(typed_forecast(EIGHT, EIGHT_ODDS, own=VIEW, styles=slow))
    assert [ticket for ticket, _, _ in pace.stakes()] == ["単勝", "複勝", "3連複", "3連複", "3連複"] and pace.bets.yen == 1700
    assert pace.bet_note() == "※ ◎ の買い目は見送り（逃げ・先行が 1頭（頭数の 12%）と少なく、ペースが遅くなりそうで、◎ が差し）"
    assert pace.marks[7] == "◎"          # 印は変えない
    # 予想に推定脚質が残っていなければ（前の版）、渡された推定脚質で判定する
    assert TypedForecast.of(typed_forecast(EIGHT, EIGHT_ODDS, own=VIEW), slow).bets.yen == 1700
    graded = TypedForecast.of(typed_forecast(EIGHT, EIGHT_ODDS, own=VIEW, klass="G3"))
    assert graded.stakes() == [] and graded.aim == "勝負"
    assert graded.type_line().startswith("型: 期待値狙い → 勝負（重賞。")
    assert graded.bets.line() == f"買い目: なし（◎ と ☆ の買い目は見送り（オープン以上のレース（G3）で、◎ が勝ち切りにくい）。{NO_CANDIDATES}）"


def test_大荒れの見込みで本命の見立てが低ければ_本命か対抗を含む印の3連複を別の行で買う() -> None:
    typed = TypedForecast.of(big_upset(typed_forecast(EIGHT, EIGHT_ODDS, own=VIEW)))
    # ◎7 は見立て 4位。◎か○（5）を含む、印の7頭（◎○▲△△注注）の3連複のうち、大穴（単勝 20倍以上）が入り、割安さが 1.3 以上の組を買う。
    # 印の7頭の中の大穴は ◎ の 7（20倍）だけなので、どの組も 7 を含む（○ の 5 を含んでも、7 の無い組は買わない）。☆ の 8 は相手に入れない
    assert typed.race_type.kind == UPSET and typed.aim == "高配当狙い"
    upset = typed.bets.upset_stakes()
    assert upset and typed.stakes()[-len(upset):] == upset and typed.bets.type_bought
    trios = [{int(combo[index:index + 2]) for index in (0, 2, 4)} for _, combo, _ in upset]
    assert all(ticket == "3連複" and yen == 100 for ticket, _, yen in upset) and all(7 in trio and trio <= {1, 2, 3, 4, 5, 6, 7} for trio in trios)
    assert len(typed.bets.parts) == 3 and typed.bets.parts[2].startswith("3連複 ")
    assert typed.bets.parts[2].endswith("。3連複は大荒れの見込み。◎ は見立て 4位なので、◎か○を含む印の組のうち、大穴（単勝 20倍以上）が入る組（割安さ 1.3 未満の組は除く））")
    assert typed.type_line() == "型: 高配当狙い（1・2番人気に 消 か 注 の馬がいる・3連複は大荒れの見込み）"
    assert typed.reasons[6] == ("ひもの候補（見立て 7位。◎ の3連単の3着に入れる。3連複が大荒れの見込みなので、割安で大穴（単勝 20倍以上の馬）の入る組なら、"
                                "大荒れの買い目の相手に入れる）")
    # クラスの見送りに当たっても、大荒れの買い目は買う
    graded = TypedForecast.of(big_upset(typed_forecast(EIGHT, EIGHT_ODDS, own=VIEW, klass="G1")))
    assert graded.stakes() == upset and not graded.bets.type_bought
    assert graded.bet_note() == f"※ ◎ と ☆ の買い目は見送り（オープン以上のレース（G1）で、◎ が勝ち切りにくい）。{NO_CANDIDATES}"


def test_大荒れの見込みでも本命が見立てで2位以内なら_大荒れの買い目は買わず_理由を添える() -> None:
    # 期待値1位は 5（1.40）で、見立てでも 1位
    typed = TypedForecast.of(big_upset(typed_forecast(EIGHT, {**EIGHT_ODDS, 5: 14.0, 7: 13.0, 8: 15.0}, own=VIEW)))
    assert typed.top == 5 and typed.bets.upset_stakes() == [] and typed.bets.type_bought
    assert typed.bet_note() == "※ 3連複は大荒れの見込みだが、◎ が見立てでも 1位のレースは、大荒れの買い目を買わない"


def test_超荒れの見込みで穴がいれば_3連複の穴と本命対抗単穴と単勝20から100倍の大穴を_いちばん後ろの行で買う() -> None:
    typed = TypedForecast.of(huge_upset(typed_forecast(EIGHT, EIGHT_ODDS, own=VIEW), probability=HUGE_TOP3))
    assert typed.marks == {7: "◎", 5: "○", 4: "▲", 1: "△", 3: "△", 8: "☆", 2: "注", 6: "注"}
    # 穴は 7・8（6番人気以下で予想が複勝オッズより上）、◎○▲ は 7・5・4、3頭目は単勝 20〜100倍の 7（20倍）・8（25倍）。
    # 3頭が別の馬の組は 4-7-8 と 5-7-8 だけ。20倍に届かない馬（1〜6）は3頭目にしない
    huge = typed.bets.huge_stakes()
    assert huge and typed.stakes()[-len(huge):] == huge and typed.bets.upset_stakes() == []
    assert huge == [("3連複", "040708", 100), ("3連複", "050708", 100)]
    assert len(typed.bets.parts) == 3
    assert typed.bets.parts[2] == ("3連複 軸2頭流し 軸 7・8 − 相手 4・5 各 100円（2点 200円。3連複は超荒れの見込み。"
                                   "穴 7・8（6番人気以下で、予想が複勝オッズより来ると見ている馬）− ◎○▲ − 単勝 20〜100倍の大穴）")
    # 超荒れの買い目は穴の馬と印の有無を問わない大穴を使う決まりなので、印の無い馬の知らせには数えない
    assert typed.bets.mark_tickets == tuple(typed.stakes()[:-len(huge)]) and typed.bet_note() == ""
    assert typed.aim == "高配当狙い" and typed.type_line().endswith("・3連複は超荒れの見込み）")
    # 注 の理由: 単勝 20〜100倍の 注 だけ、超荒れの買い目の3頭目に入ると書く（8 を 注 にするため、8 の期待値を ☆ の線より下げる）
    noted = TypedForecast.of(huge_upset(typed_forecast({**EIGHT, 8: 0.04}, EIGHT_ODDS, own=VIEW), probability=HUGE_TOP3))
    assert noted.marks[8] == "注" and noted.reasons[8] == ("ひもの候補（見立て 6位。◎ の3連単の3着に入れる。3連複が超荒れの見込みで、"
                                                          "単勝 20〜100倍の大穴なので、穴の馬がいれば、超荒れの買い目の3連複の3頭目に入る）")
    assert typed.reasons[6] == "ひもの候補（見立て 7位。◎ の3連単の3着に入れる）"          # 6（12倍）は3頭目に入らない


def test_超荒れの見込みで穴がいても_3頭目にする大穴がいなければ_超荒れの買い目は買わず理由を出す() -> None:
    typed = TypedForecast.of(huge_upset(typed_forecast(EIGHT, {**EIGHT_ODDS, 7: 15.0, 8: 19.0}, own=VIEW), probability=HUGE_TOP3))
    assert typed.stakes() == [] and typed.aim == "見送り"
    assert typed.bets.reason.endswith("。3連複は超荒れの見込みだが、穴と ◎○▲ のほかに、3頭目にする単勝 20〜100倍の大穴がいない")


def test_超荒れの見込みでも穴がいなければ_超荒れの買い目は買わず_理由を出す() -> None:
    typed = TypedForecast.of(huge_upset(typed_forecast(EIGHT, {**EIGHT_ODDS, 7: 15.0, 8: 20.0}, own=VIEW), probability={**HUGE_TOP3, 7: 0.10, 8: 0.05}))
    assert typed.stakes() == [] and typed.aim == "見送り"
    assert typed.bets.reason.endswith("。3連複は超荒れの見込みだが、穴（6番人気以下で、予想が複勝オッズより来ると見ている馬）がいない")


def test_見立ての無い予想は_相手を勝つ確率の順にする() -> None:
    typed = TypedForecast.of(typed_forecast(EIGHT, EIGHT_ODDS))
    assert typed.marks == {7: "◎", 1: "○", 2: "▲", 3: "△", 4: "△", 8: "☆", 5: "注", 6: "注"}


def test_型を判定できない予想は_消を除いた見立ての順の印で_買い目は無い() -> None:
    before = {**typed_forecast(EIGHT, EIGHT_ODDS, own=VIEW, timing="前日", extras={5: {**FLAGGED, "danger_line": 0.04}}), "public_rule": None}
    typed = TypedForecast.of(before)
    # 見立ての順は 5・4・1・7・3・8・6・2。見立て1位の 5 は AI が消したので、◎ は次の 4
    assert typed.marks == {4: "◎", 1: "○", 7: "▲", 3: "△", 8: "△", 2: "注", 6: "注", 5: "消"}
    assert typed.top_reason == "見立て（オッズを見ない予想）の1位" and typed.stakes() == [] and typed.aim == ""
    assert typed.type_line() == "型: 判定できない（当日の予想で判定する）"

#: 重賞の買い目の候補: 3連複 1-2-3（期待値 1.30）・2-3-4（1.10）と、3連単 2→3→4（1.50）。
STAKES = stakes_tickets({(1, 2, 3): 1.30, (2, 3, 4): 1.10}, {(2, 3, 4): 1.50})


def test_平地の重賞は_的中狙いでも_重賞の買い目だけを出す() -> None:
    typed = TypedForecast.of(typed_forecast(EIGHT, EIGHT_ODDS, own=PLAIN, top3={1: 0.72, 2: 0.61}, klass="G3", tickets=STAKES))
    assert typed.race_type.kind == HIT and typed.aim == "勝負"
    assert typed.stakes() == [("3連複", "010203", 200), ("3連複", "020304", 200), ("3連単", "020304", 100)]
    assert typed.bets.graded_stakes() == typed.stakes() and not typed.bets.type_bought and typed.bets.yen == 500
    assert len(typed.bets.parts) == 2 and typed.bets.parts[0].startswith("3連複 ") and typed.bets.parts[1].startswith("3連単 ")
    assert typed.bets.parts[0].endswith("各 200円（2点 400円。重賞の買い目。組の期待値 1.10〜1.30）")
    assert typed.bets.parts[1].endswith("各 100円（1点 100円。重賞の買い目。組の期待値 1.50）")
    # 型の行は「見送り」と言わず、印の買い目を出さないことだけを言う。印の無い馬が入っていても知らせない（組の期待値で選ぶ買い目なので）
    assert typed.type_line() == ("型: 的中狙い → 勝負（重賞。1・2番人気の 1・2 の3着以内の確率の合計 1.33（1.30 以上）。"
                                 "人気上位で決まる見込みで、配当が見合わないので印の買い目は出さない）")
    assert typed.bet_note() == f"※ {HIT_STAKES_NOTE}"
    # 重賞でない的中狙いのレースは、候補があっても買い目を出さない。候補の無い重賞は、その理由も添える
    plain = TypedForecast.of(typed_forecast(EIGHT, EIGHT_ODDS, own=PLAIN, top3={1: 0.72, 2: 0.61}, tickets=STAKES))
    assert plain.stakes() == [] and plain.bets.line() == f"買い目: なし（{HIT_REASON}）"
    empty = TypedForecast.of(typed_forecast(EIGHT, EIGHT_ODDS, own=PLAIN, top3={1: 0.72, 2: 0.61}, klass="G3"))
    assert empty.stakes() == [] and empty.aim == "勝負" and empty.bets.line() == f"買い目: なし（{HIT_REASON}。{NO_CANDIDATES}）"
    assert empty.type_line().startswith("型: 的中狙い → 勝負（重賞。")


def test_平地の重賞は_期待値狙いと高配当狙いでも_重賞の買い目をいちばん後ろの行で足す() -> None:
    # G1 なので ◎ と ☆ の買い目は見送り（クラスのロジック）。重賞の買い目は見送らない
    graded = TypedForecast.of(typed_forecast(EIGHT, EIGHT_ODDS, own=VIEW, klass="G1", tickets=STAKES))
    assert graded.stakes() == graded.bets.graded_stakes() == [("3連複", "010203", 200), ("3連複", "020304", 200), ("3連単", "020304", 100)]
    assert graded.aim == "勝負" and not graded.bets.type_bought
    assert graded.bet_note() == "※ ◎ と ☆ の買い目は見送り（オープン以上のレース（G1）で、◎ が勝ち切りにくい）"
    # 大荒れの買い目も買うレースは、大荒れの買い目のあとに重賞の買い目
    upset = TypedForecast.of(big_upset(typed_forecast(EIGHT, EIGHT_ODDS, own=VIEW, klass="G1", tickets=STAKES)))
    assert upset.race_type.kind == UPSET and upset.aim == "勝負"
    assert upset.bets.upset_stakes() and upset.stakes() == [*upset.bets.upset_stakes(), *upset.bets.graded_stakes()]
    assert upset.bets.mark_tickets == tuple(upset.bets.upset_stakes())


def test_重賞の買い目は_消の馬を含む組を買わない() -> None:
    # 1番人気の 1 が 消: 1 を含む 3連複 1-2-3 は買わない
    typed = TypedForecast.of(typed_forecast(EIGHT, EIGHT_ODDS, own=VIEW, klass="G2", extras={1: FLAGGED}, tickets=STAKES))
    assert typed.marks[1] == "消" and typed.bets.graded_stakes() == [("3連複", "020304", 200), ("3連単", "020304", 100)]
    only = stakes_tickets({(1, 2, 3): 1.30}, {(1, 2, 3): 1.20})
    none = TypedForecast.of(typed_forecast(EIGHT, EIGHT_ODDS, own=VIEW, klass="G2", extras={1: FLAGGED}, tickets=only))
    assert none.stakes() == [] and none.bets.line().endswith(f"。{ONLY_DANGERS}）")

def test_予想を作るときに_重賞の買い目は_選んだ組と消の馬を含むので飛ばした組だけを残す() -> None:
    forecast = typed_forecast(EIGHT, EIGHT_ODDS, own=VIEW, klass="G2", extras={1: FLAGGED}, tickets=STAKES)
    kept = RaceForecaster._with_stakes_chosen(forecast)
    assert [(ticket["rule"], ticket["combo"], ticket["dropped"]) for ticket in kept["tickets"]] == [
        ("3連複（重賞）", "010203", DANGER_DROPPED), ("3連複（重賞）", "020304", ""), ("3連単（重賞）", "020304", "")]
    # 残した予想から読み直しても、通知の買い目は同じ
    assert TypedForecast.of(kept).bets.graded_stakes() == TypedForecast.of(forecast).bets.graded_stakes() == [("3連複", "020304", 200), ("3連単", "020304", 100)]
    # 重賞でない予想は、そのまま返す
    plain = typed_forecast(EIGHT, EIGHT_ODDS, own=VIEW, tickets=STAKES)
    assert RaceForecaster._with_stakes_chosen(plain) is plain
