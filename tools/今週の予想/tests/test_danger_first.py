"""DangerFirst（最初に 消 を決める）と TypeSkip（型の買い目の見送り）のテスト。値は架空。"""

from __future__ import annotations

from 今週の予想.danger_first import DangerFirst
from 今週の予想.tests.typed_sample import PLACE_ODDS, huge_upset, typed_forecast
from 今週の予想.type_skip import TypeSkip

#: 8頭のレース。人気は馬番の順（1番が1番人気）。
EIGHT = {1: 0.22, 2: 0.20, 3: 0.16, 4: 0.12, 5: 0.10, 6: 0.08, 7: 0.07, 8: 0.05}
EIGHT_ODDS = {1: 3.0, 2: 3.5, 3: 5.0, 4: 7.0, 5: 9.0, 6: 12.0, 7: 20.0, 8: 25.0}
#: 見立て（1着の確率, 3着以内の確率）は馬番の順（人気と同じ順）。
PLAIN = {number: (0.30 - 0.03 * number, 0.70 - 0.07 * number) for number in EIGHT}
#: 危険な人気馬の予想が線以上の1番人気（1着の予想は市場の見立てより低い）。
FLAGGED = {"danger_score": 0.15, "danger_line": 0.12, "out_probability": 0.45, "market_out": 0.30, "win_probability": 0.20, "market_win": 0.30}


def test_危険な人気馬の予想が線以上の馬は消_線の無い馬と線に届かない馬は消にしない() -> None:
    extras = {1: FLAGGED, 2: {"danger_score": 0.30, "danger_line": None}, 4: {**FLAGGED, "danger_score": 0.03, "danger_line": 0.04}}
    found = DangerFirst.of(typed_forecast(EIGHT, EIGHT_ODDS, own=PLAIN, extras=extras))
    assert found.dangers == (1,) and found.revived == () and found.barred == ()
    assert found.reasons[1] == ("危険な人気馬（1番人気）。人気馬の予想で4着以下になる確率が 45.0% と、市場の見立て 30.0% より 15.0ポイント高く、"
                                "人気帯の線（12.0ポイント）以上")


def test_消は1レースに何頭いてもよい() -> None:
    extras = {1: FLAGGED, 4: {**FLAGGED, "danger_score": 0.05, "danger_line": 0.04, "market_win": 0.25}}
    assert DangerFirst.of(typed_forecast(EIGHT, EIGHT_ODDS, own=PLAIN, extras=extras)).dangers == (1, 4)


def test_AIが消した馬でも_1着の予想が市場の見立て以上なら_消にせず注止まり() -> None:
    found = DangerFirst.of(typed_forecast(EIGHT, EIGHT_ODDS, own=PLAIN, extras={1: {**FLAGGED, "win_probability": 0.32}}))
    assert found.dangers == () and found.revived == (1,) and found.held == (1,)
    assert found.reasons[1] == "AI（危険な人気馬の予想）では消だったが、1着の予想（32.0%）が市場の見立て（30.0%）以上なので、ひもに残す"


def test_独自ロジックは_予想が複勝オッズより低く見立ても低い1から3番人気を消に足す() -> None:
    # 複勝オッズから見た3着以内率は 1番 0.72・2番 0.62・3番 0.48。予想は 1番 0.70（差 -0.02）・2番 0.55（差 -0.07）・3番 0.36（差 -0.12）
    view = {**PLAIN, 2: (0.10, 0.30)}          # 2番は見立ての3着以内が 5位（4位以下）。3番は見立て 2位でも、差が 0.10 以上なので 消
    forecast = huge_upset(typed_forecast(EIGHT, EIGHT_ODDS, own=view), PLACE_ODDS, {1: 0.70, 2: 0.55, 3: 0.36})
    found = DangerFirst.of(forecast)
    assert found.dangers == (2, 3)
    assert found.reasons[2] == "2番人気だが、予想の3着以内の確率が複勝オッズから見た率より 7ポイント低い・見立てでも3着以内が 5位"
    assert found.reasons[3] == "3番人気だが、予想の3着以内の確率が複勝オッズから見た率より 12ポイント低い"
    # 見立てが上位（3位以内）で差が 0.10 に届かなければ、ふつうの馬のまま
    assert DangerFirst.of(huge_upset(typed_forecast(EIGHT, EIGHT_ODDS, own=PLAIN), PLACE_ODDS, {1: 0.70, 2: 0.55, 3: 0.47})).dangers == ()
    # 独自ロジックの消の候補も、1着の予想が市場の見立て以上なら 注 止まり
    kept = huge_upset(typed_forecast(EIGHT, EIGHT_ODDS, own=view, extras={2: {"win_probability": 0.25, "market_win": 0.22}}), PLACE_ODDS,
                      {1: 0.70, 2: 0.55, 3: 0.47})
    found = DangerFirst.of(kept)
    assert found.dangers == () and found.revived == (2,)
    assert found.reasons[2] == ("独自ロジックでは消の候補（予想の3着以内の確率が複勝オッズから見た率より 7ポイント低い・見立てでも3着以内が 5位）だったが、"
                                "1着の予想（25.0%）が市場の見立て（22.0%）以上なので、ひもに残す")


def test_人気はあるが見立ての3着以内が6位以下の馬は_消にせず重い印にしない() -> None:
    view = {**PLAIN, 2: (0.01, 0.05)}          # 2番人気の 2 は見立ての3着以内が 8位
    found = DangerFirst.of(typed_forecast(EIGHT, EIGHT_ODDS, own=view))
    assert found.dangers == () and found.barred == (2,) and found.held == (2,)
    assert found.reasons[2] == "2番人気だが、見立てでは3着以内が 8位なので、相手の重い印にしない（ひもに残す）"
    # 4番人気以下は、見立てが低くても当たらない
    assert DangerFirst.of(typed_forecast(EIGHT, EIGHT_ODDS, own={**PLAIN, 4: (0.01, 0.05)})).barred == ()


def test_評価できない馬は_消にも注止まりにもしない() -> None:
    found = DangerFirst.of(typed_forecast(EIGHT, EIGHT_ODDS, own=PLAIN, extras={1: {**FLAGGED, "unrated": True}}))
    assert found == DangerFirst()


def test_展開の見送りは本命の買い目だけ_クラスの見送りは本命と大穴の買い目() -> None:
    slow = {7: "差し", 1: "逃げ", 2: "差し", 3: "追込"}          # 逃げ・先行は1頭（8頭の 12%）
    pace = TypeSkip.of(typed_forecast(EIGHT, EIGHT_ODDS, styles=slow), 7)
    assert pace.top_reason == "逃げ・先行が 1頭（頭数の 12%）と少なく、ペースが遅くなりそうで、◎ が差し" and pace.star_reason == ""
    assert TypeSkip.of(typed_forecast(EIGHT, EIGHT_ODDS, styles=slow), 1) == TypeSkip()          # ◎ が逃げなら見送らない
    graded = TypeSkip.of(typed_forecast(EIGHT, EIGHT_ODDS, klass="G3"), 7)
    assert graded.top_reason == graded.star_reason == "オープン以上のレース（G3）で、◎ が勝ち切りにくい"
    both = TypeSkip.of(typed_forecast(EIGHT, EIGHT_ODDS, styles=slow, klass="オープン"), 7)
    assert both.top_reason.startswith("逃げ・先行が 1頭") and both.star_reason.startswith("オープン以上のレース")
    # 予想に推定脚質が残っていなければ（前の版）、渡された推定脚質を使う
    assert TypeSkip.of(typed_forecast(EIGHT, EIGHT_ODDS), 7, slow).pace.startswith("逃げ・先行が 1頭")
    assert TypeSkip.of(typed_forecast(EIGHT, EIGHT_ODDS), 7) == TypeSkip()
