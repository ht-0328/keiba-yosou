"""ReasonDocument（全頭の予想根拠の文書）が、発走前の通知と同じことを言うかのテスト。値は架空。"""

from __future__ import annotations

from 今週の予想.reason_document import ReasonDocument
from 今週の予想.tests.test_forecast_store import sample_forecast
from 今週の予想.tests.typed_sample import typed_forecast

#: 抜けた馬がいない（1位 0.28・2位 0.24）。単勝オッズ。
FLAT = {3: 0.28, 7: 0.24, 1: 0.18, 5: 0.14, 9: 0.10, 2: 0.06}
ODDS = {3: 2.5, 7: 4.0, 1: 6.0, 5: 9.0, 9: 15.0, 2: 30.0}
#: 予想が書いた総合の文（前からの印とその理由で終わる。1着の確率と単勝の期待値は、直す前の値）。
SUMMARY = "3着以内に入る確率は 20.0%。1着になる確率は 8.0%、単勝の期待値は 0.90。→ △（相手（3連複の3列目））: ◎を除いて、3着以内に入る確率が4位。"


def _typed(**parts) -> dict:
    """型を判定できる当日の予想（全頭に、文書に要る項目を入れたもの）。"""
    made = typed_forecast(FLAT, ODDS, **parts)
    base = sample_forecast("2026120509050101")
    horses = [{**base["horses"][0], "updown": -0.1, **horse, "mark": "△", "summary": SUMMARY, "rank": place + 1}
              for place, horse in enumerate(made["horses"])]
    return {**base, "timing": "当日", "timing_reason": "当日のモデル", "payout_rate": made["payout_rate"], "public_rule": made["public_rule"],
            "horses": horses, "tickets": [*base["tickets"], *made["tickets"]]}


def test_型を判定できる予想の文書は_頭に通知と同じ判断と印と買い目を出す() -> None:
    text = ReasonDocument().markdown(_typed(payout_rate=0.55, top=9, value=1.50))
    assert "- 型: 混戦 → 期待値狙い（勝つ確率1位 28%・2番手との差 4ポイント・荒れる見込み 55%）" in text
    assert "- 印: ◎9 ○3 ▲7 △1 △5" in text
    assert "- 買い目（合計 500円）: 単勝 9 100円 ／ 馬単 1着流し 9 → 1・3・5・7 各 100円（5点 500円。◎ の期待値 1.50）" in text
    # 通知に出さない、前からの期待度・複勝の買い目の行は書かない（通知と食い違うため）
    assert "期待度" not in text and "複勝の買い目" not in text


def test_買わないレースの文書は_見送りと理由を出す() -> None:
    text = ReasonDocument().markdown(_typed(payout_rate=0.55, top=9, value=1.10))
    assert "- 型: 混戦 → 見送り（" in text and "- 買い目: なし（期待値1位の 9 の期待値 1.10。1.20 以上で単勝と馬単を買う）" in text


def test_馬ごとの印と1着の確率と単勝の期待値は_通知と同じものにする() -> None:
    text = ReasonDocument().markdown(_typed(payout_rate=0.55, top=9, value=1.50))
    # 見出しの印は通知の印（前からの印の △ ではない）。◎ の 9 は 直した確率 0.10 × 単勝 15.0倍 = 1.50
    assert "## 5. ◎ 9 馬9（5番人気 15.0倍）" in text and "## 1. ○ 3 馬3（1番人気 2.5倍）" in text and "## 6. － 2 馬2（6番人気 30.0倍）" in text
    assert "1着 10.0%・単勝の期待値 1.50" in text and "1着 28.0%・単勝の期待値 0.70" in text
    # 総合の文も、1着の確率と単勝の期待値は直した値、終わりの印は通知の印とその理由
    assert "1着になる確率は 10.0%、単勝の期待値は 1.50。→ ◎: 単勝 30倍以下の馬の中で期待値がいちばん高い（1.50。単勝を買う馬）。" in text
    assert "1着になる確率は 28.0%、単勝の期待値は 0.70。→ ○。" in text and "→ －。" in text
    assert "相手（3連複の3列目）" not in text


def test_型を判定できない予想の文書は_前からの形のまま() -> None:
    text = ReasonDocument().markdown(sample_forecast())
    assert "- 期待度 A（点数 0.28）" in text and "- 印: ◎3" in text and "- 複勝の買い目: なし" in text and "型:" not in text
