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
            "header": {**base.get("header", {}), "クラス": made["header"]["クラス"]}, "horses": horses, "tickets": [*base["tickets"], *made["tickets"]]}


def test_型を判定できる予想の文書は_頭に通知と同じ判断と印と買い目を出す() -> None:
    text = ReasonDocument().markdown(_typed())
    # ◎ は期待値1位の 2（直した確率 0.06 × 単勝 30.0倍 = 1.80）。見立ての無い予想なので、相手は勝つ確率の順
    assert "- 型: 期待値狙い（1・2番人気の3着以内の確率の合計 0.50・3連複の荒れ具合の予測が無い）" in text
    assert "- 印: ◎2 ○3 ▲7 △1 △5 注9" in text
    assert ("- 買い目（合計 5,600円）: 単勝 2 1,000円 ／ 複勝 2 1,000円 ／ 馬単 1着流し 2 → 1・3・5・7 各 500円 ／ "
            "3連単 フォーメーション 1着 2 → 2着 1・3・5・7 → 3着 1・3・5・7・9 各 100円（22点 5,600円。◎ の期待値 1.80）") in text
    # 通知に出さない、前からの期待度・複勝の買い目の行は書かない（通知と食い違うため）
    assert "期待度" not in text and "複勝の買い目" not in text


def test_買わないレースの文書は_見送りと理由を出す() -> None:
    text = ReasonDocument().markdown(_typed(klass="オープン"))
    assert "- 型: 期待値狙い → 見送り（" in text
    assert "- 買い目: なし（◎ の買い目は見送り（オープン以上のレース（オープン）で、◎ が勝ち切りにくい））" in text


def test_買い目に添える知らせは_買い目のあとに出す() -> None:
    text = ReasonDocument().markdown({**_typed(klass="オープン"), "trio_upset": "超荒れ"})
    assert "- 買い目: なし（◎ の買い目は見送り（オープン以上のレース（オープン）で、◎ が勝ち切りにくい）。3連複は超荒れの見込みだが、" in text


def test_馬ごとの印と1着の確率と単勝の期待値は_通知と同じものにする() -> None:
    text = ReasonDocument().markdown(_typed())
    # 見出しの印は通知の印（前からの印の △ ではない）。◎ の 2 は 直した確率 0.06 × 単勝 30.0倍 = 1.80
    assert "## 6. ◎ 2 馬2（6番人気 30.0倍）" in text and "## 1. ○ 3 馬3（1番人気 2.5倍）" in text and "## 5. 注 9 馬9（5番人気 15.0倍）" in text
    assert "1着 6.0%・単勝の期待値 1.80" in text and "1着 28.0%・単勝の期待値 0.70" in text
    # 総合の文も、1着の確率と単勝の期待値は直した値、終わりの印は通知の印とその理由
    assert "1着になる確率は 6.0%、単勝の期待値は 1.80。→ ◎: 単勝 30倍以下の馬の中で期待値がいちばん高い（1.80。◎ の買い目を買う）。" in text
    assert "1着になる確率は 28.0%、単勝の期待値は 0.70。→ ○。" in text
    assert "相手（3連複の3列目）" not in text


def test_型を判定できない予想の文書は_前からの形のまま() -> None:
    text = ReasonDocument().markdown(sample_forecast())
    assert "- 期待度 A（点数 0.28）" in text and "- 印: ◎3" in text and "- 複勝の買い目: なし" in text and "型:" not in text
