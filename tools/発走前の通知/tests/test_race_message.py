"""RaceMessage（保存した中央の予想から通知の文と添付を作る）のテスト。予想の値は架空。DB は開かず、レース一覧と枠番は偽物。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from 今週の予想.forecast_store import ForecastStore
from 今週の予想.tests.test_forecast_store import sample_forecast
from 今週の予想.tests.typed_sample import typed_forecast

from 発走前の通知.race_message import RaceMessage
from 発走前の通知.position_counts import PositionCounts
from 発走前の通知.scheduled_race import ScheduledRace
from 発走前の通知.track_tendency import TrackTendency

RID = "2026120509050101"
RACE = ScheduledRace(rid=RID, venue="阪神", number=1, name="テスト特別", post=datetime(2026, 12, 5, 10, 5))
#: 抜けた馬がいない（1位 0.28・2位 0.24）。単勝オッズ。
FLAT = {3: 0.28, 7: 0.24, 1: 0.18, 5: 0.14, 9: 0.10, 2: 0.06}
ODDS = {3: 2.5, 7: 4.0, 1: 6.0, 5: 9.0, 9: 15.0, 2: 30.0}


class _Schedule:
    def read(self, day: str) -> list[ScheduledRace]:
        return [RACE]


class _Jockeys:
    def read(self, rid: str) -> dict[int, str]:
        return {3: "騎手A"}


class _Frames:
    def read(self, rid: str) -> dict[int, int]:
        return {3: 2}


def _typed(**parts) -> dict:
    """保存できる形の予想（``sample_forecast``）に、型の判定に使う中身（全頭の直した確率・単勝オッズ・人気・配当率・見立て）を入れたもの。"""
    made = typed_forecast(FLAT, ODDS, **parts)
    base = sample_forecast(RID)
    horses = [{**base["horses"][0], "updown": -0.1, **horse, "rank": place + 1} for place, horse in enumerate(made["horses"])]
    return {**base, "timing": "当日", "payout_rate": made["payout_rate"], "public_rule": made["public_rule"], "horses": horses,
            "tickets": [*base["tickets"], *made["tickets"]]}


def _message(tmp_path: Path, forecast: dict, **parts) -> tuple[RaceMessage, ForecastStore]:
    store = ForecastStore(tmp_path / "今週の予想")
    store.save(forecast)
    return RaceMessage(store, schedule=_Schedule(), frames=_Frames(), jockeys=_Jockeys(), folder=tmp_path / "中央", **parts), store


#: 見立て（1着の確率, 3着以内の確率）: 1着の順は 5・9・3・1・2・7。2番人気の 7 は、見立てで3着以内が6位（消）。
VIEW = {5: (0.30, 0.60), 9: (0.25, 0.50), 3: (0.20, 0.45), 1: (0.12, 0.40), 2: (0.08, 0.30), 7: (0.05, 0.10)}


def test_文は見出し_型_型ごとの印_型ごとの買い目の1行だけで_添付は表の画像と全頭の予想根拠(tmp_path: Path) -> None:
    forecast = _typed(payout_rate=0.55, top=9, value=1.50)
    message, store = _message(tmp_path, forecast)
    notice = message.build(RID)
    assert notice.text.splitlines() == [
        "**阪神 1R テスト特別（10:05 発走）** 中央の予想・当日の時点",
        "型: 混戦 → 期待値狙い（勝つ確率1位 28%・2番手との差 4ポイント・荒れる見込み 55%）",
        # ◎ は単勝を買う馬（期待値1位）。見立ての無い予想なので、○▲△ は ◎ を除いた勝つ確率の高い順。馬ごとに人気を添える
        "◎ 9 馬9（5番人気）：単勝 30倍以下の馬の中で期待値がいちばん高い（1.50。単勝を買う馬）",
        "○ 3 馬3（1番人気）",
        "▲ 7 馬7（2番人気）",
        "△ 1 馬1（3番人気）・5 馬5（4番人気）",
        "買い目（合計 500円）: 単勝 9 100円 ／ 馬単 1着流し 9 → 1・3・5・7 各 100円（5点 500円。◎ の期待値 1.50）",
    ]
    # 出す買い目は、型ごとの買い目だけ（単勝を買う馬は ◎）。続きの投稿（ほかの買い方）は出さない
    assert notice.follow_ups == ()
    image = tmp_path / "中央" / "2026-12-05" / f"{RID}.png"
    assert notice.attachments == (image, store.reasons_path(RID))
    assert image.stat().st_size > 0
    card = message.card(forecast, RACE, {})
    assert card.badge == "期待値狙い" and card.footer.total == "合計 500円"
    assert list(card.table["horse_no"]) == [9, 3, 7, 1, 5, 2] and list(card.table["mark"]) == ["◎", "○", "▲", "△", "△", "－"]


def test_買わないレースは_見立ての順の印で_狙いの代わりに見送りと言い_買い目はなしと理由だけ(tmp_path: Path) -> None:
    forecast = _typed(payout_rate=0.55, top=9, value=1.10, own=VIEW)
    message, _ = _message(tmp_path, forecast)
    lines = message.build(RID).text.splitlines()
    assert lines[1] == "型: 混戦 → 見送り（勝つ確率1位 28%・2番手との差 4ポイント・荒れる見込み 55%）"
    # ◎ は期待値1位の 9（単勝は買わない）。○▲△ は見立ての順（人気の順 3・7・1・5・9・2 とは違う）。2番人気の 7 は見立てが低いので 消
    assert lines[2:7] == ["◎ 9 馬9（5番人気）：単勝 30倍以下の馬の中で期待値がいちばん高い（1.10。1.20 以上で単勝を買う）", "○ 5 馬5（4番人気）",
                          "▲ 3 馬3（1番人気）", "△ 1 馬1（3番人気）・2 馬2（6番人気）", "消 7 馬7（2番人気）：2番人気だが、見立てでは3着以内が 6位"]
    assert lines[-1] == "買い目: なし（期待値1位の 9 の期待値 1.10。1.20 以上で単勝と馬単を買う）"
    assert not any("公開ルール" in line for line in lines)
    # 画像の見出しの札も見送り。買い目の欄は「なし」と理由
    card = message.card(forecast, RACE, {})
    assert card.badge == "見送り" and card.footer.none and card.footer.total == ""
    assert card.footer.notes == ("期待値1位の 9 の期待値 1.10。1.20 以上で単勝と馬単を買う",)


def test_表の単勝の期待値は_文と同じ_直した確率と単勝オッズの積(tmp_path: Path) -> None:
    forecast = _typed(payout_rate=0.55, top=9, value=1.50)
    message, _ = _message(tmp_path, forecast)
    table = message.card(forecast, RACE, {}).table.set_index("horse_no")
    # 直した1着の確率 0.28 × 単勝 2.5倍 = 0.70（予想の JSON の単勝の期待値 0.9 ではない）
    assert table.loc[3, "win_value"] == pytest.approx(0.28 * 2.5) and table.loc[9, "win_value"] == pytest.approx(0.10 * 15.0)


def test_荒れるのレースは_穴馬の星の単勝と_星と本命対抗単穴の3連複を買う(tmp_path: Path) -> None:
    # 6番人気の 2 は期待値 0.06 × 30 = 1.80 なので ☆。◎ は期待値1位の 9（線に届かないので単勝は買わない）
    forecast = _typed(payout_rate=0.80, top=9, value=1.10, own=VIEW)
    message, _ = _message(tmp_path, forecast)
    lines = message.build(RID).text.splitlines()
    assert lines[1].startswith("型: 荒れる → 高配当狙い（")
    assert lines[2:7] == ["◎ 9 馬9（5番人気）：単勝 30倍以下の馬の中で期待値がいちばん高い（1.10。1.20 以上で単勝を買う）", "○ 5 馬5（4番人気）",
                          "▲ 3 馬3（1番人気）", "△ 1 馬1（3番人気）",
                          "☆ 2 馬2（6番人気）：6番人気で期待値 1.80（6番人気以下で期待値 1.10 以上の馬の中でいちばん高い）"]
    assert lines[-1] == "買い目（合計 400円）: 単勝 2 100円 ／ 3連複 軸1頭流し 軸 2 − 相手 3・5・9 各 100円（4点 400円。☆ の期待値 1.80）"
    assert message.card(forecast, RACE, {}).footer.total == "合計 400円"


def test_買い方が2つ以上あるレースは_買い目を買い方ごとに1行ずつ出す(tmp_path: Path) -> None:
    forecast = _typed(payout_rate=0.80, top=9, value=1.50, own=VIEW)
    message, _ = _message(tmp_path, forecast)
    lines = message.build(RID).text.splitlines()
    # 荒れるで ◎（期待値1位の 9）が線を超え、☆ もいるレース: ◎ の単勝と馬単に、☆ の単勝と3連複を足す
    assert lines[-3:] == ["買い目（合計 800円）:", "・単勝 9 100円 ／ 馬単 1着流し 9 → 1・3・5 各 100円（4点 400円。◎ の期待値 1.50）",
                          "・単勝 2 100円 ／ 3連複 軸1頭流し 軸 2 − 相手 3・5・9 各 100円（4点 400円。☆ の期待値 1.80）"]
    # 買う馬の全部に印が付いているので、注の行は無い
    assert not any(line.startswith("※") for line in lines)
    # 画像の買い目の欄も、買い方ごとに1行ずつ
    footer = message.card(forecast, RACE, {}).footer
    assert len(footer.lines) == 2 and footer.lines[1].startswith("単勝 2 ") and footer.total == "合計 800円"


def test_消の決まりに当たる馬を買い目のために対抗にしたときは_注意の1行を添える(tmp_path: Path) -> None:
    # 自信ありで、○（勝つ確率2位）の 7 は2番人気だが見立てで3着以内が6位。買い目の馬なので 消 にせず、注意の1行にする
    clear = {3: 0.45, 7: 0.20, 1: 0.15, 5: 0.10, 9: 0.06, 2: 0.04}
    made = typed_forecast(clear, ODDS, payout_rate=0.5, own=VIEW)
    base = sample_forecast(RID)
    horses = [{**base["horses"][0], "updown": -0.1, **horse, "rank": place + 1} for place, horse in enumerate(made["horses"])]
    forecast = {**base, "timing": "当日", "payout_rate": 0.5, "public_rule": made["public_rule"], "horses": horses, "tickets": base["tickets"]}
    message, _ = _message(tmp_path, forecast)
    lines = message.build(RID).text.splitlines()
    assert lines[2:4] == ["◎ 3 馬3（1番人気）：勝つ確率がいちばん高い", "○ 7 馬7（2番人気）"]
    assert "注意: ○ 7 は 2番人気だが、見立てでは3着以内が 6位（買い目の馬なので ○ にした）" in lines
    assert lines[-1] == "買い目（合計 100円）: 馬単 3→7 100円（◎ の期待値 1.12）"


class _Tendencies:
    def of(self, rid: str, venue: str) -> TrackTendency:
        return TrackTendency(venue, "芝", PositionCounts(3, 9, 8, 1, 0), PositionCounts(100, 300, 150, 100, 50))


def test_先に終わったレースがあれば_型の下に馬場の傾向の行(tmp_path: Path) -> None:
    message, _ = _message(tmp_path, _typed(top=9, value=1.50), tendencies=_Tendencies())
    lines = message.build(RID).text.splitlines()
    assert lines[2] == "馬場 阪神・芝（ここまで3R）: 前が止まらない。3着以内9頭の4角は 前 8・中 1・後ろ 0（過去3年の阪神・芝は 前 50%・中 33%・後ろ 17%）"
    assert lines[3].startswith("◎ 9 馬9")


class _Styles:
    def read(self, rid: str) -> dict[int, str]:
        return {3: "先行", 7: "逃げ"}


def test_推定脚質を表の中身に渡す(tmp_path: Path) -> None:
    seen = []

    class _Image:
        def draw(self, card):
            seen.append(card)
            from PIL import Image
            return Image.new("RGB", (1, 1))

    message, _ = _message(tmp_path, _typed(top=9, value=1.50), image=_Image(), styles=_Styles())
    message.build(RID)
    assert seen[0].styles == {3: "先行", 7: "逃げ"}
    assert seen[0].jockeys == {3: "騎手A"}


def _old_forecast(danger: bool = True) -> dict:
    """直した確率の入っていない予想（前の版）。印は前からの印（◎ と、消と、無印）。"""
    forecast = sample_forecast(RID)
    forecast["timing"] = "当日"
    favorite = {**forecast["horses"][0], "rank": 2, "mark": "消", "horse_no": 7, "horse_name": "馬B", "probability": 0.30,
                "is_danger": danger, "mark_reason": "危険な人気馬（2番人気）", "popularity": 2}
    longshot = {**forecast["horses"][0], "rank": 3, "mark": "－", "horse_no": 1, "horse_name": "馬C", "probability": 0.05, "popularity": 3}
    forecast["horses"] += [favorite, longshot]
    return forecast


def test_型を判定できない予想は_前からの印を出して_買い目はなし(tmp_path: Path) -> None:
    message, _ = _message(tmp_path, _old_forecast())
    lines = message.build(RID).text.splitlines()
    assert lines[1] == "型: 判定できない（直した1着の確率が予想に入っていない（前の版の予想））"
    assert lines[2:4] == ["◎ 3 馬A（1番人気）：単勝の期待値がレース内1位", "消 7 馬B（2番人気）：危険な人気馬（2番人気）"]
    assert lines[-1] == "買い目: なし（直した1着の確率が予想に入っていない（前の版の予想））"
    assert message.card(_old_forecast(), None, {}).badge == ""
    # 前からの印の順（◎、消、無印）。危険な人気馬でない消は無印にして、3着以内の確率の高い順
    card = message.card(_old_forecast(danger=False), RACE, {})
    assert list(card.table["mark"]) == ["◎", "－", "－"] and list(card.table["horse_no"]) == [3, 7, 1]


def test_予想が無ければ止まる(tmp_path: Path) -> None:
    with pytest.raises(LookupError, match=RID):
        RaceMessage(ForecastStore(tmp_path), schedule=_Schedule(), frames=_Frames(), jockeys=_Jockeys(), folder=tmp_path).build(RID)
