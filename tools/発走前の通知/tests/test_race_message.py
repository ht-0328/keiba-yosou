"""RaceMessage（保存した中央の予想から通知の文と添付を作る）のテスト。予想の値は架空。DB は開かず、レース一覧と枠番は偽物。"""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import pytest

from 今週の予想.forecast_store import ForecastStore
from 今週の予想.forecast_version import FORECAST_VERSION
from 今週の予想.tests.test_forecast_store import sample_forecast
from 今週の予想.tests.typed_sample import typed_forecast

from 発走前の通知.notice_record import PENDING
from 発走前の通知.notice_record_store import NoticeRecordStore
from 発走前の通知.race_message import RaceMessage
from 発走前の通知.position_counts import PositionCounts
from 発走前の通知.scheduled_race import ScheduledRace
from 発走前の通知.track_tendency import TrackTendency

RID = "2026120509050101"
RACE = ScheduledRace(rid=RID, venue="阪神", number=1, name="テスト特別", post=datetime(2026, 12, 5, 10, 5))
#: 直した1着の確率（1位 0.28・2位 0.24）。
FLAT = {3: 0.28, 7: 0.24, 1: 0.18, 5: 0.14, 9: 0.10, 2: 0.06}
#: 単勝オッズ。期待値（直した1着の確率 × 単勝オッズ）は 9 が 1.50 でいちばん高く、線（1.20）以上。6番人気の 2 は 16倍で大穴（20倍以上）でなく ☆ にならない。
ODDS = {3: 2.5, 7: 4.0, 1: 6.0, 5: 9.0, 9: 15.0, 2: 16.0}
#: ☆ のテストの直した1着の確率（6番人気の 2 を、単勝 20倍で期待値 0.057 × 20 = 1.14 にする）。
STAR_FLAT = {**FLAT, 2: 0.057}
#: ◎ の 9 のほかに、6番人気の 2 が単勝 20倍・期待値 1.14 で ☆ になる単勝オッズ（直した1着の確率は ``STAR_FLAT``）。
STAR_ODDS = {**ODDS, 2: 20.0}
#: どの馬の期待値も線に届かない単勝オッズ（いちばん高い 5 が 1.12）。20倍以上の馬がいないので ☆ もいない。
QUIET_ODDS = {3: 2.5, 7: 4.0, 1: 6.0, 5: 8.0, 9: 11.0, 2: 15.0}
#: ◎ の 5 は線に届かず（1.19）、6番人気の 2 が単勝 20倍・期待値 1.14 で ☆ になる単勝オッズ（直した1着の確率は ``STAR_FLAT``）。
STAR_ONLY_ODDS = {**QUIET_ODDS, 5: 8.5, 2: 20.0}
#: 危険な人気馬の予想が消す馬の項目: 危険度 8ポイントが人気帯の線 5ポイント以上で、1着の予想 20% は市場の見立て 30% より低い。
DANGER = {"danger_score": 0.08, "danger_line": 0.05, "out_probability": 0.50, "market_out": 0.42, "win_probability": 0.20, "market_win": 0.30}


class _Schedule:
    def read(self, day: str) -> list[ScheduledRace]:
        return [RACE]


class _Jockeys:
    def read(self, rid: str) -> dict[int, str]:
        return {3: "騎手A"}


class _Frames:
    def read(self, rid: str) -> dict[int, int]:
        return {3: 2}


def _typed(odds: dict[int, float] | None = None, corrected: dict[int, float] | None = None, **parts) -> dict:
    """保存できる形の予想（``sample_forecast``）に、型の判定に使う中身（全頭の直した確率・単勝オッズ・人気・3連複の荒れ具合・クラス・見立て）を
    入れたもの。``odds`` は 馬番 → 単勝オッズ（無ければ ``ODDS``）、``corrected`` は 馬番 → 直した1着の確率（無ければ ``FLAT``）。"""
    made = typed_forecast(corrected or FLAT, odds or ODDS, **parts)
    base = sample_forecast(RID)
    horses = [{**base["horses"][0], "updown": -0.1, **horse, "rank": place + 1} for place, horse in enumerate(made["horses"])]
    return {**base, "timing": "当日", "payout_rate": made["payout_rate"], "trio_upset": made["trio_upset"],
            "header": {**base["header"], **made["header"]}, "public_rule": made["public_rule"], "horses": horses,
            "tickets": [*base["tickets"], *made["tickets"]]}


def _message(tmp_path: Path, forecast: dict, **parts) -> tuple[RaceMessage, ForecastStore]:
    store = ForecastStore(tmp_path / "今週の予想")
    store.save(forecast)
    return RaceMessage(store, schedule=_Schedule(), frames=_Frames(), jockeys=_Jockeys(), folder=tmp_path / "中央", **parts), store


#: 見立て（1着の確率, 3着以内の確率）: 1着の順は 5・9・3・1・2・7。2番人気の 7 は、見立てで3着以内が6位（重い印にしない）。
VIEW = {5: (0.30, 0.60), 9: (0.25, 0.50), 3: (0.20, 0.45), 1: (0.12, 0.40), 2: (0.08, 0.30), 7: (0.05, 0.10)}


def test_文は見出し_型_型ごとの印_型ごとの買い目だけで_添付は表の画像と全頭の予想根拠(tmp_path: Path) -> None:
    forecast = _typed()
    message, store = _message(tmp_path, forecast)
    notice = message.build(RID)
    assert notice.text.splitlines() == [
        "**阪神 1R テスト特別（10:05 発走）** 中央の予想・当日の時点",
        "型: 期待値狙い（1・2番人気の3着以内の確率の合計 0.50・3連複の荒れ具合の予測が無い）",
        # ◎ は期待値1位の馬。見立ての無い予想なので、○▲△△ と 注 は ◎ を除いた勝つ確率の高い順。馬ごとに人気を添える
        "◎ 9 馬9（5番人気）：単勝 30倍以下の馬の中で期待値がいちばん高い（1.50。◎ の買い目を買う）",
        "○ 3 馬3（1番人気）",
        "▲ 7 馬7（2番人気）",
        "△ 1 馬1（3番人気）・5 馬5（4番人気）",
        "注 2 馬2（6番人気）：ひもの候補（◎ の3連単の3着に入れる）",
        # ◎ の買い目: 単勝 1,000円・複勝 1,000円・馬単 4点 × 500円・3連単（2着 ○▲△△ → 3着 ○▲△△注）16点 × 100円
        # 合計の行の下に、買い方の見出し（名前・点数・金額・理由）と、券種と形ごとの1行
        "買い目（合計 5,600円）",
        "**◎ の買い目**（22点 5,600円。◎ の期待値 1.50）",
        "・単勝 9 1,000円",
        "・複勝 9 1,000円",
        "・馬単 1着流し 9 → 1・3・5・7 各 500円（4点）",
        "・3連単 フォーメーション 1着 9 → 2着 1・3・5・7 → 3着 1・2・3・5・7 各 100円（16点）",
    ]
    # 出す買い目は、型ごとの買い目だけ。続きの投稿（ほかの買い方）は出さない
    assert notice.follow_ups == ()
    image = tmp_path / "中央" / "2026-12-05" / f"{RID}.png"
    assert notice.attachments == (image, store.reasons_path(RID))
    assert image.stat().st_size > 0
    card = message.card(forecast, RACE, {})
    assert card.badge == "期待値狙い" and card.bet_yen == 5600 and [group.name for group in card.footer.groups] == ["◎ の買い目"]
    assert list(card.table["horse_no"]) == [9, 3, 7, 1, 5, 2] and list(card.table["mark"]) == ["◎", "○", "▲", "△", "△", "注"]


def test_買わないレースは_型のあとに見送りと言い_買い目はなしと理由だけ(tmp_path: Path) -> None:
    forecast = _typed(QUIET_ODDS, own=VIEW)
    message, _ = _message(tmp_path, forecast)
    lines = message.build(RID).text.splitlines()
    assert lines[1] == "型: 期待値狙い → 見送り（1・2番人気に 消 か 注 の馬がいる・3連複の荒れ具合の予測が無い）"
    # ◎ は期待値1位の 5（線に届かないので買わない）。○▲△△ は見立ての順（人気の順 3・7・1・5・9・2 とは違う）。
    # 2番人気の 7 は見立てで3着以内が6位なので、○▲△△ にせず 注（ひも）
    assert lines[2:7] == ["◎ 5 馬5（4番人気）：単勝 30倍以下の馬の中で期待値がいちばん高い（1.12。1.20 以上で ◎ の買い目を買う）", "○ 9 馬9（5番人気）",
                          "▲ 3 馬3（1番人気）", "△ 1 馬1（3番人気）・2 馬2（6番人気）",
                          "注 7 馬7（2番人気）：2番人気だが、見立てでは3着以内が 6位なので、相手の重い印にしない（ひもに残す）"]
    assert lines[-1] == "買い目: なし（◎ 5 の期待値 1.12。1.20 以上で ◎ の買い目を買う。☆（単勝 20倍以上で期待値 1.10 以上の馬）もいない）"
    assert not any("公開ルール" in line for line in lines)
    # 画像の見出しの札も見送り。買い目の欄は「なし」と理由
    card = message.card(forecast, RACE, {})
    assert card.badge == "見送り" and card.footer.none and card.footer.total == ""
    assert card.footer.notes == ("◎ 5 の期待値 1.12。1.20 以上で ◎ の買い目を買う。☆（単勝 20倍以上で期待値 1.10 以上の馬）もいない",)


def test_表の単勝の期待値は_文と同じ_直した確率と単勝オッズの積(tmp_path: Path) -> None:
    forecast = _typed()
    message, _ = _message(tmp_path, forecast)
    table = message.card(forecast, RACE, {}).table.set_index("horse_no")
    # 直した1着の確率 0.28 × 単勝 2.5倍 = 0.70（予想の JSON の単勝の期待値 0.9 ではない）
    assert table.loc[3, "win_value"] == pytest.approx(0.28 * 2.5) and table.loc[9, "win_value"] == pytest.approx(0.10 * 15.0)


def test_大穴の星がいるレースは_星の単勝と複勝と_星と本命対抗単穴の3連複を買う(tmp_path: Path) -> None:
    # 6番人気の 2 は単勝 20倍（大穴）で期待値 0.057 × 20 = 1.14 なので ☆。◎ は期待値1位の 5（線に届かないので ◎ の買い目は買わない）
    forecast = _typed(STAR_ONLY_ODDS, STAR_FLAT, own=VIEW)
    message, _ = _message(tmp_path, forecast)
    lines = message.build(RID).text.splitlines()
    assert lines[1].startswith("型: 期待値狙い（")
    assert lines[2:8] == ["◎ 5 馬5（4番人気）：単勝 30倍以下の馬の中で期待値がいちばん高い（1.19。1.20 以上で ◎ の買い目を買う）", "○ 9 馬9（5番人気）",
                          "▲ 3 馬3（1番人気）", "△ 1 馬1（3番人気）",
                          "☆ 2 馬2（6番人気）：単勝 20.0倍（6番人気）で期待値 1.14（単勝 20倍以上で期待値 1.10 以上の馬の中でいちばん高い）",
                          "注 7 馬7（2番人気）：2番人気だが、見立てでは3着以内が 6位なので、相手の重い印にしない（ひもに残す）"]
    # ☆ の買い目: 単勝 300円・複勝 500円・3連複 ☆−◎○▲ の2頭 3点 × 300円
    assert lines[-5:] == ["買い目（合計 1,700円）", "**☆ の買い目**（5点 1,700円。☆ の期待値 1.14）", "・単勝 2 300円", "・複勝 2 500円",
                          "・3連複 軸1頭流し 軸 2 − 相手 3・5・9 各 300円（3点）"]
    assert message.card(forecast, RACE, {}).bet_yen == 1700


def test_買い方が2つ以上あるレースは_買い方ごとの見出しの下に_券種ごとに1行ずつ出す(tmp_path: Path) -> None:
    forecast = _typed(STAR_ODDS, STAR_FLAT, own=VIEW)
    message, _ = _message(tmp_path, forecast)
    lines = message.build(RID).text.splitlines()
    # ◎（期待値1位の 9）が線を超え、☆ もいるレース: ◎ の買い目に、☆ の買い目を足す。注 の 7 は ◎ の3連単の3着にだけ入る
    assert lines[-10:] == ["買い目（合計 6,100円）",
                           "**◎ の買い目**（14点 4,400円。◎ の期待値 1.50）", "・単勝 9 1,000円", "・複勝 9 1,000円",
                           "・馬単 1着流し 9 → 1・3・5 各 500円（3点）",
                           "・3連単 フォーメーション 1着 9 → 2着 1・3・5 → 3着 1・3・5・7 各 100円（9点）",
                           "**☆ の買い目**（5点 1,700円。☆ の期待値 1.14）", "・単勝 2 300円", "・複勝 2 500円",
                           "・3連複 軸1頭流し 軸 2 − 相手 3・5・9 各 300円（3点）"]
    # 買う馬の全部に印が付いているので、注の行は無い
    assert not any(line.startswith("※") for line in lines)
    # 画像の買い目の欄も、買い方ごとに分ける
    card = message.card(forecast, RACE, {})
    assert [group.name for group in card.footer.groups] == ["◎ の買い目", "☆ の買い目"] and card.bet_yen == 6100


def test_危険な人気馬の予想が消した馬は_消の印で_印にも買い目にも入れない(tmp_path: Path) -> None:
    forecast = _typed(extras={3: DANGER})
    message, _ = _message(tmp_path, forecast)
    lines = message.build(RID).text.splitlines()
    assert lines[2:7] == ["◎ 9 馬9（5番人気）：単勝 30倍以下の馬の中で期待値がいちばん高い（1.50。◎ の買い目を買う）", "○ 7 馬7（2番人気）",
                          "▲ 1 馬1（3番人気）", "△ 5 馬5（4番人気）・2 馬2（6番人気）",
                          "消 3 馬3（1番人気）：危険な人気馬（1番人気）。人気馬の予想で4着以下になる確率が 50.0% と、市場の見立て 42.0% より "
                          "8.0ポイント高く、人気帯の線（5.0ポイント）以上"]
    # 消 の 3 は、馬単の相手にも3連単の2着・3着にも入らない
    assert lines[-6:-4] == ["買い目（合計 5,200円）", "**◎ の買い目**（18点 5,200円。◎ の期待値 1.50）"]
    assert lines[-2:] == ["・馬単 1着流し 9 → 1・2・5・7 各 500円（4点）",
                          "・3連単 フォーメーション 1着 9 → 2着 1・2・5・7 → 3着 1・2・5・7 各 100円（12点）"]
    assert not any(line.startswith("注意") for line in lines)


def test_消した馬の1着の予想が市場の見立て以上なら_消にせず注にして_3連単の3着にだけ入れる(tmp_path: Path) -> None:
    forecast = _typed(extras={3: {**DANGER, "win_probability": 0.32}})
    message, _ = _message(tmp_path, forecast)
    lines = message.build(RID).text.splitlines()
    assert lines[6] == "注 3 馬3（1番人気）：AI（危険な人気馬の予想）では消だったが、1着の予想（32.0%）が市場の見立て（30.0%）以上なので、ひもに残す"
    assert not any(line.startswith("消") for line in lines)
    assert lines[-6:-4] == ["買い目（合計 5,600円）", "**◎ の買い目**（22点 5,600円。◎ の期待値 1.50）"]
    assert lines[-2:] == ["・馬単 1着流し 9 → 1・2・5・7 各 500円（4点）",
                          "・3連単 フォーメーション 1着 9 → 2着 1・2・5・7 → 3着 1・2・3・5・7 各 100円（16点）"]


def test_的中狙いのレースは_印だけ出して_買い目は出さない(tmp_path: Path) -> None:
    # 1・2番人気の 3・7 の3着以内の確率の合計が 1.32（1.30 以上）
    forecast = _typed(top3={3: 0.70, 7: 0.62})
    message, _ = _message(tmp_path, forecast)
    lines = message.build(RID).text.splitlines()
    assert lines[1] == ("型: 的中狙い → 見送り（1・2番人気の 3・7 の3着以内の確率の合計 1.32（1.30 以上）。"
                        "人気上位で決まる見込みで、配当が見合わないので買い目は出さない）")
    assert lines[2:4] == ["◎ 3 馬3（1番人気）：人気上位の強い馬の中で、勝つ確率がいちばん高い", "○ 7 馬7（2番人気）"]
    assert lines[-1] == "買い目: なし（的中狙いのレースは、人気上位で決まる見込みで配当が見合わないので、買い目を出さない）"
    assert message.card(forecast, RACE, {}).badge == "見送り"


def test_オープン以上のレースは_本命の買い目を見送り_本命の理由にも見送りと書く(tmp_path: Path) -> None:
    forecast = _typed(klass="オープン")
    message, _ = _message(tmp_path, forecast)
    lines = message.build(RID).text.splitlines()
    assert lines[1].startswith("型: 期待値狙い → 見送り（")
    # 期待値は線以上でも買わないので、◎ の理由と 注 の理由は「買う」と言わない（買い目の行と食い違わない）
    assert lines[2] == "◎ 9 馬9（5番人気）：単勝 30倍以下の馬の中で期待値がいちばん高い（1.50。1.20 以上だが、◎ の買い目は見送り）"
    assert lines[6] == "注 2 馬2（6番人気）：ひもの候補（このレースの買い目には入れない）"
    assert lines[-1] == "買い目: なし（◎ の買い目は見送り（オープン以上のレース（オープン）で、◎ が勝ち切りにくい））"


def test_大荒れの見込みなのに大荒れの買い目を買わないレースは_買い目のあとに理由を添える(tmp_path: Path) -> None:
    # 6頭のレースは印の馬（○▲△△注注）がそろわないので、大荒れの買い目は出ない
    forecast = _typed(level="大荒れ")
    message, _ = _message(tmp_path, forecast)
    lines = message.build(RID).text.splitlines()
    assert lines[1] == "型: 高配当狙い（1・2番人気の3着以内の確率の合計 0.50・3連複は大荒れの見込み）"
    assert lines[-7] == "買い目（合計 5,600円）" and lines[-2].startswith("・3連単 ")
    assert lines[-1] == "※ 3連複は大荒れの見込みだが、印の馬（○▲△△注注）がそろわない"
    card = message.card(forecast, RACE, {})
    assert card.badge == "高配当狙い" and card.footer.notes == ("※ 3連複は大荒れの見込みだが、印の馬（○▲△△注注）がそろわない",)


class _Tendencies:
    def of(self, rid: str, venue: str) -> TrackTendency:
        return TrackTendency(venue, "芝", PositionCounts(3, 9, 8, 1, 0), PositionCounts(100, 300, 150, 100, 50))


def test_先に終わったレースがあれば_型の下に馬場の傾向の行(tmp_path: Path) -> None:
    message, _ = _message(tmp_path, _typed(), tendencies=_Tendencies())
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

    message, _ = _message(tmp_path, _typed(), image=_Image(), styles=_Styles())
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


def test_通知の記録を渡すと_通知した判断を版と時刻と一組で書き_控えを付ける(tmp_path: Path) -> None:
    forecast = _typed()
    records = NoticeRecordStore(tmp_path / "通知の記録")
    message, _ = _message(tmp_path, forecast, records=records, now=lambda: datetime(2026, 12, 5, 9, 55, 3))
    notice = message.build(RID)
    record = records.load(notice.receipt.notice_id)
    assert record.notice_id == f"{RID}-20261205T095503" and record.rid == RID and record.post_time == RACE.post
    assert (record.timing, record.forecast_version, record.rule_version, record.delivery) == ("当日", forecast["version"], FORECAST_VERSION, PENDING)
    assert (record.forecast_made_at, record.model) == (forecast["made_at"], forecast["model"])
    # 判断は、通知の文に書いた内容と同じ（型・全頭の印・22点 5,600円）
    decision = record.decision
    assert decision.kind == "期待値狙い" and decision.marks == {9: "◎", 3: "○", 7: "▲", 1: "△", 5: "△", 2: "注"}
    assert len(decision.stakes()) == 22 and sum(yen for *_, yen in decision.stakes()) == 5600
    assert ("単勝", "09", 1000) in decision.stakes() and decision.reason == ""
    # 通知には出さない候補案と、判断に使った入力（全頭の値）も、同じ記録に残す
    assert {"候補案の版", "型に全頭の確率を使う", "複勝だけ別に決める"} == set(record.candidates)
    assert record.inputs["出走できる馬番"] == [1, 2, 3, 5, 7, 9] and record.inputs["馬"][0]["win_odds"] == ODDS[1]
    assert records.load(record.notice_id) == record
    # 投稿できたと書くまでは、精算する記録にならない
    day = date(2026, 12, 5)
    assert records.settled(day) == {}
    notice.receipt.posted(datetime(2026, 12, 5, 9, 55, 9))
    assert records.settled(day)[RID].decision == decision


def test_買わないレースの通知の記録は_買い目なしと理由を持つ(tmp_path: Path) -> None:
    records = NoticeRecordStore(tmp_path / "通知の記録")
    message, _ = _message(tmp_path, _typed(QUIET_ODDS, own=VIEW), records=records)
    decision = records.load(message.build(RID).receipt.notice_id).decision
    assert decision.kind == "期待値狙い" and decision.aim == "見送り" and decision.tickets == ()
    assert decision.reason == "◎ 5 の期待値 1.12。1.20 以上で ◎ の買い目を買う。☆（単勝 20倍以上で期待値 1.10 以上の馬）もいない"
    assert decision.marks[5] == "◎" and decision.marks[7] == "注"


def test_予想し直して通知し直すと_前の記録を書き換えず_別の記録を足す(tmp_path: Path) -> None:
    records = NoticeRecordStore(tmp_path / "通知の記録")
    times = iter([datetime(2026, 12, 5, 9, 50), datetime(2026, 12, 5, 9, 55)])
    message, store = _message(tmp_path, _typed(), records=records, now=lambda: next(times))
    first = message.build(RID).receipt
    store.save(_typed(QUIET_ODDS, own=VIEW))                 # オッズが動いて、予想し直した
    second = message.build(RID).receipt
    assert first.notice_id != second.notice_id and len(records.load_day(date(2026, 12, 5))) == 2
    assert records.load(first.notice_id).decision.top == 9 and records.load(second.notice_id).decision.top == 5


def test_通知の記録を渡さなければ_記録を書かず_控えも付けない(tmp_path: Path) -> None:
    message, _ = _message(tmp_path, _typed())
    assert message.build(RID).receipt is None
