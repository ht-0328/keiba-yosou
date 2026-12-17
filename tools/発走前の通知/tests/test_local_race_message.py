"""LocalRaceMessage（地方の predict の JSON と直前の買い目から通知の中身・文・添付の画像を作る）と LocalMarks のテスト。予想の値は架空。"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

from 地方の直前の買い目.late_bet_file import LateBetFile
from 地方の直前の買い目.late_bets import BATTLE, SKIP, LateBets
from 地方の直前の買い目.late_marks import LateMarks
from 地方の直前の買い目.late_notes import LateNotes
from 地方の直前の買い目.late_pick import LatePick

from 発走前の通知.local_forecast_store import LocalForecastStore
from 発走前の通知.local_race_message import LocalRaceMessage
from 発走前の通知.position_counts import PositionCounts
from 発走前の通知.scheduled_race import ScheduledRace
from 発走前の通知.track_tendency import TrackTendency

COLUMNS = ["順位", "馬番", "馬名", "単勝オッズ", "オッズから見た3着以内率", "複勝的中の確率", "複勝の期待値", "1着になる確率", "単勝の期待値",
           "3着以内に入る確率", "LightGBM", "CatBoost"]
ROWS = [
    [1, 7, "イチバン", 3.0, 0.70, 0.78, 1.10, 0.35, 1.05, 0.78, 0.77, 0.79],
    [2, 4, "ニバン", 2.7, 0.75, 0.71, 0.95, 0.27, 0.74, 0.71, 0.72, 0.70],
    [3, 8, "サンバン", 5.4, 0.55, 0.60, 1.00, 0.15, 0.81, 0.60, 0.61, 0.59],
    [4, 3, "ヨンバン", 14.2, 0.25, 0.34, 1.30, 0.06, 0.80, 0.34, 0.33, 0.35],
    [5, 2, "ゴバン", 18.3, 0.19, 0.29, 0.90, 0.04, 0.64, 0.29, 0.29, 0.29],
    [6, 1, "ロクバン", 40.0, 0.08, 0.10, 0.60, 0.01, 0.40, 0.10, 0.10, 0.10],
    [7, 6, "ナナバン", 80.0, 0.04, 0.05, 0.50, 0.005, 0.40, 0.05, 0.05, 0.05],
    [8, 5, "ハチバン", 150.0, 0.02, 0.02, 0.30, 0.002, 0.30, 0.02, 0.02, 0.02],
]
RID = "2026110547150401"
TOP_REASON = "1番人気と 消 を除いた馬で、確定のときのモデルが単勝に妙味ありと見そうな馬（買う馬らしさ 0.70・戻りの見込み 1.10）"
RACE = ScheduledRace(rid=RID, venue="笠松", number=1, name="", post=datetime(2026, 11, 5, 10, 25))
#: 流れが決めた印（◎ は 4番人気の 3番。1番人気は 4番、勝つ確率1位は 7番）と、勝負のレースの買い目・見送りのレース。
MARKS = LateMarks({3: "◎", 7: "○", 4: "▲", 8: "△", 2: "△", 5: "☆", 1: "注", 6: "消"},
                  {3: "1番人気と 消 を除いた馬で、確定のときのモデルが単勝に妙味ありと見そうな馬（買う馬らしさ 0.70・戻りの見込み 1.10）", 5: "穴の理由", 1: "3着以内の確率が ○▲△△ の次", 6: "消の理由"},
                  {3: 0.40, 7: 0.75, 4: 0.70, 8: 0.50, 2: 0.55, 5: 0.12, 1: 0.11, 6: 0.30},
                  {3: 0.08, 7: 0.30, 4: 0.25, 8: 0.12, 2: 0.10, 5: 0.01, 1: 0.02, 6: 0.05})
BATTLE_BETS = LateBets((LatePick(3, 14.2, 0.70, 1.10, (7, 4, 8, 2), (7,), (7,), (7,)),), "", "11051015", 1.10, BATTLE, MARKS, 0.62)
SKIP_BETS = LateBets((), "買う馬らしさ 0.50（0.55 以上で買う）", "11051015", 0.91, SKIP, MARKS, 0.62)


def _forecast(timing: str) -> dict:
    return {"title": f"{RID}（2026-11-05）の予測: {timing}の時点", "columns": COLUMNS, "rows": [list(row) for row in ROWS], "note": "", "meta": {}}


class _Schedule:
    def read(self, day: str) -> list[ScheduledRace]:
        return [RACE]


class _Jockeys:
    def read(self, rid: str) -> dict[int, str]:
        return {7: "騎手A"}


class _Frames:
    def read(self, rid: str) -> dict[int, int]:
        return {7: 5, 4: 3}


def test_中身は印の順の全頭と_見出し() -> None:
    card = LocalRaceMessage().card(_forecast("当日"), RACE, {7: 5}, late=BATTLE_BETS)
    assert card.title == "笠松 1R（10:25 発走）"
    assert card.heading == "笠松 1R" and card.post == "10:25 発走" and card.race_day
    assert list(card.table["mark"]) == ["◎", "○", "▲", "△", "△", "☆", "注", "消"]
    assert list(card.table["horse_no"]) == [3, 7, 4, 2, 8, 5, 1, 6]          # 同じ印の中は 3着以内の確率の高い順
    assert list(card.table["probability"]) == [0.40, 0.75, 0.70, 0.55, 0.50, 0.12, 0.11, 0.30]   # 表の確率は、流れが印を決めた値
    assert card.frames == {7: 5}


def test_表の期待値も_流れが印を決めた確率から出す() -> None:
    table = LocalRaceMessage().card(_forecast("当日"), RACE, {}, late=BATTLE_BETS).table.set_index("horse_no")
    assert table.loc[3, "win_probability"] == 0.08 and table.loc[7, "win_probability"] == 0.30
    assert table.loc[3, "win_value"] == pytest.approx(0.08 * 14.2, abs=1e-3)          # 単勝の期待値 = 流れの勝つ確率 × 単勝オッズ
    assert table.loc[7, "win_value"] == pytest.approx(0.30 * 3.0, abs=1e-3)
    assert table.loc[3, "place_value"] == pytest.approx(1.30 * 0.40 / 0.34, abs=1e-3)  # 複勝の期待値は 3着以内の確率に比例させる
    assert table.loc[7, "place_value"] == pytest.approx(1.10 * 0.75 / 0.78, abs=1e-3)


def test_人気と単勝オッズは_流れが使った断面の値に置き換える() -> None:
    # 流れが使った断面では 3番が 2.5 倍の 1番人気（predict の表では 14.2 倍の 4番人気）。6番は流れの入力に無い
    horses = [{"馬番": no, "単勝オッズ": odds, "人気": place} for no, odds, place in
              ((3, 2.5, 1), (7, 3.1, 2), (4, 3.3, 3), (8, 6.0, 4), (2, 20.0, 5), (5, 44.0, 6), (1, 90.0, 7))]
    late = replace(BATTLE_BETS, notes=LateNotes(inputs={"馬": horses}))
    table = LocalRaceMessage().marked(_forecast("当日"), late).set_index("horse_no")
    assert table.loc[3, "win_odds"] == 2.5 and table.loc[3, "popularity"] == 1
    assert table.loc[3, "win_value"] == round(0.08 * 2.5, 3)                  # 単勝の期待値も、流れの確率 × 流れのオッズ
    assert pd.isna(table.loc[6, "popularity"]) and table.loc[6, "win_odds"] == 80.0   # 流れに無い馬は人気を空にし、オッズは predict のまま
    assert "3 ヨンバン（1番人気）" in LocalRaceMessage().describe(LocalRaceMessage().card(_forecast("当日"), RACE, {}, late=late))
    # 入力の記録の無いファイル（前の版）は、predict の表の単勝オッズから人気を作る
    old = LocalRaceMessage().marked(_forecast("当日"), BATTLE_BETS).set_index("horse_no")
    assert old.loc[3, "win_odds"] == 14.2 and old.loc[3, "popularity"] == 4


def test_流れに確率の無い馬は_predict_の値のまま() -> None:
    marks = LateMarks({3: "◎"}, {}, {3: 0.40}, {3: 0.08})
    late = LateBets((), "買う馬らしさ 0.50（0.55 以上で買う）", "11051015", 0.91, SKIP, marks)
    table = LocalRaceMessage().card(_forecast("当日"), RACE, {}, late=late).table.set_index("horse_no")
    assert table.loc[7, "probability"] == 0.78 and table.loc[7, "win_probability"] == 0.35
    assert table.loc[7, "place_value"] == 1.10 and table.loc[7, "win_value"] == 1.05


def test_勝負のレースの文は_見出し_期待度_印の行_買い目() -> None:
    message = LocalRaceMessage()
    card = message.card(_forecast("当日"), RACE, {}, late=BATTLE_BETS)
    assert message.describe(card).splitlines() == [
        "**笠松 1R（10:25 発走）** 地方の予想・当日の時点",
        "期待度 S（勝負のレース。線への近さ 1.10）",
        "◎ 3 ヨンバン（4番人気）：" + TOP_REASON,
        "○ 7 イチバン（2番人気）",
        "▲ 4 ニバン（1番人気）",
        "△ 2 ゴバン（5番人気）・8 サンバン（3番人気）",
        "☆ 5 ハチバン（8番人気）：穴の理由",
        "注 1 ロクバン（6番人気）：3着以内の確率が ○▲△△ の次",
        "消 6 ナナバン（7番人気）：消の理由",
        "買い目（型: 勝負・1点 100円・合計 10点 1,000円）:",
        "- 単勝 3◎（決めたときの単勝 14.2倍）100円",
        "- 馬単 3◎ → 7○（1点 100円）",
        "- 3連単 3◎ → 7○ → 4▲,8△,2△（3点 300円）",
        "- ワイド 3◎ − 7○（1点 100円）",
        "- 馬連 3◎ − 7○（1点 100円）",
        "- 3連複 3◎ − 7○ − 4▲,8△,2△（3点 300円）",
    ]
    assert card.badge == "期待度 S" and card.footer.label == "買い目" and card.footer.notes == ()
    assert card.footer.lines == ("単勝 3◎（決めたときの単勝 14.2倍）100円", "馬単 3◎ → 7○（1点 100円）", "3連単 3◎ → 7○ → 4▲,8△,2△（3点 300円）",
                                 "ワイド 3◎ − 7○（1点 100円）", "馬連 3◎ − 7○（1点 100円）", "3連複 3◎ − 7○ − 4▲,8△,2△（3点 300円）")
    assert card.footer.total == "合計 10点 1,000円（1点 100円）"


def test_見送りのレースは_印は出して_買い目は_なしと理由() -> None:
    message = LocalRaceMessage()
    card = message.card(_forecast("当日"), RACE, {7: 5}, late=SKIP_BETS)
    lines = message.describe(card).splitlines()
    assert lines[1] == "期待度 A（見送り。線への近さ 0.91。1.00 以上で勝負のレース）" and card.badge == "期待度 A"
    assert lines[2].startswith("◎ 3 ヨンバン（4番人気）：") and lines[-2] == "消 6 ナナバン（7番人気）：消の理由"
    assert lines[-1] == "買い目: なし（型: 見送り。買う馬らしさ 0.50（0.55 以上で買う））"
    assert card.footer.none and card.footer.notes == ("型: 見送り。買う馬らしさ 0.50（0.55 以上で買う）",)


def test_流れの印が無ければ_予想の確率だけで印を付ける_1番人気は本命にせず_消と星は付けない() -> None:
    message = LocalRaceMessage()
    none = LateBets.none("時系列オッズの断面がまだ無い")
    card = message.card(_forecast("当日"), RACE, {}, late=none)
    assert message.describe(card).splitlines() == [
        "**笠松 1R（10:25 発走）** 地方の予想・当日の時点",
        "期待度 なし（見込みを出せない: 時系列オッズの断面がまだ無い）",
        "◎ 7 イチバン（2番人気）：1番人気を除いて、勝つ確率がいちばん高い馬",
        "○ 4 ニバン（1番人気）",
        "▲ 8 サンバン（3番人気）",
        "△ 3 ヨンバン（4番人気）・2 ゴバン（5番人気）",
        "注 1 ロクバン（6番人気）：3着以内の確率が ○▲△△ の次",
        "買い目: なし（時系列オッズの断面がまだ無い）",
    ]
    assert card.badge == "" and list(card.table["mark"]) == ["◎", "○", "▲", "△", "△", "注", "－", "－"]
    assert card.footer.none and card.footer.notes == ("時系列オッズの断面がまだ無い",)
    plain = message.card(_forecast("当日"), RACE, {})                        # 直前の買い目のファイルが無い組み立て
    assert message.describe(plain).splitlines()[1] == "期待度 なし（見込みを出せない）" and "買い目" not in message.describe(plain)
    assert plain.footer.none and plain.footer.notes == ()


def test_予想の確率だけで付けるときも_1番人気は本命にしない() -> None:
    forecast = _forecast("当日")
    forecast["rows"][1][7] = 0.50                                             # 1番人気の 4番（ニバン）の勝つ確率を、全頭でいちばん高くする
    card = LocalRaceMessage().card(forecast, RACE, {}, late=LateBets.none("時系列オッズの断面がまだ無い"))
    table = card.table.set_index("horse_no")
    assert table.loc[7, "mark"] == "◎" and table.loc[4, "mark"] == "○"         # ◎ は 1番人気を除いた勝つ確率1位。1番人気は相手に入る
    assert table.loc[4, "popularity"] == 1 and table.loc[7, "popularity"] == 2


def test_前日の時点は_流れの印も買い目も期待度も使わず_その旨を書く() -> None:
    message = LocalRaceMessage()
    card = message.card(_forecast("前日"), RACE, {}, late=BATTLE_BETS)
    text = message.describe(card)
    assert "前日の時点（馬体重が届く前なのでオッズだけ）" in text.splitlines()[0]
    assert text.splitlines()[1] == "期待度 なし（馬体重が届く前の前日の時点では出さない。当日の時点で出す）" and card.badge == ""
    assert text.splitlines()[2] == "◎ 7 イチバン（2番人気）：1番人気を除いて、勝つ確率がいちばん高い馬" and "買い目" not in text
    assert card.footer.none and card.footer.notes == ("馬体重が届く前の前日の時点では出さない",)


def test_レース一覧に無ければ_predict_の見出しを使う() -> None:
    message = LocalRaceMessage()
    card = message.card(_forecast("当日"), None, {})
    assert message.describe(card).startswith(f"**{RID}（2026-11-05）の予測: 当日の時点** 地方の予想・当日の時点")


def test_組み立てると_保存してある直前の買い目を読んで_文と_保存した表の画像の添付(tmp_path: Path) -> None:
    store = LocalForecastStore(tmp_path)
    store.path(RID).parent.mkdir(parents=True)
    store.path(RID).write_text(json.dumps(_forecast("当日"), ensure_ascii=False), encoding="utf-8")
    message = LocalRaceMessage(store=store, schedule=_Schedule(), frames=_Frames(), jockeys=_Jockeys())
    before = message.build(RID)
    assert before.text.startswith("**笠松 1R（10:25 発走）** 地方の予想・当日の時点") and "買い目" not in before.text
    assert before.attachments == (store.image_path(RID),) and store.image_path(RID).stat().st_size > 0
    LateBetFile().write(store.late_path(RID), BATTLE_BETS)
    after = message.build(RID).text
    assert after.splitlines()[2].startswith("◎ 3 ヨンバン（4番人気）：") and after.splitlines()[-7] == "買い目（型: 勝負・1点 100円・合計 10点 1,000円）:"


class _Styles:
    def read(self, rid: str) -> dict[int, str]:
        return {7: "逃げ", 4: "差し"}


def test_推定脚質を表の中身に渡す(tmp_path: Path) -> None:
    store = LocalForecastStore(tmp_path)
    store.path(RID).parent.mkdir(parents=True)
    store.path(RID).write_text(json.dumps(_forecast("当日"), ensure_ascii=False), encoding="utf-8")
    seen = []

    class _Image:
        def draw(self, card):
            seen.append(card)
            from PIL import Image
            return Image.new("RGB", (1, 1))

    LocalRaceMessage(store=store, schedule=_Schedule(), frames=_Frames(), jockeys=_Jockeys(), image=_Image(), styles=_Styles()).build(RID)
    assert seen[0].styles == {7: "逃げ", 4: "差し"}


class _Tendencies:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def of(self, rid: str, venue: str) -> TrackTendency:
        self.calls.append((rid, venue))
        return TrackTendency(venue, "ダート", PositionCounts(2, 6, 1, 2, 3), PositionCounts(100, 300, 150, 100, 50))


def test_先に終わったレースがあれば_見出しの下に馬場の傾向の行(tmp_path: Path) -> None:
    store = LocalForecastStore(tmp_path)
    store.path(RID).parent.mkdir(parents=True)
    store.path(RID).write_text(json.dumps(_forecast("当日"), ensure_ascii=False), encoding="utf-8")
    tendencies = _Tendencies()
    notice = LocalRaceMessage(store=store, schedule=_Schedule(), frames=_Frames(), jockeys=_Jockeys(), tendencies=tendencies).build(RID)
    assert tendencies.calls == [(RID, "笠松")]
    lines = notice.text.splitlines()
    assert lines[1] == "期待度 なし（見込みを出せない）"   # 直前の買い目のファイルが無い組み立て
    assert lines[2] == "馬場 笠松・ダート（ここまで2R）: 後ろから差せる。3着以内6頭の4角は 前 1・中 2・後ろ 3（過去3年の笠松・ダートは 前 50%・中 33%・後ろ 17%）"
    assert lines[3].startswith("◎ 7 イチバン（2番人気）：")


def test_印の字は_通知の印の並びと同じ() -> None:
    from 今週の予想 import mark_rule
    from 地方の直前の買い目 import late_marks

    assert (late_marks.TOP_MARK, late_marks.STAR_MARK, late_marks.NOTE_MARK, late_marks.OUT_MARK) == (
        mark_rule.TOP_MARK, mark_rule.VALUE_MARK, mark_rule.NOTE_MARK, mark_rule.OUT_MARK)
    assert {late_marks.SECOND_MARK, late_marks.THIRD_MARK, late_marks.FOURTH_MARK} <= set(mark_rule.MARK_ORDER)


def test_高知ファイナルの買い目は最後に出し_出せなければ理由_ファイルが無ければ出さない(tmp_path: Path) -> None:
    from 高知ファイナルの買い目.final_bet_file import FinalBetFile
    from 高知ファイナルの買い目.final_bets import FinalBets

    bets = FinalBets(5, (1, 2, 3), 1, {"単勝": ((5,),), "馬単": ((5, 1), (5, 2))}, 0.7, 0.85, "11051015")
    message = LocalRaceMessage()
    for title in ("当日", "前日"):                       # 時点を問わず出す
        lines = message.describe(message.card(_forecast(title), RACE, {}, kochi_final=bets)).splitlines()
        assert lines[-5:] == ["高知ファイナルの予想（荒れる前提・確かめ中）（1点 100円・合計 3点 300円）:", "- ◎5 ○1 ▲2 △3（1番人気 1 は ◎ にしない）",
                              "- 単勝 5（1点 100円）", "- 馬単 5→1 / 5→2（2点 200円）",
                              "- 複勝・ワイド・3連複: 見送り（◎ の複勝の見込み 0.70。0.85 以上で買う）"]
    none = message.describe(message.card(_forecast("当日"), RACE, {}, kochi_final=FinalBets.none("時系列オッズの断面がまだ無い")))
    assert none.splitlines()[-1] == "高知ファイナルの予想（荒れる前提・確かめ中）: なし（時系列オッズの断面がまだ無い）"
    assert "高知ファイナル" not in message.describe(message.card(_forecast("当日"), RACE, {}))
    store = LocalForecastStore(tmp_path)
    store.path(RID).parent.mkdir(parents=True)
    store.path(RID).write_text(json.dumps(_forecast("当日"), ensure_ascii=False), encoding="utf-8")
    built = LocalRaceMessage(store, _Schedule(), frames=_Frames(), jockeys=_Jockeys())
    before = built.build(RID).text
    FinalBetFile().write(store.kochi_final_path(RID), bets)
    after = built.build(RID).text
    assert "高知ファイナル" not in before and after.startswith(before) and "◎5 ○1 ▲2 △3" in after
