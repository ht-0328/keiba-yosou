"""候補案の比較（通知の記録の候補案を、今の決まりと同じレースで比べる表）のテスト。値は架空。元DB は合成DB。"""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

from 今週の予想 import full_field_type_candidate, place_only_candidate
from 今週の予想.candidate_plans import CandidatePlans
from 今週の予想.decision_inputs import DecisionInputs
from 今週の予想.tests.test_candidate_plans import DANGER, FLAT, ODDS, TOP3, _place
from 今週の予想.tests.typed_sample import typed_forecast
from 今週の予想.typed_decision import TypedDecision
from 今週の予想.typed_forecast import TypedForecast
from 発走前の通知.notice_record import NoticeRecord
from 発走前の通知.notice_record_store import NoticeRecordStore

from 候補案の比較.candidate_days import CandidateDays
from 候補案の比較.candidate_race import CandidateRace
from 候補案の比較.coverage_report import CoverageReport
from 候補案の比較.paired_interval import PairedInterval
from 候補案の比較.place_candidate_report import PlaceCandidateReport
from 候補案の比較.type_candidate_report import TypeCandidateReport

#: 合成DB で結果と払戻のあるレース（2024-04-06 東京 1R）。
FINISHED = "2024040605010101"


class _Payouts:
    """複勝 5 が 250円、複勝 6 が 900円、単勝 5 が 1,200円。ほかは外れ。"""

    def yen(self, race_id: str, ticket_type: str, combo: str) -> int | None:
        return {("複勝", "05"): 250, ("複勝", "06"): 900, ("単勝", "05"): 1200}.get((ticket_type, combo), 0)


def _record(forecast: dict, rid: str = "2026121906050411", day: int = 19) -> NoticeRecord:
    """``forecast`` を通知して投稿できた、という通知の記録（判断・入力・候補案は、通知と同じ作り方）。"""
    typed = TypedForecast.of(forecast, {})
    made_at = datetime(2026, 12, day, 15, 20)
    return NoticeRecord(NoticeRecord.id_of(rid, made_at), rid, made_at, None, "", "当日", 22, 22, "テスト", TypedDecision.of(forecast, typed),
                        delivery="成功", candidates=CandidatePlans().of(forecast, typed, {}), inputs=DecisionInputs().of(forecast))


def _race(forecast: dict, placed: tuple[int, ...], not_ran: tuple[int, ...] = (), **parts) -> CandidateRace:
    return CandidateRace(_record(forecast, **parts), frozenset(placed), frozenset(not_ran), _Payouts())


def _danger_race(placed: tuple[int, ...] = (5, 1, 3), **parts) -> CandidateRace:
    """3番人気の 3 を消すレース。今の決まりは的中狙い（買わない）、候補は期待値狙い（◎ 5 の買い目を買う）。"""
    return _race(typed_forecast(FLAT, ODDS, top3=TOP3, extras={3: DANGER, **_place({5: 3.0, 6: 4.0})}), placed, **parts)


def test_精算は_出走しなかった馬を含む点を返還に分ける() -> None:
    race = _danger_race(not_ran=(6,))
    assert race.settle([("単勝", "05", 1000), ("複勝", "06", 500), ("馬単", "0506", 300), ("謎", "05", 100)]) == (1100, 12000, 800)
    assert race.day == date(2026, 12, 19) and race.candidate("無い案") is None and len(race.horses()) == 8


def test_型の候補は_残りの馬の誤差と_型が変わるレースの買い目を並べる() -> None:
    plain = _race(typed_forecast(FLAT, ODDS, top3=TOP3), (5, 1, 3), rid="2026121906050412")       # 消 のいないレース（誤差にも型の変化にも入らない）
    errors, changes = TypeCandidateReport().build([_danger_race(), plain])
    # 残りの 7頭（3 は 消）。今は 1.25 倍に配り直した確率、候補は全頭の確率
    spread = {number: min(1.0, TOP3[number] * 1.25) for number in TOP3 if number != 3}
    now = sum((spread[number] - (number in (5, 1))) ** 2 for number in spread) / 7
    raw = sum((TOP3[number] - (number in (5, 1))) ** 2 for number in spread) / 7
    assert errors.rows[0][:4] == ["馬ごとの平均", f"{now:.4f}", f"{raw:.4f}", f"{raw - now:+.4f}"]
    assert errors.rows[1][:4] == ["レースごとの平均の平均", f"{now:.4f}", f"{raw:.4f}", f"{raw - now:+.4f}"]
    assert "消 のいたレース 1・残りの馬 7頭" in errors.note
    assert changes.rows[0] == ["型が変わるレース", "1／2", "的中狙い → 期待値狙い 1"]
    assert changes.rows[1][:2] == ["そのレースで1・2番人気が3着以内に来た頭数（平均）", "1.00"]     # 1番人気の 1 だけ来た
    # 今の決まりは的中狙いで買わない。候補は ◎ 5 と ☆ 6 の買い目を買い、単勝 5（1,000円 → 12,000円）・複勝 5（1,000円 → 2,500円）・
    # 複勝 6（500円 → 4,500円。偽の払戻は着順を見ない）が当たる
    assert changes.rows[2] == ["今の決まりの買い目", "0レース買って 0レース的中", "0円 → 0円（回収率 -）"]
    assert changes.rows[3] == ["候補の買い目", "1レース買って 1レース的中", "7,300円 → 19,000円（回収率 260.3%）"]


def test_型の候補は_出走しなかった馬を誤差に入れない() -> None:
    errors, _ = TypeCandidateReport().build([_danger_race(not_ran=(8,))])
    assert "残りの馬 6頭" in errors.note


def test_複勝の候補は_今の決まりと候補を_買った馬ごとに並べる() -> None:
    # ◎ 5: 今は 1,000円（複勝 2.4 倍 × 0.35 = 0.84 で候補は買わない）。☆ 6: 今は 500円、候補も 500円（0.25 × 4.0 = 1.00）
    first = _race(typed_forecast(FLAT, ODDS, top3=TOP3, extras=_place({5: 2.4, 6: 4.0})), (5, 6, 1))
    table = PlaceCandidateReport().build([first])[0]
    assert table.rows == [["今の決まり", 2, 2, "100.0%", "1,500円", "7,000円", "466.7%"],
                          ["候補", 1, 1, "100.0%", "500円", "4,500円", "900.0%"],
                          ["両方が買った馬（今の金額）", 1, 1, "100.0%", "500円", "4,500円", "900.0%"],
                          ["今だけが買った馬", 1, 1, "100.0%", "1,000円", "2,500円", "250.0%"],
                          ["候補だけが買った馬", 0, 0, "-", "0円", "0円", "-"]]
    assert "◎ と ☆ の馬 2頭（1レース）" in table.note
    # 出走しなかった馬の複勝は、どちらにも数えない
    scratched = _race(typed_forecast(FLAT, ODDS, top3=TOP3, extras=_place({5: 2.4, 6: 4.0})), (5, 1, 2), not_ran=(6,))
    assert PlaceCandidateReport().build([scratched])[0].rows[0] == ["今の決まり", 1, 1, "100.0%", "1,000円", "2,500円", "250.0%"]


def test_差の区間は_開催日ごとにまとめて選び直し_行が無ければ出さない() -> None:
    assert PairedInterval().of([]) is None
    assert PairedInterval().of([(date(2026, 12, 19), 0.0, 0.0, 100.0, 0.0)]) is None          # 今の決まりが1点も買っていない
    days = [date(2026, 12, day) for day in (19, 20, 26, 27)]
    same = PairedInterval().of([(day, 100.0, 80.0, 100.0, 80.0) for day in days])
    assert same == (0.0, 0.0)
    better = PairedInterval().of([(day, 100.0, 50.0 + 10 * index, 100.0, 90.0 + 10 * index) for index, day in enumerate(days)])
    assert better[0] > 0 and round(better[0], 6) == round(better[1], 6) == 0.4               # どの日も候補が 40 ポイント高い


def test_件数の表は_比べたレースと_候補案の記録のあるレースを数える() -> None:
    unjudged = {**typed_forecast(FLAT, ODDS, top3=TOP3), "public_rule": {}}
    races = [_danger_race(), _race(unjudged, (1, 2, 3), rid="2026121906050412", not_ran=(4,))]
    table = CoverageReport().build(races, {"通知の記録のある開催日": 1, "投稿できた通知のレース": 3, "結果の届いたレース": 2})
    assert dict(map(tuple, table.rows)) == {
        "通知の記録のある開催日": 1, "投稿できた通知のレース": 3, "結果の届いたレース": 2, "型を判定できたレース": 1, "買い目を出したレース": 0,
        "出走しなかった馬のいたレース": 1, f"候補案「{full_field_type_candidate.NAME}」の記録のあるレース": 1,
        f"候補案「{place_only_candidate.NAME}」の記録のあるレース": 1, "候補案の版 1 のレース": 2}


def test_期間のレースは_投稿できた通知の記録と結果のあるものだけ読む(tmp_path: Path, card_db: Path) -> None:
    records = NoticeRecordStore(tmp_path / "通知の記録")
    forecast = typed_forecast(FLAT, ODDS, top3=TOP3)
    typed = TypedForecast.of(forecast, {})
    posted = NoticeRecord(NoticeRecord.id_of(FINISHED, datetime(2024, 4, 6, 9, 50)), FINISHED, datetime(2024, 4, 6, 9, 50), None, "", "当日", 22, 22,
                          "テスト", TypedDecision.of(forecast, typed), candidates=CandidatePlans().of(forecast, typed, {}))
    records.save(posted)
    days = CandidateDays(records, card_db)
    assert days.read(date(2024, 4, 1), date(2024, 4, 30)) == [] and days.counts["投稿できた通知のレース"] == 0     # 投稿できたと書くまでは数えない
    records.mark_posted(posted.notice_id, datetime(2024, 4, 6, 9, 51))
    races = days.read(date(2024, 4, 1), date(2024, 4, 30))
    assert [race.rid for race in races] == [FINISHED] and len(races[0].placed) == 3
    assert days.counts == {"通知の記録のある開催日": 1, "投稿できた通知のレース": 1, "結果の届いたレース": 1}
    # 通知の記録の無い期間は、元DB を開かない（無い DB を渡しても落ちない）
    assert CandidateDays(records, tmp_path / "無い.duckdb").read(date(2025, 1, 1), date(2025, 1, 31)) == []
