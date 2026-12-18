"""NoticeRecord・NoticeRecordStore（中央の通知の記録）のテスト。値は架空。"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

import pytest

from 今週の予想.typed_decision import TypedDecision

from 発走前の通知.notice_record import FAILED, PENDING, POSTED, NoticeRecord
from 発走前の通知.notice_record_store import NoticeRecordStore

RID, OTHER = "2026121906050411", "2026121906050412"
DAY = date(2026, 12, 19)
MADE = datetime(2026, 12, 19, 15, 20, 12)
DECISION = TypedDecision("期待値狙い", "期待値狙い", {5: "◎", 7: "○", 3: "－"}, (("単勝", "05", 1000, "印"), ("3連複", "030507", 200, "重賞")),
                         stakes_state="買い目あり", parts=("単勝 5 1,000円",), mark_reasons={5: "期待値 1.26"})


def _record(rid: str = RID, made_at: datetime = MADE, decision: TypedDecision = DECISION) -> NoticeRecord:
    return NoticeRecord(NoticeRecord.id_of(rid, made_at), rid, made_at, datetime(2026, 12, 19, 15, 30), "2026-12-19T15:19:40", "当日", 21, 22,
                        "テストモデル", decision)


def test_通知IDは_ridと作った時刻から作る() -> None:
    assert _record().notice_id == "2026121906050411-20261219T152012"


def test_記録は_書いて読み直しても同じ(tmp_path: Path) -> None:
    store = NoticeRecordStore(tmp_path)
    record = _record()
    path = store.save(record)
    assert path == tmp_path / "2026-12-19" / "2026121906050411-20261219T152012.json"
    assert store.load(record.notice_id) == record and record.delivery == PENDING
    assert store.load("2026121906050411-20261219T000000") is None


def test_投稿の結果は_同じ通知の記録に書く(tmp_path: Path) -> None:
    store = NoticeRecordStore(tmp_path)
    record = _record()
    store.save(record)
    store.mark_failed(record.notice_id, MADE + timedelta(seconds=3), "ConnectionError: 届かない")
    failed = store.load(record.notice_id)
    assert (failed.delivery, failed.failure, failed.posted) == (FAILED, "ConnectionError: 届かない", False)
    store.mark_posted(record.notice_id, MADE + timedelta(seconds=9))
    posted = store.load(record.notice_id)
    assert (posted.delivery, posted.delivered_at, posted.failure, posted.posted) == (POSTED, MADE + timedelta(seconds=9), "", True)
    assert posted.decision == DECISION                      # 判断は書き換わらない
    with pytest.raises(LookupError, match="通知の記録がありません"):
        store.mark_posted("2026121906050411-20261219T000000", MADE)


def test_精算するのは_投稿できた記録のうち_いちばん後の1つだけ(tmp_path: Path) -> None:
    store = NoticeRecordStore(tmp_path)
    later = TypedDecision("高配当狙い", "高配当狙い", {2: "◎"}, (("複勝", "02", 500, "印"),))
    first, second, third = _record(), _record(made_at=MADE + timedelta(minutes=2), decision=later), _record(made_at=MADE + timedelta(minutes=4))
    for record in (first, second, third):
        store.save(record)
    assert store.settled(DAY) == {}                         # 投稿できた記録が無ければ、精算するものは無い
    store.mark_posted(first.notice_id, MADE)
    assert store.settled(DAY)[RID].decision == DECISION
    # 通知し直して投稿できたら、後のほうだけを精算する（前の記録は消さない。同じレースを二重に数えない）
    store.mark_posted(second.notice_id, MADE + timedelta(minutes=2))
    assert store.settled(DAY)[RID].decision == later and len(store.load_day(DAY)) == 3
    # いちばん後に作った通知が投稿に失敗したら、その前の投稿できた記録を精算する
    store.mark_failed(third.notice_id, MADE + timedelta(minutes=4), "失敗")
    assert store.settled(DAY)[RID].notice_id == second.notice_id


def test_レースごとに精算する記録を選び_記録の無い日は空(tmp_path: Path) -> None:
    store = NoticeRecordStore(tmp_path)
    for record in (_record(), _record(OTHER, MADE + timedelta(minutes=30))):
        store.save(record)
        store.mark_posted(record.notice_id, record.made_at)
    assert set(store.settled(DAY)) == {RID, OTHER}
    assert store.settled(date(2026, 12, 20)) == {} and store.load_day(date(2026, 12, 20)) == []
