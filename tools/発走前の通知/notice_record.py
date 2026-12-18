"""中央の通知1回ぶんの記録（通知した判断と、その時の版・時刻・投稿できたか）。"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any

from 今週の予想.typed_decision import TypedDecision

#: 投稿の結果。作っただけでまだ投稿していない・投稿できた・投稿に失敗した。
PENDING, POSTED, FAILED = "まだ", "成功", "失敗"
#: 時刻の書き方（秒まで）。
_SECONDS = "seconds"


@dataclass(frozen=True)
class NoticeRecord:
    """通知の文を作った時点で決めた判断（``TypedDecision``。型・全頭の印・買い目の点と金額・買わない理由）を、その時の版と時刻と一組で持つ。

    その日の結果は、投稿できた記録を精算する。あとで線や買い目の決まりを変えても、保存した予想を読み直して判定し直さないので、
    通知した内容と精算する内容が食い違わない。同じレースを予想し直して通知したら、別の記録になる（``notice_id`` が違う）。

    - ``notice_id``: 通知ID（``<rid>-<作った時刻>``）。
    - ``made_at``: 通知の文を作った時刻。``post_time``: 発走時刻（レースの一覧に無ければ None）。
    - ``forecast_made_at``・``timing``・``forecast_version``・``model``: 判定に使った予想の、作った時刻・時点・作り方の版・予想モデルの名前。
    - ``rule_version``: 判定したコードの版（``FORECAST_VERSION``。予想を作った版と違うことがある）。
    - ``delivery``・``delivered_at``・``failure``: 投稿の結果と、その時刻と、失敗の理由。
    - ``candidates``: 通知には出さずに並べて記録する候補案（名前 → 中身。採るかどうかを、あとで同じレースで比べるためのもの）。
    - ``inputs``: 判断に使った入力（そのときの全頭の値・出走できる馬番・入力の時刻。``DecisionInputs``）。予想の JSON は予想し直すと
      上書きされるので、通知のときの値をここに残す。

    例: 15:20:12 に作った 2026121906050411 の通知は ``2026121906050411-20261219T152012``。
    """

    notice_id: str
    rid: str
    made_at: datetime
    post_time: datetime | None
    forecast_made_at: str
    timing: str
    forecast_version: int | None
    rule_version: int
    model: str
    decision: TypedDecision
    delivery: str = PENDING
    delivered_at: datetime | None = None
    failure: str = ""
    candidates: dict[str, Any] | None = None
    inputs: dict[str, Any] | None = None

    @staticmethod
    def id_of(rid: str, made_at: datetime) -> str:
        return f"{rid}-{made_at:%Y%m%dT%H%M%S}"

    @property
    def posted(self) -> bool:
        return self.delivery == POSTED

    def delivered(self, when: datetime) -> NoticeRecord:
        return replace(self, delivery=POSTED, delivered_at=when, failure="")

    def undelivered(self, when: datetime, failure: str) -> NoticeRecord:
        return replace(self, delivery=FAILED, delivered_at=when, failure=failure)

    def to_dict(self) -> dict[str, Any]:
        return {"通知ID": self.notice_id, "rid": self.rid, "通知を作った時刻": self.made_at.isoformat(timespec=_SECONDS),
                "発走時刻": self.post_time.isoformat(timespec=_SECONDS) if self.post_time else None,
                "予想を作った時刻": self.forecast_made_at, "予想の時点": self.timing, "予想の版": self.forecast_version,
                "判定の版": self.rule_version, "予想モデル": self.model, "判断": self.decision.to_dict(),
                "投稿": {"結果": self.delivery, "時刻": self.delivered_at.isoformat(timespec=_SECONDS) if self.delivered_at else None,
                       "失敗の理由": self.failure},
                "候補案": self.candidates or {}, "入力": self.inputs or {}}

    @classmethod
    def from_dict(cls, body: dict[str, Any]) -> NoticeRecord:
        delivery = body.get("投稿") or {}
        version = body.get("予想の版")
        return cls(str(body["通知ID"]), str(body["rid"]), datetime.fromisoformat(body["通知を作った時刻"]), _time(body.get("発走時刻")),
                   str(body.get("予想を作った時刻") or ""), str(body.get("予想の時点") or ""), int(version) if version is not None else None,
                   int(body["判定の版"]), str(body.get("予想モデル") or ""), TypedDecision.from_dict(body["判断"]),
                   str(delivery.get("結果") or PENDING), _time(delivery.get("時刻")), str(delivery.get("失敗の理由") or ""),
                   dict(body.get("候補案") or {}) or None, dict(body.get("入力") or {}) or None)


def _time(text: str | None) -> datetime | None:
    return datetime.fromisoformat(text) if text else None
