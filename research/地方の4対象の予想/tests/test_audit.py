"""監査の部品のテスト（作り物の小さなデータだけを使う）。"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
for folder in (ANALYSIS / "audit", ANALYSIS):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import a01_schedule  # noqa: E402
import a03_payout_consistency as consistency  # noqa: E402
import a05_future_leak as leak  # noqa: E402
import a10_odds_cadence as cadence  # noqa: E402
import notify_log  # noqa: E402
import plain_settle  # noqa: E402


def race(**changes) -> plain_settle.Race:
    """8頭（1〜8枠に1頭ずつ）と、8枠に2頭目の9番がいるレース。"""
    frame = {**{number: number for number in range(1, 9)}, 9: 8}
    paid = {("単勝", "03"): 250, ("馬単", "0307"): 1200, ("馬連", "0307"): 700, ("枠連", "37"): 600, ("3連複", "010307"): 1500}
    return plain_settle.Race(**{"paid": paid, "frame": frame, **changes})


def test_順番の無い券種は_馬番の並びを変えても当たる() -> None:
    assert plain_settle.payout("馬連", (7, 3, 0), race()) == 700
    assert plain_settle.payout("3連複", (7, 1, 3), race()) == 1500


def test_馬単は_順番が違えば外れる() -> None:
    assert plain_settle.payout("馬単", (3, 7, 0), race()) == 1200
    assert plain_settle.payout("馬単", (7, 3, 0), race()) == 0


def test_発売のあとにいなくなった馬の組は_100円が返る() -> None:
    gone = race(gone={5}, sold_after={5})
    assert plain_settle.payout("馬連", (3, 5, 0), gone) == 100
    assert plain_settle.payout("馬連", (3, 7, 0), gone) == 700


def test_枠連は_枠の馬が残っていれば返らない() -> None:
    gone = race(gone={9}, sold_after={9})
    assert not plain_settle.is_refund("枠連", (3, 8, 0), gone)
    assert plain_settle.is_refund("枠連", (8, 8, 0), gone)          # 同じ枠どうしは、相手がいなくなったので返る


def test_枠の馬が全部いなくなると_枠連が返る() -> None:
    assert plain_settle.is_refund("枠連", (3, 5, 0), race(gone={5}, sold_after={5}))


def test_発売の前にいなくなった馬は_返還にしない() -> None:
    assert not plain_settle.is_refund("単勝", (5, 0, 0), race(gone={5}))


def test_特払は_外れの全部に払う() -> None:
    assert plain_settle.payout("馬単", (1, 2, 0), race(paid={("馬単", "0000"): 70})) == 70


def test_着順から作る的中の組_ふつうのレース() -> None:
    found = consistency.winners([(1, 3, 3), (2, 7, 7), (3, 1, 1), (4, 2, 2)], 3)
    assert {("単勝", 3, 0, 0), ("馬単", 3, 7, 0), ("馬連", 3, 7, 0), ("3連複", 1, 3, 7), ("3連単", 3, 7, 1), ("ワイド", 1, 7, 0), ("複勝", 1, 0, 0)} <= found
    assert ("馬単", 7, 3, 0) not in found and ("ワイド", 2, 3, 0) not in found


def test_着順から作る的中の組_3着の同着() -> None:
    found = consistency.winners([(1, 3, 3), (2, 7, 7), (3, 1, 1), (3, 2, 2)], 3)
    assert {("3連単", 3, 7, 1), ("3連単", 3, 7, 2)} <= found
    assert ("ワイド", 1, 2, 0) not in found          # 3着どうしの組は当たりにならない


def test_着順から作る的中の組_1着の同着() -> None:
    found = consistency.winners([(1, 3, 3), (1, 7, 7), (3, 1, 1)], 3)
    assert {("単勝", 3, 0, 0), ("単勝", 7, 0, 0), ("馬単", 3, 7, 0), ("馬単", 7, 3, 0), ("馬連", 3, 7, 0)} <= found


def test_公式の日程から_日付だけを拾う(tmp_path: Path) -> None:
    (tmp_path / "2025.txt").write_text("1月 22日(水) 大井\n2月5日（水） 川崎\n5月5日(月) 船橋 5月5日(月) 名古屋\n1着賞金 8000 万円", encoding="utf-8")
    assert a01_schedule.official_days(2025, tmp_path) == Counter({"01-22": 1, "02-05": 1, "05-05": 2})


def test_日程の食い違いは_どちらにだけあるかを返す() -> None:
    assert a01_schedule.compare(Counter({"01-22": 1, "05-05": 2}), Counter({"01-22": 1, "05-05": 1, "08-14": 1})) == {"公式だけ": {"05-05": 1}, "手元だけ": {"08-14": 1}}


def test_通知の記録から_1レースの時刻を拾う(tmp_path: Path) -> None:
    path = tmp_path / "進み具合-地方-2026-12-20.log"
    path.write_text("\n".join(["17:50:01 大井 9R（18:00 発走）: 速報を取り込んで予想します", "17:50:20 速報 0B30（2026122044010109）が終わりました", "17:51:20 2026122044010109 の予想（地方）が終わりました（60 秒）",
                               "17:51:23 大井 9R（18:00 発走）: 投稿しました"]), encoding="utf-8")
    notice, = notify_log.read(path)
    assert (notice.race_id, notice.posted - notice.started, notice.post - notice.posted) == ("2026122044010109", 82, 517)


def test_当時の表は_その日の結果とその後の行を持たない() -> None:
    facts = pd.DataFrame({"race_id": ["a", "b", "c"], "race_date": ["2025-01-01", "2025-01-02", "2025-01-03"], "abnormal": ["0", "3", "0"], "ran": [True, False, True], **{name: [1.0, 2.0, 3.0] for name in leak.RESULT_COLUMNS}})
    then = leak.as_of(facts, "2025-01-02")
    assert then["race_id"].tolist() == ["a", "b"]
    assert then.loc[0, "finish"] == 1.0 and np.isnan(then.loc[1, "finish"])
    assert then.loc[1, "abnormal"] == "0" and then.loc[1, "ran"]          # 除外は朝には分からない


def test_当日の結果を使う材料だけが_違いとして出る() -> None:
    now = pd.DataFrame({"race_id": ["a", "b"], "horse_no": [1, 1], "f_ok": [1.0, 2.0], "f_leak": [0.5, 0.9]})
    then = now.assign(f_leak=[0.5, np.nan])
    found = leak.differences(then, now).set_index("材料")["違う行の割合"]
    assert found["f_ok"] == 0 and found["f_leak"] == 0.5


def test_発表の間隔は_発走前の決めた分だけを見る() -> None:
    minutes = np.array([600, 630, 640, 645, 650, 655, 660, 670])          # 発走は 660 分（11:00）
    assert cadence.gaps_of(minutes, 30, 660) == (5.0, 6)                   # 630〜660 の6つ。あとの 670 は入れない
    assert cadence.gaps_of(minutes, 15) == (7.5, 3)                        # 発走時刻が無ければ、最後の発表（670）から 15 分


def test_発表が2つ未満なら_間隔は出さない() -> None:
    assert cadence.gaps_of(np.array([600, 660]), 30, 660) is None
