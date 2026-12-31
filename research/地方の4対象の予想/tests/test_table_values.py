"""通知の全頭の表に出す期待値を、判断の材料に足す部品（analysis/live/table_values.py）と、南関東・ばんえいのつなぎ。作り物のデータだけで確かめる。"""

from __future__ import annotations

import sys
from pathlib import Path

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
for folder in (ANALYSIS, ANALYSIS / "live"):
    sys.path.insert(0, str(folder))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import base  # noqa: E402
import decision  # noqa: E402
import live_banei  # noqa: E402
import table_values  # noqa: E402
from material import Material  # noqa: E402

RACE = "2026123144140611"


def material(count: int = 3) -> Material:
    numbers = list(range(1, count + 1))
    horses = pd.DataFrame({"horse_no": numbers, "rank": [float(n) for n in numbers], "odds": [2.0 * n for n in numbers],
                           "p_win": [0.5 / n for n in numbers], "p_top2": [0.7 / n for n in numbers], "p_top3": [0.9 / n for n in numbers]})
    return Material(decision.Decision(RACE, base.SOUTH, {}, [], decision.SKIP, "－", ["架空"]), horses, {"単勝", "複勝"})


def payout(*numbers: int) -> pd.DataFrame:
    return pd.DataFrame({"ticket": "複勝", "a": list(numbers), "b": 0, "c": 0, "odds_hat": [9.9] * len(numbers), "payout_hat": [1.5 * n for n in numbers]})


def test_複勝の当たる確率は_8頭以上なら3着以内_5から7頭なら2着以内_4頭以下は無い() -> None:
    horses = material().horses
    assert table_values.place_chance(horses, 8) == pytest.approx({1: 0.9, 2: 0.45, 3: 0.3})
    assert table_values.place_chance(horses, 7) == pytest.approx({1: 0.7, 2: 0.35, 3: 0.7 / 3})
    assert table_values.place_chance(horses, 4) == {} and table_values.place_chance(horses.head(0), 8) == {}
    assert table_values.place_chance(horses.assign(p_top3=[0.9, np.nan, 0.3]), 8) == pytest.approx({1: 0.9, 3: 0.3})          # 確率の無い馬は入れない


def test_発売のときの頭数は_出走馬の表の行の数_読めなければ走る馬の数(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(base, "DATA", tmp_path)
    assert table_values.field_size(RACE, 7) == 7          # 表が無い
    pd.DataFrame({"race_id": [RACE] * 8 + ["ほかのレース"], "horse_no": list(range(1, 9)) + [1]}).to_parquet(tmp_path / "entries.parquet", index=False)
    assert table_values.field_size(RACE, 7) == 8          # 取消で 7 頭になっても、発売のときの 8 頭
    assert table_values.field_size("表に無いレース", 6) == 6


def test_複勝の期待値は_当たる確率に確定の払戻の見込みを掛ける(monkeypatch) -> None:
    asked = {}

    def fake(live_horses, live_frames, frames, target, minutes, date, sold):
        asked.update(frames=frames, target=target, minutes=minutes, date=date, sold=sold)
        return payout(1, 2)

    monkeypatch.setattr(table_values.pool_payout, "expected_payout", fake)
    seen = pd.DataFrame({"horse_no": [1, 2, 3], "win": [2.0, 4.0, 6.0]})
    found = table_values.place({1: 0.8, 2: 0.4, 3: 0.2}, seen, None, {1: 1, 2: 2, 3: 3}, base.SOUTH, 14, "2026-12-31")
    assert found == pytest.approx({1: 0.8 * 1.5, 2: 0.4 * 3.0})          # 見込みの無い馬（3番）は入れない
    assert asked == {"frames": {1: 1, 2: 2, 3: 3}, "target": base.SOUTH, "minutes": 14, "date": "2026-12-31", "sold": ("複勝",)}
    with pytest.raises(LookupError):
        table_values.place({}, seen, None, {1: 1}, base.SOUTH, 14, "2026-12-31")
    with pytest.raises(LookupError):
        table_values.place({1: 0.8}, seen.head(0), None, {1: 1}, base.SOUTH, 14, "2026-12-31")
    monkeypatch.setattr(table_values.pool_payout, "expected_payout", lambda *args, **more: payout())
    with pytest.raises(LookupError):
        table_values.place({1: 0.8}, seen, None, {1: 1}, base.SOUTH, 14, "2026-12-31")


def test_値を作れなくても止まらず_理由を残す() -> None:
    notes: dict = {}
    assert table_values.safely(lambda: {1: 1.2}, notes, "名前") == {1: 1.2} and notes == {}

    def broken() -> dict[int, float]:
        raise KeyError("係数が無い")

    assert table_values.safely(broken, notes, "名前") == {} and "作れなかった（KeyError" in notes["名前"]


def test_馬の表に_単勝と複勝の期待値の列を足す_値の無い馬は空() -> None:
    before = material()
    found = table_values.attach(before, {1: 1.14, 3: 0.8}, {2: 0.95})
    assert found.horses[table_values.WIN].tolist()[::2] == [1.14, 0.8] and np.isnan(found.horses[table_values.WIN].iloc[1])
    assert found.horses[table_values.PLACE].iloc[1] == 0.95 and found.horses[table_values.PLACE].iloc[[0, 2]].isna().all()
    assert found.decision is before.decision and table_values.WIN not in before.horses          # 判断と、もとの表は変えない
    only_win = table_values.attach(before, {1: 1.14}, {})
    assert table_values.WIN in only_win.horses and table_values.PLACE not in only_win.horses          # 複勝を作れなければ、複勝の列は足さない
    assert table_values.attach(before, {}, {2: 0.95}) is before          # 判断が単勝に値を付けなかったレースには、何も足さない


def test_ばんえいの単勝の値は_組の表の単勝の行から() -> None:
    table = pd.DataFrame({"ticket": ["単勝", "単勝", "単勝", "複勝", "馬連"], "a": [1, 2, 3, 1, 1], "b": [0, 0, 0, 0, 2], "ev": [1.34, 0.8, np.nan, 2.0, 1.5]})
    assert live_banei.single_values(table) == pytest.approx({1: 1.34, 2: 0.8})


def test_ばんえいの複勝の値は_通知の3着以内率と_券種の部品の払戻の見込みから(monkeypatch) -> None:
    seen = pd.DataFrame({"race_id": [RACE] * 3 + ["ほか"], "horse_no": [1, 2, 3, 1], "win": [2.0, 4.0, 6.0, 9.0], "place_low": 1.1, "place_high": 1.5})
    pairs = pd.DataFrame({"race_id": ["ほか"], "a": [1], "b": [2], "odds": [5.0]})
    asked = {}

    def fake(live_horses, live_frames, frames, target, minutes, date, sold):
        asked.update(horses=live_horses["horse_no"].tolist(), frames_table=live_frames, frames=frames, target=target, date=date)
        return payout(1, 2, 3)

    monkeypatch.setattr(live_banei.odds, "live", lambda target, period, minutes: (seen, pairs, None))
    monkeypatch.setattr(table_values.pool_payout, "expected_payout", fake)
    monkeypatch.setattr(table_values, "field_size", lambda race_id, running: 8)
    part = pd.DataFrame({"horse_no": [1, 2, 3], "waku": [1, 2, 3]})
    race = type("Race", (), {"race_id": RACE, "day": "2026-12-31"})()
    found = live_banei.place_values(race, material(), part)
    assert found == pytest.approx({1: 0.9 * 1.5, 2: 0.45 * 3.0, 3: 0.3 * 4.5})
    assert asked == {"horses": [1, 2, 3], "frames_table": None, "frames": {1: 1, 2: 2, 3: 3}, "target": base.BANEI, "date": "2026-12-31"}          # このレースの行だけ。枠連が無ければ None
