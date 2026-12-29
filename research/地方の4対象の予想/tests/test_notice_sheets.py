"""対象ごとの判断から通知の中身（RaceSheet）を作るつなぎのテスト（作り物のレースだけを使う）。

対象ごとのフォルダに同じ名前の部品があるので、ここで動かすつなぎは高知だけ。ほかの対象のつなぎは、本物のレースの全部で n03_samples.py が確かめる。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
for folder in (ANALYSIS, ANALYSIS / "notice"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import base  # noqa: E402
import sheet_kochi  # noqa: E402
import decision  # noqa: E402
import items  # noqa: E402
import notice_text  # noqa: E402
import race_view  # noqa: E402
import records  # noqa: E402
from material import Material  # noqa: E402
from race_facts import RaceFacts, clock, race_title, rough  # noqa: E402

RACE, SIZE = "2026010154010112", 5


def view() -> race_view.RaceView:
    """前の馬番ほど強い 5 頭。着順の確率は、強さの割合で順に決まる。"""
    power = np.arange(SIZE, 0, -1.0)
    order = np.zeros((SIZE,) * 3)
    for i, j, k in ((i, j, k) for i in range(SIZE) for j in range(SIZE) for k in range(SIZE) if len({i, j, k}) == 3):
        order[i, j, k] = power[i] / power.sum() * power[j] / (power.sum() - power[i]) * power[k] / (power.sum() - power[i] - power[j])
    return race_view.RaceView(RACE, np.arange(1, SIZE + 1), np.arange(1, SIZE + 1), np.array([2.0, 3.0, 5.0, 9.0, 20.0]), np.full(SIZE, np.nan), order, {}, ("単勝", "ワイド"))


def made(kind: str = decision.NORMAL) -> decision.Decision:
    return decision.Decision(RACE, base.KOCHI_FINAL, {2: "◎", 1: "○", 5: "☆", 3: "消"}, [("ワイド", 1, 2, 0, 200)], kind, "D" if kind == decision.FALLBACK else "A", ["理由"])


def facts(ages: dict[str, float]) -> RaceFacts:
    races = pd.DataFrame({"race_id": [RACE], "venue": ["54"], "race_no": [12], "name": ["ファイナルレース"], "subtitle": ["一発逆転"], "condition": [""], "post_time": ["2050"]}).set_index("race_id")
    entries = pd.DataFrame({"horse_no": range(1, SIZE + 2), "frame": range(1, SIZE + 2), "name": [f"ウマ{at}" for at in range(1, SIZE + 2)], "jockey": "騎手"})
    return RaceFacts(races, {RACE: entries}, ages, (0.2, 0.4), {decision.NORMAL: "通常の成績", decision.FALLBACK: "代替の成績"})


def test_高知の材料から24項目が埋まる() -> None:
    sheet = facts({RACE: 15.0}).sheet(sheet_kochi.material(view(), made(), False))
    out = notice_text.text(sheet)
    assert items.empty(sheet) == [] and len(items.ITEMS) == 24
    assert "20:35 の発表分" in out and "通常の成績" in out and "◎ 2番（2枠）ウマ2 騎手｜2番人気 3.0倍" in out          # 型は 混戦 なので、◎ は期待値で選んだ買う馬の 2番
    assert "レースの型: 混戦（予想の勝つ見込み: 1位の馬 33%・4番人気以下の合計 20%）" in out and "○ 1番（1枠）ウマ1 騎手｜1番人気 2.0倍" in out and "- ワイド: 1-2 200円" in out and "注意する人気馬: 3番 ウマ3" in out and "注目の穴馬: 5番 ウマ5" in out


def test_確率は頭数どおりに足し合わさる() -> None:
    table = sheet_kochi.horses_of(view(), False)
    assert [table[name].sum() for name in ("p_win", "p_top2", "p_top3")] == pytest.approx([1.0, 2.0, 3.0])


def test_代替では見込みの売れ方をオッズとして出さない() -> None:
    sheet = facts({RACE: 50.0}).sheet(sheet_kochi.material(view(), made(decision.FALLBACK), True))
    out = notice_text.text(sheet)
    assert sheet.horses["odds"].isna().all() and sheet.roughness is None and sheet.odds_time == ""
    assert "人気－ オッズ－" in out and "推奨度 D（代わりの買い目）" in out and "代替の成績" in out
    assert {"人気", "オッズ", "荒れやすさ"} <= set(items.empty(sheet))


def test_足りない列は止まる() -> None:
    with pytest.raises(ValueError, match="p_top3"):
        Material(made(), sheet_kochi.horses_of(view(), False).drop(columns="p_top3"), ("ワイド",))


def test_レース名() -> None:
    assert race_title("ＡＢカップ", "農", "") == "ABカップ"
    assert race_title("ＡＢカップ", "大臣賞典", "オープン") == "ABカップ 大臣賞典"
    assert race_title("", "", "Ｃ３　七　　　　") == "C3 七"


def test_時刻() -> None:
    assert [clock(minutes) for minutes in (905, 60, -30)] == ["15:05", "1:00", "前日 23:30"]


def test_荒れやすさはオッズのある馬だけで見る() -> None:
    horses = pd.DataFrame({"rank": [1.0, 2, 3, 4, np.nan], "odds": [2.0, 4, 8, 8, np.nan]})
    assert rough(horses, (0.05, 0.2)).chance == pytest.approx(0.125)
    assert rough(horses.assign(odds=np.nan), (0.05, 0.2)) is None


def test_成績の行は大きい当たりを除いた値も並べる(tmp_path: Path) -> None:
    path = tmp_path / "record.json"
    path.write_text(json.dumps({"ばんえい": {"通常": {"kind": "通常", "span": "2025-07〜2026-03", "minutes": 14, "races": 1200, "hit": 0.125, "rate": 1.5, "without5": 0.5}}}, ensure_ascii=False), encoding="utf-8")
    assert "1,200レース・的中率 12.5%・回収率 150.0%（払戻の大きい5件を除くと 50.0%）" in records.texts("ばんえい", path)["通常"]
    assert records.texts("南関東", path) == {} and records.texts("ばんえい", tmp_path / "無い.json") == {}
