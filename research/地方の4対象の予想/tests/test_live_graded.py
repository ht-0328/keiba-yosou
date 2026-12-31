"""本番の交流重賞の部品（analysis/live/graded_*.py）。作り物の表で、研究の部品と同じ値になることを確かめる。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
sys.path.insert(0, str(ANALYSIS / "live"))

import graded_entry  # noqa: E402
import graded_ratings  # noqa: E402
from graded_model import YearModel  # noqa: E402
from graded_news import News  # noqa: E402

import c02_ratings  # noqa: E402


def runs(races: int = 40, horses: int = 12, field: int = 6, seed: int = 7) -> pd.DataFrame:
    """作り物の過去走（日付の順。1日1レース。ダートと芝が混ざる）。"""
    rng = np.random.default_rng(seed)
    rows = []
    for at in range(races):
        who = rng.choice(horses, field, replace=False)
        diff = np.sort(rng.gamma(2.0, 0.4, field))
        diff[0] = 0.0
        odds = rng.uniform(1.5, 40, field)
        for place, (horse, gap, price) in enumerate(zip(who, diff, odds), 1):
            rows.append({"race_id": f"R{at:03d}", "race_date": f"2026-{1 + at // 28:02d}-{1 + at % 28:02d}", "horse_no": place, "horse_id": f"H{horse:02d}", "surface": "芝" if at % 7 == 3 else "ダート", "distance_m": 1600,
                         "side": "J" if at % 2 else "N", "ran": place != field or at % 5 > 0, "finish": float(place), "time_diff": float(gap), "win_odds": float(price)})
    table = pd.DataFrame(rows)
    table.loc[~table["ran"], ["finish", "time_diff"]] = np.nan
    return table


def test_能力の数字は_全部をたどり直したときと同じ値になる():
    table = runs()
    last = table["race_id"].max()
    entry = table[table["race_id"] == last].assign(surface="ダート", finish=np.nan, time_diff=np.nan, win_odds=np.nan)
    whole = c02_ratings.rate(pd.concat([table[table["race_id"] != last], entry], ignore_index=True))
    history = c02_ratings.rate(table[table["race_id"] != last])
    made = graded_ratings.attach(history, entry.reset_index(drop=True))
    wanted = whole[whole["race_id"] == last].reset_index(drop=True)
    assert wanted["pre_time"].notna().any()
    for name in ("pre_time", "runs_time", "pre_mkt", "runs_mkt"):
        assert np.array_equal(made[name].to_numpy(float), wanted[name].to_numpy(float), equal_nan=True), name


def test_ダートを走ったことの無い馬は_能力が空で走数が0():
    history = c02_ratings.rate(runs())
    entry = pd.DataFrame({"race_id": ["NEW"], "horse_no": [1], "horse_id": ["初出走"]})
    made = graded_ratings.attach(history, entry)
    assert np.isnan(made.loc[0, "pre_time"]) and made.loc[0, "runs_time"] == 0.0 and made.loc[0, "runs_mkt"] == 0.0


def test_その日の走りの無い走は_数えない():
    rating, count = graded_ratings.after(np.array([-1.0, np.nan, -1.0]), np.array([3.0, 0.0, 3.0]), np.array([np.nan, -2.0, 5.0]))
    assert rating[0] == -1.0 and count[0] == 3.0          # 走りが無い: そのまま
    assert rating[1] == -2.0 and count[1] == 1.0          # 初めての走: その日の走りが、そのまま能力になる
    assert rating[2] == -1.0 + max(c02_ratings.FLOOR_K, 1 / 4.3) * c02_ratings.CAP_STEP and count[2] == 4.0          # 大きく動いた走は、上限まで


def card() -> pd.DataFrame:
    return pd.DataFrame({"horse_no": [1, 2, 3], "jockey_code": ["00001", "00002", "00003"], "carried": [57.0, 55.0, 56.0], "condition_code": "0"})


def test_速報を重ねる_取消を除き_馬体重と騎手変更と馬場を入れる():
    news = News(scratched=(2,), weights=pd.DataFrame({"horse_no": [1, 3], "body_weight": [480, 512], "weight_change": [-4, None]}),
                jockeys=pd.DataFrame({"horse_no": [3, 3], "jockey_code": ["00008", "00009"], "carried": [54.0, 0.0]}))
    made = graded_entry.with_news(card(), news, "3")
    assert list(made["horse_no"]) == [1, 3]
    assert list(made["body_weight"]) == [480.0, 512.0] and made["weight_change"].iloc[0] == -4.0 and np.isnan(made["weight_change"].iloc[1])
    assert list(made["jockey_code"]) == ["00001", "00009"]          # 同じ馬の変更が2回あれば、あとの発表
    assert list(made["carried"]) == [57.0, 54.0]                    # 負担重量の無い発表（0）では、変えない
    assert set(made["condition_code"]) == {"3"}


def test_速報が無ければ_馬体重は空のまま():
    made = graded_entry.with_news(card(), News(), "0")
    assert len(made) == 3 and made["body_weight"].isna().all() and set(made["condition_code"]) == {"0"}


def features(races: int = 90, field: int = 8, seed: int = 3) -> pd.DataFrame:
    """作り物の材料の表（2025 年が学ぶ行・2026 年が当てる行）。"""
    import g_models as m

    rng = np.random.default_rng(seed)
    names = sorted({*[name for name in m.LOGIT if name not in ("f_interval_long", "f_age_old")], "f_interval", "f_age"})
    rows = []
    for at in range(races):
        strength = rng.normal(0, 1, field)
        winner = int(np.argmax(strength + rng.gumbel(0, 1, field)))
        for horse in range(field):
            row = {"race_id": f"R{at:03d}", "race_date": f"{2025 if at < races - 2 else 2026}-03-{1 + at % 28:02d}", "horse_no": horse + 1, "kind": "交流重賞", "ran": True, "won": float(horse == winner)}
            rows.append(row | {name: float(strength[horse] + rng.normal(0, 1)) for name in names})
    return pd.DataFrame(rows)


def test_置いたモデルは_学んだときと同じ予想を返し_次は学び直さない(tmp_path):
    table = features()
    first = YearModel.ready(table, 2026, tmp_path)
    again = YearModel.ready(table, 2026, tmp_path)
    assert first.fitted and not again.fitted and first.folder == again.folder
    part = table[table["race_date"] >= "2026"]
    one, two = first.predict(part), again.predict(part)
    assert np.allclose(one["p_own"], two["p_own"], rtol=0, atol=1e-12)
    assert np.allclose(one.groupby("race_id")["p_own"].sum(), 1.0)


def test_モデルの予想は_研究の学び方と同じ(tmp_path):
    import c04_ability

    table = features()
    wanted = c04_ability.predict_year(table, "2026-01-01", "2027-01-01")
    made = YearModel.ready(table, 2026, tmp_path).predict(table[table["race_date"] >= "2026"])
    assert np.allclose(made["p_own"].to_numpy(), wanted["p_own"].to_numpy(), rtol=0, atol=1e-12)


def priced_features() -> pd.DataFrame:
    """作り物の材料の表に、確定の単勝（強い馬ほど低いオッズ）を足したもの。"""
    table = features()
    return table.assign(final_win=np.exp(1.5 - table["f_jra"].rank(pct=True) + table.groupby("race_id").cumcount() * 0.2).round(1))


def test_見立てのモデルは_置いたものを次から読み_研究の学び方と同じ確率を返す(tmp_path):
    import g_shift
    import graded_outlook

    table = priced_features()
    first, fitted = graded_outlook.ready(table, 2026, tmp_path)
    again, fitted_again = graded_outlook.ready(table, 2026, tmp_path)
    assert fitted and not fitted_again and len(list(tmp_path.iterdir())) == 1
    race = table[table["race_id"] == table.loc[table["race_date"] >= "2026", "race_id"].iloc[0]]
    win = dict(zip(race["horse_no"], race["final_win"]))
    one, two = graded_outlook.chances(first, race, win), graded_outlook.chances(again, race, win)
    wanted = g_shift.apply(g_shift.fit(table, "2026-01-01"), race.assign(win=race["final_win"]), "win")
    assert set(one) == set(race["horse_no"]) and sum(one.values()) == pytest.approx(1.0)
    assert [one[number] for number in wanted["horse_no"]] == pytest.approx(wanted["p"].tolist(), abs=1e-12) and one == pytest.approx(two, abs=1e-12)


def test_見立ての確率は_オッズの無い馬には付けない(tmp_path):
    import graded_outlook

    table = priced_features()
    model, _ = graded_outlook.ready(table, 2026, tmp_path)
    race = table[table["race_id"] == table.loc[table["race_date"] >= "2026", "race_id"].iloc[0]]
    win = {number: odds for number, odds in zip(race["horse_no"], race["final_win"]) if number != 3}
    found = graded_outlook.chances(model, race, win)
    assert 3 not in found and sum(found.values()) == pytest.approx(1.0)


class FakeProcess:
    """別のプロセスの代わり（すぐ終わる）。"""

    def wait(self, timeout: float | None = None) -> int:
        return 0

    def poll(self) -> int | None:
        return 0


def test_判断は_買う時刻のオッズが使えないときと_発表の無いときは_狙い馬の値を使わない(monkeypatch, tmp_path):
    import aimed_run
    import close_value
    import decision
    import live_graded
    from live_race import LiveRace
    from material import Material

    def material() -> Material:
        horses = pd.DataFrame({"horse_no": [1, 2, 3], "rank": [1.0, 2.0, 3.0], "odds": [2.0, 4.0, 9.0], "p_win": [0.5, 0.3, 0.2], "p_top2": [0.7, 0.6, 0.4], "p_top3": [0.9, 0.8, 0.7]})
        return Material(decision.Decision("2026122944140411", "交流重賞", {1: "◎"}, [("複勝", 1, 0, 0, 100)], decision.NORMAL, "B", ["根拠"]), horses, frozenset({"単勝", "複勝"}))

    out, race = tmp_path / "aimed.json", LiveRace("2026122944140411", "2026-12-29", "交流重賞", 940, None)
    body = '{"馬": [{"horse_no": 2, "ev_close": 1.1}, {"horse_no": 3, "ev_close": null}], "記録": {"先生の形": "both"}}'
    out.write_text(body, encoding="utf-8")
    asked = []
    monkeypatch.setattr(aimed_run, "start", lambda race, folder: asked.append(folder) or (FakeProcess(), out))
    monkeypatch.setattr(live_graded, "decided", lambda race: (material(), True))
    found = live_graded.decide(race)
    assert found.horses[close_value.COLUMN].iloc[1] == 1.1 and found.horses[close_value.COLUMN].iloc[[0, 2]].isna().all() and not out.exists()          # 読んだら消す
    assert found.decision.bets == material().decision.bets and live_graded.NOTES[aimed_run.NOTE] == {"先生の形": "both"}          # 買い目は変えない
    assert asked == [live_graded.AIMED_FOLDER] and live_graded.AIMED_FOLDER.name == "交流重賞"
    out.write_text(body, encoding="utf-8")
    monkeypatch.setattr(live_graded, "decided", lambda race: (material(), False))
    assert close_value.COLUMN not in live_graded.decide(race).horses and "使わない" in live_graded.NOTES[aimed_run.NOTE] and not out.exists()
    monkeypatch.setattr(aimed_run, "start", lambda race, folder: None)
    monkeypatch.setattr(live_graded, "decided", lambda race: (material(), True))
    assert close_value.COLUMN not in live_graded.decide(race).horses and "作らなかった" in live_graded.NOTES[aimed_run.NOTE]
