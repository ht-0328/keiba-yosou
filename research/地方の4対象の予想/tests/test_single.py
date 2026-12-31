"""研究「単勝の狙い馬」（analysis/single/）の、数える部品のテスト。馬と数字は架空。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
for folder in (ANALYSIS, ANALYSIS / "notice", ANALYSIS / "summary", ANALYSIS / "single"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import aimed_record  # noqa: E402
import base  # noqa: E402
import close_value  # noqa: E402
import drift_features  # noqa: E402
import drift_model  # noqa: E402
import market_rows  # noqa: E402
import places  # noqa: E402
import s02_table  # noqa: E402
import s03_teacher  # noqa: E402
import s04_race_kind  # noqa: E402
import s05_report  # noqa: E402
import s06_aimed_bets  # noqa: E402
import s07_oi  # noqa: E402
import south_seen  # noqa: E402
import tally  # noqa: E402


def horses() -> pd.DataFrame:
    """3レース。a は 2番が狙い馬で勝つ。b は 1番が狙い馬で負ける。c は線に届く馬がいない。"""
    rows = [("a", 1, "2026-01-01", 0.50, 2.0, 0.0, 0.0), ("a", 2, "2026-01-01", 0.10, 20.0, -0.1, 18.0), ("a", 3, "2026-01-01", 0.40, 3.0, 0.0, 0.0),
            ("b", 1, "2026-01-01", 0.20, 8.0, 0.0, 0.0), ("b", 2, "2026-01-01", 0.80, 1.3, 0.0, 1.3),
            ("c", 1, "2026-01-02", 0.60, 1.5, 0.0, 1.5), ("c", 2, "2026-01-02", 0.40, 2.5, 0.0, 0.0)]
    table = pd.DataFrame(rows, columns=["race_id", "horse_no", "date", "p", "win", "drift", "back"])
    table[close_value.COLUMN] = close_value.values(table["p"], table["win"], table["drift"], close_value.ANY)
    return table.assign(rank=table.groupby("race_id")["win"].rank(method="first"), refund=False, period="最後")


def test_期間の名前は_対象ごとの区切りで決まる() -> None:
    assert places.period_of(base.SOUTH, "2022-06-30") == "2022" and places.period_of(base.SOUTH, "2024-07-01") == "作る"
    assert places.period_of(base.SOUTH, "2021-12-31") == "" and places.period_of(base.OTHER, "2025-03-01") == "2025"
    assert places.folder(base.SOUTH) == places.FOLDER / base.SOUTH


def test_狙い馬を選ぶ_確率の下限と_オッズが下がらない見込みで絞れる() -> None:
    table = horses()
    assert tally.picked(table)[["race_id", "horse_no"]].values.tolist() == [["a", 2], ["b", 1]]          # 期待値 1.81 と 1.6
    assert tally.picked(table, chance=0.15)["race_id"].tolist() == ["b"]                              # a の 2番（10%）は下限に届かない
    assert tally.picked(table, stay=0.0)["race_id"].tolist() == ["b"]                                 # a の 2番は下がる見込み
    assert tally.picked(table, line=1.0, stay=0.0)[["race_id", "horse_no"]].values.tolist() == [["a", 3], ["b", 1], ["c", 2]]


def test_今のオッズの期待値で選ぶ形は_動きの予想を掛けない値で比べる() -> None:
    table = horses()          # a の 2番は、今のオッズの期待値 2.0・締め切りの見立ての期待値 1.81
    assert tally.picked(table, line=1.9).empty and tally.picked(table, line=1.9, now=True)[["race_id", "horse_no"]].values.tolist() == [["a", 2]]
    assert tally.picked(table, line=1.2, chance=0.01, stay=-0.05, now=True)[["race_id", "horse_no"]].values.tolist() == [["a", 3], ["b", 1]]          # 動きの下限は、今のオッズの形でも見る
    rule = close_value.AimRule(1.2, 0.01, "", stay=-0.1, now=True)
    assert tally.by_rule(table, rule)[["race_id", "horse_no"]].values.tolist() == [["a", 2], ["b", 1]]          # 固い型のレースでも選ぶ


def test_競馬場だけの決まりのある競馬場は_その決まりで選んで合わせる() -> None:
    names = {"a": "2026010145010101", "b": "2026010144010101", "c": "2026010142010101"}          # a は川崎、b は大井、c は浦和
    table = horses().assign(race_id=lambda found: found["race_id"].map(names))
    assert tally.of_venue(table, "44", base.SOUTH)["race_id"].unique().tolist() == [names["b"]]
    assert tally.of_venue(table, "", base.SOUTH)["race_id"].unique().tolist() == [names["a"], names["c"]]          # 空の番号は、競馬場だけの決まりの無い競馬場
    assert len(tally.of_venue(table, "", base.KOCHI_FINAL)) == len(table)          # 競馬場だけの決まりの無い対象は、全部
    assert tally.by_rules(table, base.SOUTH)[["race_id", "horse_no"]].values.tolist() == [[names["b"], 1]]          # 川崎と浦和は固い型なので選ばない。大井は固い型でも選ぶ
    assert tally.by_rule(table, close_value.RULES[base.SOUTH]).empty


def test_大井の報告の_形の名前と_表の書き方() -> None:
    assert s07_oi.shape_name(s07_oi.RULE) == "今のオッズの期待値 1.2 以上・確率 1% 以上・オッズの動きの予想 -0.1 以上"
    assert s07_oi.shape_name(s07_oi.SOUTH_RULE) == "締め切りの見立ての期待値 1.3 以上・確率 3% 以上・オッズの動きの予想 0 以上・固い型を除く"
    assert s07_oi.shape_name(close_value.AimRule(1.1, 0.05, "")) == "締め切りの見立ての期待値 1.1 以上・確率 5% 以上"
    head = ["形", "前 頭", "前 単勝", "後 頭", "後 単勝"]
    assert s07_oi.lines_table([{"形": "ある形", "前 頭": 120.0, "前 単勝": 1.234, "後 頭": 1234, "後 単勝": None}], head)[2:] == ["| ある形 | 120 | 123.4% | 1,234 | － |", ""]
    picks = tally.picked(horses()).assign(place_back=[2.5, 0.0])
    rows = s07_oi.halves(picks, pd.Series({"最後": 3}))          # 前の半分の期間の無い表（盤）では、その行を出さない
    assert [row["期間"] for row in rows] == [s07_oi.HALVES[1][0], s06_aimed_bets.ALL] and rows[0]["頭"] == rows[1]["頭"] == 2


def test_固い型のレースを除いて_決まりのとおりに選ぶ() -> None:
    table = horses()          # 勝つ確率1位は a 50%・b 80%・c 60%（どれも固い型）
    rule = close_value.AimRule(1.3, 0.03, "", open_only=True)
    assert tally.open_races(table).empty and tally.by_rule(table, rule).empty
    assert tally.by_rule(table, close_value.AimRule(1.3, 0.03, ""))["race_id"].tolist() == ["a", "b"]          # 型の条件が無い決まりは、固い型のレースでも選ぶ
    even = table.assign(p=[0.35, 0.30, 0.35, 0.20, 0.80, 0.60, 0.40])          # a だけ固い型でない（1位 35%）
    assert tally.open_races(even)["race_id"].unique().tolist() == ["a"] and tally.by_rule(even, rule)[["race_id", "horse_no"]].values.tolist() == [["a", 2]]
    kind = even.assign(p_kind=[0.50, 0.20, 0.30, 0.30, np.nan, 0.60, 0.40])          # 通知が型を決める確率があれば、その列で決める。値の無い馬（走らなかった馬）は除く
    assert tally.top_chances(kind).to_dict() == {"a": 0.5, "b": 1.0, "c": 0.6} and tally.open_races(kind).empty


def test_成績は_返還の馬を数えない() -> None:
    picks = tally.picked(horses())
    found = tally.stats(picks, 3)
    assert found["頭"] == 2 and found["購入率"] == pytest.approx(2 / 3) and found["当たり"] == 1 and found["回収率"] == pytest.approx(9.0)
    assert found["見込みの当たり"] == pytest.approx(0.30) and found["除5"] == 0.0 and found["最大連敗"] == 1
    assert tally.stats(picks.assign(refund=[True, False]), 3)["回収率"] == 0.0
    assert tally.stats(picks.assign(refund=True), 3) == {"頭": 0}


def test_はずれの続いた数() -> None:
    backs = [0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 2.0, 0.0]
    live = pd.DataFrame({"date": [f"2026-01-{day:02d}" for day in range(1, 9)], "race_id": "r", "back": backs})
    assert tally.losing_streak(live) == 3 and tally.losing_streak(live.head(0)) == 0


def test_幅は_日を入れ替えて数える_全部の日が同じなら幅が無い() -> None:
    same = pd.DataFrame({"date": ["2026-01-01", "2026-01-02", "2026-01-03"], "back": [1.2, 1.2, 1.2], "refund": False})
    assert tally.interval(same, 200) == pytest.approx((1.2, 1.2))
    low, high = tally.interval(same.assign(back=[0.0, 0.0, 6.0]), 500)
    assert low == 0.0 and high > 2.0


def test_レースの型は_通知と同じ線() -> None:
    table = pd.DataFrame({"race_id": ["f"] * 4 + ["e"] * 4 + ["g"] * 6, "rank": [1, 2, 3, 4] * 2 + [1, 2, 3, 4, 5, 6],
                          "p": [0.45, 0.25, 0.20, 0.10, 0.35, 0.30, 0.25, 0.10, 0.20, 0.15, 0.10, 0.20, 0.20, 0.15]})
    assert tally.kinds(table).to_dict() == {"e": "混戦", "f": "固い", "g": "高配当狙い"}


def test_保存した盤を_数える表の列にする_オッズが古いレースは入れない() -> None:
    seen = pd.DataFrame({"race_id": ["a", "a", "b"], "horse_no": [1, 2, 1], "race_date": ["2025-01-01"] * 3, "win": [2.0, 30.0, 5.0], "p_close": [0.6, 0.05, 0.3], "drift_all": [0.0, 0.0, 0.0],
                         "ran": [True, False, True], "finish": [1.0, np.nan, 2.0], "win_payout": [200.0, np.nan, 0.0], "place_payout": [110.0, np.nan, 150.0], "old": [False, False, True]})
    table = south_seen.shaped(seen)
    assert table["race_id"].tolist() == ["a", "a"] and table["period"].tolist() == ["作る", "作る"] and table["rank"].tolist() == [1.0, 2.0]
    assert table["back"].tolist() == [2.0, 0.0] and table["refund"].tolist() == [False, True] and table["place_back"].tolist() == [1.1, 0.0]
    assert table[close_value.COLUMN].tolist() == pytest.approx([1.2, 1.5])


def test_通知に添える値は_期間ごとの頭数と回収率() -> None:
    picks = tally.picked(horses())
    found = aimed_record.span("ある期間", picks)
    assert found == {"name": "ある期間", "count": 2, "rate": 9.0, "hit": 0.5, "without5": 0.0}
    assert aimed_record.span("無い期間", picks.head(0))["count"] == 0
    place = aimed_record.span("ある期間", picks.assign(place_back=[2.5, 0.0]), "place_back")          # 複勝の成績は、複勝の戻りの列で数える
    assert (place["rate"], place["hit"]) == (1.25, 0.5)
    assert aimed_record.place_spans(base.KOCHI_FINAL) is None and aimed_record.place_spans(base.GRADED) is None          # 複勝を買わない対象には無い


def test_動きの予想の材料() -> None:
    assert drift_features.ratio(pd.Series([0.2, np.nan]), pd.Series([0.1, 0.1])).tolist()[0] == pytest.approx(np.log(2.0))
    assert np.isnan(drift_features.ratio(pd.Series([0.2, np.nan]), pd.Series([0.1, 0.1])).iloc[1])
    table = pd.DataFrame({"race_id": ["a", "a"], "horse_no": [1, 2], "m": [0.75, 0.25], "win": [1.2, 3.6], "place_low": [1.0, 1.5], "place_high": [1.1, 2.0], "date": "2026-03-05",
                          "venue": "44", "track": "1", "going_dirt": "2", "age_code": "13", "sex": "1", "pair_top2": [1.5, 0.5], **{name: np.nan for name in drift_features.STRENGTHS},
                          "m_3": [0.70, 0.30], **{name: np.nan for name in drift_features.EARLIER[1:]}, **{name: [3.0, 1.0] for name in drift_features.ABILITIES}})
    out = drift_features.prepared(table)
    assert out["rank"].tolist() == [1.0, 2.0] and out["runners"].tolist() == [2, 2] and out["month"].tolist() == [3, 3] and out["venue"].tolist() == [44, 44]
    assert out["mv_m_3"].iloc[0] == pytest.approx(np.log(0.75 / 0.70)) and out["s_a_lgb_win"].tolist() == [0.75, 0.25] and out["d_a_lgb_win"].tolist() == pytest.approx([0.0, 0.0])
    assert set(drift_features.FEATURES) - set(out.columns) == {"distance", "race_no", "age", "frame", "snap_age"}          # 残りは、馬の表がそのまま持つ列


def test_確率は_レースの中で足して1() -> None:
    found = s03_teacher.chances(pd.Series([0.0, np.log(3.0), 5.0]), pd.Series(["a", "a", "b"]))
    assert found.tolist() == pytest.approx([0.25, 0.75, 1.0])
    assert s03_teacher.year_later("2022-07-01") == "2023-07-01" and len(s03_teacher.HALVES) == 14 and s03_teacher.HALVES[1] == ("2020-07-01", "2021-01-01")


def test_レースごとの表を_馬ごとの行にする() -> None:
    grid = np.arange(2 * market_rows.HORSES, dtype=float).reshape(2, -1)
    found = market_rows.long(pd.Series(["a", "b"]), win=grid)
    assert len(found) == 2 * market_rows.HORSES and found.iloc[market_rows.HORSES][["race_id", "horse_no", "win"]].tolist() == ["b", 1, float(market_rows.HORSES)]
    entries = pd.DataFrame({"race_id": ["a", "a", "z"], "horse_no": [1, 3, 1], "frame": [1, 2, 8]})
    frames = market_rows.frames_of(entries, pd.Series(["a", "b"]))
    assert frames[0, :3].tolist() == [1, 0, 2] and frames[1].sum() == 0


def test_断面の無い時刻と馬連は_列だけの空の表になる() -> None:
    empty = pd.DataFrame({"race_id": [], "raw": []})
    assert list(market_rows.shares_at(empty, "m_30").columns) == ["race_id", "horse_no", "m_30"] and market_rows.shares_at(empty, "m_30").empty
    pairs = market_rows.pair_rows(pd.DataFrame({"race_id": [], "minutes_before": [], "raw": []}), pd.Series(["a"]), np.zeros((1, market_rows.HORSES)))
    assert list(pairs.columns) == ["race_id", "horse_no", "q_quinella", "pair_top2"] and pairs.empty          # 発走前は、馬連の時系列を取っていない


def test_オッズの動きの答えは_確定オッズの無い馬と返還の馬には無い() -> None:
    table = pd.DataFrame({"win": [4.0, 4.0, 4.0], "final_win": [2.0, 0.0, 8.0], "refund": [False, False, True]})
    found = drift_model.label(table)
    assert found.iloc[0] == pytest.approx(np.log(0.5)) and found.iloc[1:].isna().all()


def test_通知の形の先生の表は_名前が別で_発走前に作れない列を空にして作る() -> None:
    assert s03_teacher.NOTICE != s03_teacher.PLAIN and set(drift_features.NOT_LIVE) == {"q_quinella", "pair_top2", "a_lgb_rank"}
    assert set(drift_features.NOT_LIVE) <= {*drift_features.STRENGTHS, "pair_top2", *drift_features.ABILITIES}


def test_高知ファイナルの成績は_通知の形の表から_通知と同じ決まりで選んで数える(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [("a", 1, 0.20, 6.0, 0.0, "2020〜21", 6.0), ("a", 2, 0.30, 5.0, -0.2, "2020〜21", 0.0),          # a: 2番は期待値が高いが、オッズが下がる見込み
            ("b", 1, 0.02, 90.0, 0.1, "2022〜23", 90.0), ("b", 2, 0.10, 9.0, 0.0, "2022〜23", 0.0),         # b: 1番は確率が低い。2番は線に届かない
            ("c", 1, 0.25, 4.4, 0.0, "選ぶ", 0.0), ("c", 2, 0.10, 12.0, 0.0, "最後", 0.0)]
    table = pd.DataFrame(rows, columns=["race_id", "horse_no", "p", "win", "drift", "period", "back"]).assign(refund=False, date="2021-01-01")
    table[close_value.COLUMN] = close_value.values(table["p"], table["win"], table["drift"], close_value.ANY)
    asked = {}
    monkeypatch.setattr(tally, "load", lambda target, form, teacher: asked.update(target=target, form=form, teacher=teacher) or table)
    found = aimed_record.picks_of(base.KOCHI_FINAL)
    assert asked == {"target": base.KOCHI_FINAL, "form": "all", "teacher": s03_teacher.NOTICE}
    assert found[["race_id", "horse_no"]].values.tolist() == [["a", 1], ["c", 2]]
    spans = aimed_record.spans(base.KOCHI_FINAL)
    assert [span["name"] for span in spans] == ["2020年〜2021年", "2022年〜2023年", "2024年〜2026年"] and [span["count"] for span in spans] == [1, 0, 1]
    assert spans[0]["rate"] == pytest.approx(6.0) and s04_race_kind.aimed_picks(base.KOCHI_FINAL) == {"a": 1, "c": 2}


def test_交流重賞の成績は_全場と南関東の先生の平均の表から_交流重賞の決まりで選んで数える(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [("a", 1, 0.20, 6.0, -0.1, "2020〜21", 6.0), ("a", 2, 0.09, 30.0, 0.0, "2020〜21", 0.0),         # a: 2番は確率が低い。1番は、オッズが下がる見込みでも選ぶ
            ("b", 1, 0.50, 1.8, 0.0, "2022〜23", 1.8), ("c", 1, 0.25, 4.4, 0.0, "最後", 0.0)]              # b: 線に届かない
    table = pd.DataFrame(rows, columns=["race_id", "horse_no", "p", "win", "drift", "period", "back"]).assign(refund=False, date="2021-01-01")
    table[close_value.COLUMN] = close_value.values(table["p"], table["win"], table["drift"], close_value.ANY)
    asked = {}
    monkeypatch.setattr(tally, "load", lambda target, form, teacher: asked.update(target=target, form=form, teacher=teacher) or table)
    found = aimed_record.picks_of(base.GRADED)
    assert asked == {"target": base.GRADED, "form": "both", "teacher": s03_teacher.NOTICE}
    assert found[["race_id", "horse_no"]].values.tolist() == [["a", 1], ["c", 1]]
    spans = aimed_record.spans(base.GRADED)
    assert [span["name"] for span in spans] == ["2020年〜2023年", "2024年〜2026年"] and [span["count"] for span in spans] == [1, 1]
    assert s04_race_kind.aimed_picks(base.GRADED) == {"a": 1, "c": 1} and base.GRADED in s04_race_kind.AIMED_TARGETS


def test_型の数え直しは_狙い馬のいるレースで_その馬を期待値で選んだ馬にする() -> None:
    rows = [("a", 1, 2.0, 0.45, 1.0, "○"), ("a", 2, 4.0, 0.30, 2.0, "◎"), ("a", 3, 9.0, 0.25, 3.0, None),
            ("b", 1, 2.0, 0.45, 2.0, "◎"), ("b", 2, 4.0, 0.55, 1.0, None)]
    table = pd.DataFrame(rows, columns=["race_id", "horse_no", "odds", "p_mix", "finish", "live_mark"]).assign(race_date="2026-05-01", period="最後", p_market=0.3, p_own=0.3, win_pay=0.0, place_pay=0.0)
    found = s04_race_kind.prepared(table, {"a", "b"}, True, aimed={"a": 3, "b": 9})          # b の狙い馬（9番）は走らなかった
    assert found.loc[found["own"], ["race_id", "horse_no"]].values.tolist() == [["a", 3], ["b", 1]] and found["aimed"].tolist() == [False, False, True, False, False]
    assert s04_race_kind.aimed_picks(base.BANEI) == {}


def test_報告の表の書き方() -> None:
    assert s05_report.cell("回収率", 1.3) == "130.0%" and s05_report.cell("頭", 1234) == "1,234" and s05_report.cell("平均人気", 7.25) == "7.2" and s05_report.cell("回収率", None) == "－"
    assert s05_report.lines_of([{"期間": "最後", "頭": 2}], ["期間", "頭"]) == ["| 期間 | 頭 |", "|---|---|", "| 最後 | 2 |", ""]
    table = horses().assign(period=["選ぶ"] * 5 + ["最後"] * 2, date=["2025-08-01"] * 5 + ["2026-05-01"] * 2)
    assert s05_report.race_counts(table).to_dict() == {"選ぶ": 2, "最後": 1} and list(s05_report.race_counts(table).index) == ["選ぶ", "最後"]


def test_狙い馬の買い目の報告_形の名前と_単勝と複勝の成績の行() -> None:
    names = [name for name, _ in s06_aimed_bets.near_shapes()]
    assert names[0] == "期待値の線だけ（期待値 1.3 以上・確率 1% 以上）" and names[3] == "決まり（全部の条件）（期待値 1.3 以上・確率 3% 以上・オッズが下がらない見込み・固い型を除く）"
    assert [rule for _, rule in s06_aimed_bets.near_shapes()][3] == close_value.RULES[base.SOUTH] and len(names) == 7
    picks = tally.picked(horses()).assign(place_back=[2.5, 0.0])
    row = s06_aimed_bets.row_of("ある期間", picks, 3)
    assert (row["頭"], row["単勝"], row["複勝"], row["複勝の的中"], row["単勝＋複勝"]) == (2, 9.0, 1.25, 0.5, 5.125) and row["単勝の幅の下"] is None          # 頭数が少なければ、幅は出さない
    assert s06_aimed_bets.row_of("無い期間", picks.head(0), 3) == {"期間": "無い期間", "頭": 0}
    cash = s06_aimed_bets.money("架空", picks)
    assert (cash["買った額"], cash["利益"], cash["月の数"], cash["黒字の月"], cash["買う馬のいる日"], cash["黒字の日の割合"]) == (400, 1650, 1, 1, 1, "100%")
