"""本番の南関東の部品（analysis/live/south_*.py）。作り物のデータだけで確かめる。"""

from __future__ import annotations

import sys
from pathlib import Path

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
for folder in (ANALYSIS, ANALYSIS / "parallel", ANALYSIS / "live"):
    sys.path.insert(0, str(folder))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

import base  # noqa: E402, F401  前の研究の部品（a01_features）の置き場を、検索の順番に足す
import a01_features  # noqa: E402
import south_day_bias  # noqa: E402
import south_marks  # noqa: E402
import south_materials  # noqa: E402


def day_rows() -> pd.DataFrame:
    """同じ日・同じ競馬場の3レース（4頭ずつ。2R の3番は出走取消）と、別の競馬場の1レース。"""
    rows = []
    for venue, race_no, winner, corner in (("44", 1, 2, 1), ("44", 2, 4, 3), ("44", 3, 1, 2), ("45", 1, 3, 4)):
        for horse_no in range(1, 5):
            gone = venue == "44" and race_no == 2 and horse_no == 3
            rows.append({"race_id": f"r{venue}{race_no}", "race_date": "2026-12-29", "venue_code": venue, "race_no": race_no, "horse_no": horse_no, "abnormal": "1" if gone else "0",
                         "ran": not gone, "finish": np.nan if gone else 1.0 if horse_no == winner else 2.0, "corner4": np.nan if gone else float(corner) if horse_no == winner else 4.0})
    return pd.DataFrame(rows)


def research_values(rows: pd.DataFrame, early: float, post_share: np.ndarray) -> dict[str, np.ndarray]:
    """前の研究の a01_features.day_bias が、全部のレースが終わったあとの表に付ける値。"""
    frame = rows[rows["abnormal"] != "1"].reset_index(drop=True)
    frame["field"] = frame.groupby("race_id")["horse_no"].transform("size")
    out = {"early_share_mean3": np.full(len(frame), early), "post_share": post_share}
    a01_features.day_bias(frame, out)
    return {name: values[(frame["race_id"] == "r443").to_numpy()] for name, values in out.items()}


def test_これから走るレースの当日の傾向は_走ったあとの表と同じ値になる():
    rows = day_rows()
    kept = rows[rows["abnormal"] != "1"]
    post_share = np.linspace(0.1, 0.9, len(kept))
    wanted = research_values(rows, 0.3, post_share)
    before_race = rows.copy()
    before_race.loc[before_race["race_id"] == "r443", ["finish", "corner4"]] = np.nan          # 3R は、まだ走っていない
    mine = (kept["race_id"] == "r443").to_numpy()
    target = pd.DataFrame({"venue_code": "44", "f_early_share_mean3": np.float32(0.3), "f_post_share": post_share[mine].astype("float32")})
    found = south_day_bias.filled(target, before_race, 3)
    for name in ("winner_corner4", "winner_post", "races_before", "front_fit", "post_fit"):
        assert np.allclose(found[f"f_today_{name}"].to_numpy(float), wanted[f"today_{name}"], atol=1e-6), name
    assert found["f_today_races_before"].tolist() == [1.0] * 4          # 2つ前（1R）まで。別の競馬場のレース・直前のレース・自分のレースは数えない


def test_直前のレースの結果が_届いていても届いていなくても_当日の傾向は同じ():
    rows = day_rows().astype({"corner4": object})
    target = pd.DataFrame({"venue_code": ["44"], "f_early_share_mean3": [np.float32(0.3)], "f_post_share": [np.float32(0.5)]})
    everything = south_day_bias.filled(target, rows, 3)
    late = south_day_bias.filled(target, rows[rows["race_id"] != "r442"], 3)
    half = south_day_bias.filled(target, rows.assign(corner4=rows["corner4"].where(rows["race_id"] != "r442")), 3)
    assert everything.equals(late) and everything.equals(half)


def test_その日の最初のレースは_前のレースの数が0で_平均は欠損():
    found = south_day_bias.filled(pd.DataFrame({"venue_code": ["44"], "f_early_share_mean3": [np.float32(0.3)], "f_post_share": [np.float32(0.5)]}), day_rows(), 1)
    assert found["f_today_races_before"].tolist() == [0.0]
    assert found[["f_today_winner_corner4", "f_today_winner_post", "f_today_front_fit", "f_today_post_fit"]].isna().all().all()


def test_前のレースの勝ち馬の4コーナーの位置が速報にまだ無くても_止まらずに_あるレースだけで平均する():
    rows = day_rows().astype({"corner4": object})
    rows.loc[rows["race_id"] == "r441", "corner4"] = pd.NA          # 1R は着順だけ届いていて、コーナーの順位がまだ無い
    corner, post, count = south_day_bias.before(rows, "44", 4)
    assert count == 2.0                                              # レースの数は、位置の無いレースも数える（4R が使うのは 1R と 2R）
    assert np.isclose(corner, 3 / 3)                                 # 2R（3頭立て・勝ち馬は3番手）だけの平均
    assert np.isclose(post, (2 / 4 + 4 / 3) / 2)                     # 枠は両方のレースの平均


def test_前のレースの勝ち馬の位置がどのレースにも無ければ_位置取りの平均だけが欠損():
    rows = day_rows().astype({"corner4": object})
    rows["corner4"] = pd.NA
    corner, post, count = south_day_bias.before(rows, "44", 4)
    assert np.isnan(corner) and np.isclose(post, (2 / 4 + 4 / 3) / 2) and count == 2.0


def test_前のレースの結果がどこまで届いていたかを_記録に残せる():
    rows = day_rows().astype({"corner4": object})
    assert south_day_bias.arrived(rows, "44", 3) == {"着順": [1, 2], "4コーナーの位置": [1, 2], "直前のレース": "全部"}
    rows.loc[rows["race_id"] == "r442", "corner4"] = pd.NA          # 2R は着順だけ届いている
    assert south_day_bias.arrived(rows, "44", 3) == {"着順": [1, 2], "4コーナーの位置": [1], "直前のレース": "着順だけ"}
    late = rows[rows["race_id"] != "r442"]                          # 2R の結果が、まだ届いていない
    assert south_day_bias.arrived(late, "44", 3) == {"着順": [1], "4コーナーの位置": [1], "直前のレース": "届いていない"}
    assert south_day_bias.arrived(rows, "44", 1) == {"着順": [], "4コーナーの位置": [], "直前のレース": "無い（最初のレース）"}


def test_単勝1点だけのレースの印は_空いている印を_勝つ確率の高い順に埋める():
    horses = pd.DataFrame({"horse_no": [1, 2, 3, 4, 5, 6, 7], "p": [0.05, 0.20, 0.30, 0.10, 0.25, 0.07, 0.03]})
    found = south_marks.filled({7: "◎", 2: "消"}, horses)
    assert found == {7: "◎", 2: "消", 3: "○", 5: "▲", 4: "△", 6: "△"}          # 消 の馬には付けない。◎ と 消 はそのまま


def test_通知に渡す馬の表に_盤から締め切りの見立ての期待値を足す_盤に無い馬は空():
    import close_value
    import live_south

    horses = pd.DataFrame({"horse_no": [1, 2, 3], "p": [0.5, 0.3, 0.2], "odds": [2.0, 5.0, 8.0]})
    now = pd.DataFrame({"horse_no": [2, 1], "p_close": [0.25, 0.55], "win": [5.0, 2.0], "drift_all": [0.0, np.log(0.9)]})
    found = live_south.with_close_value(horses, now)
    assert np.isnan(found[close_value.COLUMN].iloc[0]) and found[close_value.COLUMN].iloc[1] == 1.25 and np.isnan(found[close_value.COLUMN].iloc[2])          # 1番はオッズが下がる見込みなので、選ばない（空）
    loose = live_south.with_close_value(horses, now.assign(drift_all=[0.0, 0.1]))
    assert np.allclose(loose[close_value.COLUMN].to_numpy()[:2], [0.55 * 2.0 * np.exp(0.1), 1.25])
    assert found.drop(columns=close_value.COLUMN).equals(horses)
    assert live_south.with_close_value(horses, now.head(0))[close_value.COLUMN].isna().all()          # オッズが古いレース（盤が空）
    oi = live_south.with_close_value(horses, now.assign(drift_all=[0.2, -0.1]), "2026010144120611")          # 大井のレースは、今のオッズの期待値（動きの予想を掛けない）
    assert np.allclose(oi[close_value.COLUMN].to_numpy()[:2], [0.55 * 2.0, 1.25]) and np.isnan(oi[close_value.COLUMN].iloc[2])
    low = live_south.with_close_value(horses, now.assign(drift_all=[0.0, -0.2], p_close=[0.005, 0.55]), "2026010144120611")
    assert low[close_value.COLUMN].isna().all()          # オッズが大きく下がる見込みの馬（1番）と、確率が下限より低い馬（2番）は選ばない
    kawasaki = live_south.with_close_value(horses, now, "2026010145120611")
    assert kawasaki.equals(found)          # ほかの競馬場は、南関東の決まりの値


def test_表に出す単勝の期待値は_値付けの単勝の行から():
    import live_south

    options = pd.DataFrame({"ticket": ["単勝", "単勝", "単勝", "枠連"], "a": [5, 9, 1, 3], "b": [0, 0, 0, 4], "p": [0.017, 0.4, 0.003, 0.1], "ev": [1.14, 0.82, np.nan, 1.3]})
    assert live_south.single_values(options) == {5: 1.14, 9: 0.82}          # 値の無い馬と、枠連の行は入れない
    assert live_south.single_values(options.head(0)) == {}


def test_表に出す複勝の期待値は_通知の3着以内率と_券種の部品の払戻の見込みから(monkeypatch):
    import decision
    import live_south
    import table_values
    from material import Material

    race = "2026123144140611"
    seen = pd.DataFrame({"race_id": [race, race, "ほか"], "horse_no": [1, 2, 1], "win": [2.0, 5.0, 9.0], "place_low": 1.1, "place_high": 1.5})
    pairs = pd.DataFrame({"race_id": [race], "a": [1], "b": [2], "odds": [5.0]})
    asked = {}

    def fake(live_horses, live_frames, frames, target, minutes, date, sold):
        asked.update(horses=live_horses["horse_no"].tolist(), pairs=len(live_frames), frames=frames, target=target, minutes=minutes, date=date, sold=sold)
        return pd.DataFrame({"ticket": "複勝", "a": [1, 2], "b": 0, "c": 0, "odds_hat": [9.9, 9.9], "payout_hat": [1.2, 3.0]})

    monkeypatch.setattr(live_south.odds, "live", lambda target, period, minutes: (seen, pairs, None))
    monkeypatch.setattr(table_values.pool_payout, "expected_payout", fake)
    monkeypatch.setattr(table_values, "field_size", lambda race_id, running: 12)
    horses = pd.DataFrame({"horse_no": [1, 2], "rank": [1.0, 2.0], "odds": [2.0, 5.0], "p_win": [0.6, 0.4], "p_top2": [0.8, 0.7], "p_top3": [0.9, 0.8]})
    made = Material(decision.Decision(race, base.SOUTH, {}, [], decision.SKIP, "－", ["架空"]), horses, {"単勝", "複勝"})
    now = pd.DataFrame({"horse_no": [1, 2], "frame_no": [1.0, 2.0], "race_date": "2026-12-31"})
    found = live_south.place_values(type("Race", (), {"race_id": race})(), made, now)
    assert np.allclose([found[1], found[2]], [0.9 * 1.2, 0.8 * 3.0])
    assert asked == {"horses": [1, 2], "pairs": 1, "frames": {1: 1, 2: 2}, "target": base.SOUTH, "minutes": live_south.MINUTES, "date": "2026-12-31", "sold": ("複勝",)}


def test_買う組の馬に付いた印はそのままで_使っていない印だけを埋める():
    horses = pd.DataFrame({"horse_no": [1, 2, 3, 4, 5, 6], "p": [0.30, 0.25, 0.20, 0.12, 0.08, 0.05]})
    found = south_marks.filled({4: "◎", 5: "○", 6: "☆"}, horses)
    assert found == {4: "◎", 5: "○", 6: "☆", 1: "▲", 2: "△", 3: "△"}
    full = {1: "◎", 2: "○", 3: "▲", 4: "△", 5: "△"}
    assert south_marks.filled(full, horses) == full                                # 空きが無ければ変えない


def test_確かめのときは_確定した行の結果の列を_発走前の行と同じ値に消す():
    rows = pd.DataFrame({"horse_no": [1, 2], "body_weight": [470, 480], "finish": [1, 2], "finish_time": [72.1, 72.5], "time_diff": [0.0, 0.4], "win_odds": [2.1, 5.0], "popularity": [1, 2],
                         "corner4": [1, 3], "win_payout": [210, 0], "place_payout": [110, 150], "style": ["逃げ", "差し"], "style_order": [0, 2], "last3f_count": [2, 2]})
    found = south_materials.blanked(rows)
    assert found[["finish", "finish_time", "win_odds", "popularity", "corner4"]].isna().all().all()
    assert found["win_payout"].tolist() == [0, 0] and found["place_payout"].tolist() == [0, 0] and found["time_diff"].tolist() == [0.0, 0.0]
    assert found["style"].tolist() == ["不明", "不明"] and found["last3f_count"].tolist() == [0, 0]
    assert found["body_weight"].tolist() == [470, 480]          # 発走前に発表される値は残す
    assert rows["finish"].tolist() == [1, 2]                    # もとの表は変えない


def test_その日の行は_前の日までの事実表と同じ型にして_1つの表として読める(tmp_path):
    schema = pa.schema([("race_id", pa.string()), ("race_date", pa.string()), ("horse_no", pa.int32()), ("finish", pa.int32()), ("win_odds", pa.float64()), ("ran", pa.bool_())])
    past = pa.Table.from_pydict({"race_id": ["a"], "race_date": ["2026-12-28"], "horse_no": [1], "finish": [1], "win_odds": [2.5], "ran": [True]}, schema=schema)
    pq.write_table(past, tmp_path / "0-past.parquet")
    today = pd.DataFrame({"race_id": ["b"], "race_date": [pd.Timestamp("2026-12-29")], "horse_no": [3.0], "finish": [None], "win_odds": [np.nan], "ran": [True], "extra": ["x"]})
    pq.write_table(south_materials.as_schema(today, schema), tmp_path / "1-today.parquet")
    table = pd.read_parquet(tmp_path)
    assert table["race_id"].tolist() == ["a", "b"] and table["race_date"].tolist() == ["2026-12-28", "2026-12-29"]
    assert table["horse_no"].tolist() == [1, 3] and table["finish"].isna().tolist() == [False, True]


def test_前の日までの事実表は_開催日より前の行だけにして_1回だけ作る(tmp_path, monkeypatch):
    monkeypatch.setattr(south_materials, "FOLDER", tmp_path / "live")
    source = tmp_path / "facts.parquet"
    pd.DataFrame({"race_id": ["a", "b", "c"], "race_date": ["2026-12-27", "2026-12-28", "2026-12-29"]}).to_parquet(source, index=False)
    path = south_materials.past_file("2026-12-28", source)
    assert pd.read_parquet(path)["race_id"].tolist() == ["a"]
    assert south_materials.past_file("2026-12-28", source) == path
    assert [one.name for one in path.parent.iterdir()] == [path.name]          # 書きかけのファイルを残さない


def test_レースの中での位置を1レースだけで計算しても_そのレースの値は同じ():
    frame = pd.DataFrame({"race_id": ["a", "b", "a", "b", "a"]})
    values = {"x": np.array([1.0, 3.0, 2.0, 5.0, 4.0])}
    wanted, original = dict(values), a01_features.relative
    a01_features.relative(frame, wanted, ["x"])
    with south_materials.only_this_race("a"):
        found = dict(values)
        a01_features.relative(frame, found, ["x"])
    mine = (frame["race_id"] == "a").to_numpy()
    for name in ("x_z", "x_rank", "x_gap_top"):
        assert np.array_equal(found[name][mine], wanted[name][mine]), name
        assert np.isnan(found[name][~mine]).all()          # ほかのレースの行は使わないので、欠損のまま
    assert a01_features.relative is original                 # 終わったら、もとの関数に戻す
    assert np.array_equal(found["x"], values["x"])


def test_速報の出走取消は顔ぶれから除く印に_競走除外は残す印にする():
    import duckdb
    from 共通 import keys

    con = duckdb.connect()
    names = (*keys.RACE_KEY, "データ区分", "馬番")
    con.execute(f"CREATE TABLE av ({', '.join(keys.q(name) + ' VARCHAR' for name in names)})")
    race, other = ("2026", "1229", "44", "14", "04", "01"), ("2026", "1229", "44", "14", "04", "02")
    con.executemany(f"INSERT INTO av VALUES ({', '.join('?' * len(names))})", [(*race, "1", "03"), (*race, "2", "10"), (*other, "1", "05")])
    assert south_materials.scratches(con, "".join(race)) == {3: "1", 10: "3"}          # 1 は出走取消（特徴量の表から除く）・3 は競走除外（残す）
    assert south_materials.scratches(duckdb.connect(), "".join(race)) == {}             # 速報の表が無い DB でも止まらない
