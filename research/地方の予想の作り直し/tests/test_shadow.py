"""並行記録の部品（発走時刻の読み取り・使うモデルの選び方・事実表の払戻・成績の数え方）を、架空の値で確かめる。"""

from __future__ import annotations

import pandas as pd
import pytest

from 地方の予想の作り直し.analysis import shadow


def write_log(folder, day: str, lines: list[str]) -> None:
    (folder / "logs").mkdir(parents=True, exist_ok=True)
    (folder / "logs" / f"進み具合-地方-{day}.log").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_発走時刻は進み具合ログから読み_あとの行で上書きする(tmp_path, monkeypatch):
    monkeypatch.setattr(shadow, "NOTIFY", tmp_path)
    write_log(tmp_path, "2026-12-26", [
        "08:35:04 通知を始めます（--local）",
        "08:41:32 架空 1R（10:40 発走）: 10:30 まで待ちます（あと 108 分）",
        "10:20:00 架空 1R（10:45 発走）: 10:35 まで待ちます（あと 15 分）",          # 発走時刻が変わった
        "19:46:19 架空 10R なにかの記念（20:20 発走）: 20:10 まで待ちます（あと 24 分）",
        "19:50:00 知らない場 3R（12:00 発走）: 11:50 まで待ちます",                    # 平地の競馬場の一覧に無い
    ])
    table = shadow.post_times("2026-12-26", {"架空": "54"})
    assert dict(zip(table["k"], table["post"])) == {202612265401: 10 * 60 + 45, 202612265410: 20 * 60 + 20}


def test_ログが無い日は止まる(tmp_path, monkeypatch):
    monkeypatch.setattr(shadow, "NOTIFY", tmp_path)
    with pytest.raises(SystemExit):
        shadow.post_times("2026-12-26", {"架空": "54"})


def models(folder, days: list[str]) -> None:
    for day in days:
        (folder / day).mkdir(parents=True)
        (folder / day / f"stage2-K{shadow.OFFSET}.json").write_text("{}", encoding="utf-8")


def test_モデルは_その日より前だけで学んだもののうち_いちばん新しいものを使う(tmp_path, monkeypatch):
    monkeypatch.setattr(shadow, "MODELS", tmp_path)
    models(tmp_path, ["2026-12-17", "2026-12-27"])
    assert shadow.model_folder("2026-12-26", False) == (tmp_path / "2026-12-17", False)
    assert shadow.model_folder("2026-12-27", False) == (tmp_path / "2026-12-27", False)          # 締め日は「その日より前」なので、締め日の当日は使える


def test_その日が学びに入っているモデルしか無ければ記録しない(tmp_path, monkeypatch):
    monkeypatch.setattr(shadow, "MODELS", tmp_path)
    models(tmp_path, ["2026-12-27"])
    with pytest.raises(SystemExit):
        shadow.model_folder("2026-12-26", False)
    assert shadow.model_folder("2026-12-26", True) == (tmp_path / "2026-12-27", True)


def test_事実表の払戻は_払戻のあった馬だけ_単勝と複勝の行になる():
    deck = pd.DataFrame({"race_id": ["R1", "R1", "R1"], "horse_no": [1, 2, 3], "win_payout": [450.0, 0.0, None], "place_payout": [160.0, 210.0, None]})
    table = shadow.fact_payouts(deck)
    assert sorted(zip(table["ticket"], table["a"], table["payout"])) == [("単勝", 1, 450.0), ("複勝", 1, 160.0), ("複勝", 2, 210.0)]


def test_成績は_返還と未精算の買い目を数えない():
    done = pd.DataFrame({"race_id": ["R1", "R1", "R2", "R3"], "ticket": ["単勝", "馬単", "単勝", "単勝"], "stake": [100.0, 100.0, 0.0, 100.0], "paid": [450.0, 0.0, 0.0, 0.0],
                         "refunded": [False, False, True, False], "open": [False, True, False, False]})
    assert shadow.totals(done) == {"レース": 2, "点数": 2, "購入額": 200.0, "払戻額": 450.0, "的中したレース": 1, "返還の点数": 1, "未精算の点数": 1}
