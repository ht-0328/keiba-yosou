"""ばんえいの有力候補の、写しと再現の部品・成績の中身を分ける部品のテスト。数字は作り物。"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
for folder in (ANALYSIS, ANALYSIS / "banei"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import base  # noqa: E402
import bought  # noqa: E402
import candidates_live  # noqa: E402
import chance  # noqa: E402
import checks  # noqa: E402
import closing  # noqa: E402
import common  # noqa: E402
import factors  # noqa: E402
import kept  # noqa: E402
import kept_models  # noqa: E402
import money  # noqa: E402
import n30_replay as replay  # noqa: E402
import n31_analysis as analysis  # noqa: E402
import n32_later as later  # noqa: E402
import n33_outsider_lines as lines  # noqa: E402
import n34_stake_size as stake  # noqa: E402
import outlook  # noqa: E402
import outsiders  # noqa: E402
import reasons  # noqa: E402
import relation  # noqa: E402
import slices  # noqa: E402
import strategy  # noqa: E402
import swings  # noqa: E402

import live_candidates  # noqa: E402  並行記録の置き場は n32_later が足す


@pytest.mark.parametrize(("name", "kind"), [("pyproject.toml", "コード"), ("research/a/b.py", "コード"), (f"{kept.PLACE}/最後の評価/決めた方式-ばんえい.md", "方式の文書"), (f"{kept.PLACE}/data/races.parquet", "入る表"),
                                            (f"{kept.PLACE}/data/bets-ばんえい-最後-K14.parquet", "答え"), (f"{kept.PLACE}/banei/data/features.parquet", "途中の表"), (f"{kept.PLACE}/banei/data/models/2026-04-01-s1-a1.txt", "1段目のモデル"),
                                            (f"{kept.PLACE}/banei/data/pool-馬連.txt", "払戻の見込みのモデル")])
def test_写しのファイルに種類の名前が付く(name: str, kind: str) -> None:
    assert kept.kind_of(name) == kind


def test_並行記録の計算からは写しを使えない(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(base, "PARALLEL_END", "2027-01-01")
    with pytest.raises(SystemExit, match="LOCAL4_PARALLEL"):
        kept.use()


def test_残したモデルは上書きせず_中身の違いを知らせる(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kept, "MODELS", tmp_path / "models")
    assert kept_models.keep({"a1": "木1"}, "2026-04-01", 1) == []
    assert kept_models.keep({"a1": "木1"}, "2026-04-01", 1) == []
    assert kept_models.keep({"a1": "木2"}, "2026-04-01", 1) == ["2026-04-01-s1-a1.txt"]
    assert kept_models.file_of("2026-04-01", 1, "a1").read_text(encoding="utf-8") == "木1"


class Written:
    """中身の文字だけを持つ、作り物のモデル。"""

    def __init__(self, text: str) -> None:
        self.text = text

    def model_to_string(self) -> str:
        return self.text


def test_学び直しは_数え方を決め_残したモデルと同じ書き方にそろえる(monkeypatch: pytest.MonkeyPatch) -> None:
    before, seen = dict(kept_models.first_stage.PARAMS), []

    def fit_all(*_: object) -> dict[str, Written]:
        seen.append(dict(kept_models.first_stage.PARAMS))
        return {"a1": Written("木\n[force_col_wise: 1]\n[force_row_wise: 1]\n")}

    monkeypatch.setattr(kept_models.n04_ability, "fit_all", fit_all)
    past = pd.DataFrame({"date": ["2024-01-01"]})
    assert kept_models.learn(past, [], "2024-07-01", 1) == {"a1": "木\n[force_col_wise: 0]\n[force_row_wise: 1]\n"}
    assert kept_models.learn(past, [], "2024-07-01", 1, kept_models.ROWS) == {"a1": "木\n[force_col_wise: 1]\n[force_row_wise: 0]\n"}
    assert seen == [{**before, "force_col_wise": True}, {**before, "force_row_wise": True}] and kept_models.first_stage.PARAMS == before


def test_数え方が違うだけのモデルは_違うに数えない(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kept, "MODELS", tmp_path)
    kept_models.keep({"a1": "列", "crowd": "行"}, "2026-07-01", 2)
    monkeypatch.setattr(kept_models, "learn", lambda table, names, first, seed, way: {"a1": "行の a1", "crowd": "行"})
    table = pd.DataFrame()
    assert kept_models.really_changed(["2026-07-01-s2-crowd.txt"], table, [], "2026-07-01", 2) == []
    assert kept_models.really_changed(["2026-07-01-s2-a1.txt"], table, [], "2026-07-01", 2) == ["2026-07-01-s2-a1.txt"]
    assert kept_models.really_changed([], table, [], "2026-07-01", 2) == []


def test_学び直したモデルが残したものと違えば_違うと数える(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(6)
    table = pd.DataFrame({"race_id": [f"r{at // 10}" for at in range(600)], "horse_no": [at % 10 + 1 for at in range(600)], "date": np.where(np.arange(600) < 400, "2023-12-01", "2024-02-01"), "x": rng.normal(size=600)})
    model = lgb.train({"verbose": -1, "num_leaves": 7, "num_threads": 1}, lgb.Dataset(table[["x"]][:400], 2 * table["x"][:400]), num_boost_round=5)
    monkeypatch.setattr(kept, "MODELS", tmp_path / "models")
    monkeypatch.setattr(replay.runs, "DATA", tmp_path)
    monkeypatch.setattr(replay.n04_ability, "load", lambda source: (table, ["x"]))
    monkeypatch.setattr(replay.n04_ability, "folds", lambda source: [("2024-01-01", "2024-07-01")])
    monkeypatch.setattr(replay.n04_ability, "fit_all", lambda *_: {"a1": model})
    late = table[table["date"] >= "2024-01-01"]
    late[["race_id", "horse_no"]].assign(a1=model.predict(late[["x"]])).to_parquet(tmp_path / "ability-1.parquet", index=False)
    assert [": 違う" in line for line in replay.learned("作る＋選ぶ", 1) * 2] == [False, False]
    path = kept_models.file_of("2024-01-01", 1, "a1")
    path.write_text(path.read_text(encoding="utf-8") + "余分", encoding="utf-8", newline="\n")
    assert "モデルの中身: 違う ['2024-01-01-s1-a1.txt']" in replay.learned("作る＋選ぶ", 1)[0]
    late[["race_id", "horse_no"]].assign(a1=0.0).to_parquet(tmp_path / "ability-1.parquet", index=False)
    assert "の区切り: 違う" in replay.learned("作る＋選ぶ", 1)[0]


def test_表の比べは_違いの大きさを出す() -> None:
    old = pd.DataFrame({"race_id": ["r1", "r2"], "p": [0.1, 0.2]})
    assert replay.compare("表", old, old.copy()) == "表: 同じ（2 行）"
    assert "違う（数の列のいちばん大きな差 0.01" in replay.compare("表", old, old.assign(p=[0.1, 0.21]))
    assert "違う（行 2 → 1" in replay.compare("表", old, old.head(1))


def test_クラスは年齢と級と格で決まる() -> None:
    races = pd.DataFrame({"condition": ["２歳　Ｄ　－２", "３歳　ＯＰ", "３歳上", "　　　Ｂ４－１　　430.0万未満", "　　　Ｃ２－１", "　　　ＯＰ"], "level": [0.0, 10.0, np.nan, 4.75, 2.4, 10.0], "grade": ["", "", "", "", "", "P"]})
    assert bought.class_of(races).tolist() == bought.class_of(races.astype({"level": "float32"})).tolist() == ["2歳", "3歳", "オープン", "B4", "C2", "重賞"]
    with pytest.raises(ValueError, match="持ち点"):
        bought.class_of(races.assign(level=races["level"].replace(4.75, 4.8)))


def bets(period: str, seed: int, count: int, start: int = 0) -> pd.DataFrame:
    """1レース1点の、作り物の買った組。"""
    rng = np.random.default_rng(seed)
    ticket, odds = rng.choice(["単勝", "馬連"], count), rng.uniform(3, 30, count)
    hit = rng.random(count) < 0.25
    back = np.where(hit, odds * rng.uniform(0.6, 1.4, count), 0.0)
    return pd.DataFrame({"race_id": [f"{period}{at + start:04d}" for at in range(count)], "期間": period, "date": [f"2026-01-{at % 28 + 1:02d}" for at in range(count)], "ticket": ticket, "odds": odds, "p": rng.uniform(0.05, 0.4, count), "hit": hit, "back": back, "stake": 100.0, "paid": 100 * back,
                         "列": rng.choice(["あ", "い", "う"], count)})


def test_回収率の差の内訳を足すと差になる() -> None:
    before, after = bets("作る", 1, 400), bets("最後", 2, 300)
    gap = factors.difference(before, after)
    assert gap.to_numpy().sum() == pytest.approx(after["back"].mean() - before["back"].mean())
    assert gap.loc["単勝"].sum() == pytest.approx((after["back"] * (after["ticket"] == "単勝")).mean() - (before["back"] * (before["ticket"] == "単勝")).mean())


@pytest.mark.parametrize(("rates", "rests", "counts", "name"), [([1.2, 1.1, 1.5], [1.0, 1.0, 1.0], [30, 30, 30], slices.GOOD), ([0.8, 0.9, 0.7], [1.0, 1.0, 1.0], [30, 30, 30], slices.BAD), ([0.8, 0.9, 1.7], [1.0, 1.0, 1.0], [30, 30, 30], slices.ONLY_LAST),
                                                                ([1.2, 0.9, 1.7], [1.0, 1.0, 1.0], [30, 30, 30], slices.MIXED), ([1.2, 1.1, 1.5], [1.0, 1.0, 1.0], [30, 19, 30], slices.SHORT)])
def test_向きは3期間とも同じときだけ言う(rates, rests, counts, name) -> None:
    assert slices.direction(rates, rests, counts) == name


def test_関係の無い条件では_3期間とも良い区分はおよそ8つに1つ() -> None:
    table = pd.concat([bets(period, seed, 600) for seed, period in enumerate(slices.PERIODS)])
    good, bad = chance.counts(chance.shuffled(table, {"列": slices.same("列", ["あ", "い", "う"])}, rounds=2000))
    assert good.mean() / 3 == pytest.approx(1 / 8, abs=0.03) and bad.mean() / 3 == pytest.approx(1 / 8, abs=0.03)


def test_本当に良い条件だけが_偶然では出ない目立ち方になる() -> None:
    table = pd.concat([bets(period, seed, 600) for seed, period in enumerate(slices.PERIODS)])
    strong = np.where(table["hit"], "当", table["列"])                                  # 当たりをたくさん集めた区分
    found = chance.standouts(chance.shuffled(table.assign(強い=strong), {"列": slices.same("列", ["あ", "い", "う"]), "強い": slices.same("強い", ["当", "あ", "い", "う"])}, rounds=1000))
    best = found[(found["条件"] == "強い") & (found["区分"] == "当")].iloc[0]
    assert best["向き"] == slices.GOOD and best["割合"] < 0.01
    assert (found.loc[found["条件"] == "列", "割合"] > 0.05).all()


def test_期待値と払戻の関係を当てはめる() -> None:
    rng = np.random.default_rng(5)
    ev, odds = rng.uniform(0.4, 2.0, 60000), rng.uniform(2, 20, 60000)
    hit = rng.random(60000) < (0.2 + 0.8 * ev) / odds                                    # 本当の払戻 = 0.2 + 0.8 × 期待値
    table = pd.DataFrame({"race_id": [f"202601{at % 28 + 1:02d}" for at in range(60000)], "ev": ev, "odds_hat": odds, "back": np.where(hit, odds, 0.0)})
    found = relation.fitted(table, np.array([1.5]), rounds=200)
    assert found["傾き"] == pytest.approx(0.8, abs=0.08) and found["幅の下"] < 1.4 < found["幅の上"]


def test_全部の組は_買う券種と確率の下限で絞る() -> None:
    table = pd.DataFrame({"race_id": ["2026033083010101"] * 3 + ["2026040183010101"], "ticket": ["単勝", "単勝", "馬連", "3連複"], "p": [0.06, 0.04, 0.06, 0.03], "ev": [1.1, 2.0, 0.5, 2.0], "back": [0.0, 5.0, np.nan, 40.0], "odds_hat": 10.0})
    some = relation.whole(table)
    assert some["期間"].tolist() == ["選ぶ", "最後"] and some["帯"].tolist() == ["1.0〜1.25", "2.0以上"]


def finals(table: pd.DataFrame, value: float) -> pd.DataFrame:
    return table[closing.KEYS].assign(final=value)


def test_締め切りの市場の見込みは_払戻率を締め切りのオッズで割る() -> None:
    table = pd.DataFrame({"race_id": ["r1", "r2"], "ticket": ["単勝", "馬連"], "a": [1, 1], "b": [0, 2], "c": 0, "stake": 100.0, "odds": [4.0, 10.0], "hit": [True, False], "p": 0.2})
    done = closing.with_close(table, finals(table, 5.0))
    assert done["close"].tolist() == pytest.approx([0.16, 0.15])
    assert closing.moved(done)["当たった組"] == pytest.approx(1.25) and closing.moved(done)["外れた組"] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="締め切りのオッズ"):
        closing.with_close(table, finals(table, 5.0).head(1))
    assert closing.with_close(table, finals(table, 5.0).head(1), strict=False)["close"].isna().tolist() == [False, True]


def test_先に決めた確かめは_当たりの数の比と_残りとの差を出す() -> None:
    table = pd.DataFrame({"race_id": ["r1", "r2", "r3", "r4"], "stake": [100.0, 100.0, 100.0, 0.0], "paid": [300.0, 0.0, 150.0, 0.0], "hit": [True, False, True, False], "close": [0.2, 0.2, np.nan, 0.2], "p": 0.4, checks.ODDS: [1.5, 2.5, 3.5, 1.2], checks.TOP: [7, 1, 2, 1]})
    some = pd.DataFrame({"race_id": ["20261229x", "20261229x", "20261229x"], "ev": [0.9, 1.0, 1.5], "back": [9.0, 0.0, 3.0], outsiders.DEEPEST: [9, 2, 7]})
    found = checks.values(table, some)
    assert found[checks.HITS] == (1, pytest.approx(2.5)) and found[checks.MODEL] == (2, pytest.approx(2 / 1.2)) and found[checks.WIDE] == (2, 1.5)
    assert found["1番人気のオッズが2倍未満のレース"] == (1, pytest.approx(3.0 - 0.75)) and found["◎が7番人気以下のレース"][0] == 1
    assert found[checks.FAR] == (1, 3.0) and tuple(found) == checks.NAMES


def test_あとから足した確かめは_もう結果を見ていた日を数えない() -> None:
    some = pd.DataFrame({"race_id": ["20261228x", "20261228x", "20261229x", "20261229x"], "ev": 1.2, "back": [50.0, 0.0, 2.0, 1.0], outsiders.DEEPEST: [9, 1, 8, 6]})
    table = pd.DataFrame({"race_id": ["r1"], "stake": [100.0], "paid": [0.0], "hit": [False], "close": [0.2], "p": 0.4, checks.ODDS: [1.5], checks.TOP: [7]})
    found = checks.values(table, some)
    assert found[checks.FAR] == (1, 1.0) and found[checks.WIDE] == (4, 13.25)


def test_いちばん人気の無い馬は_組の馬の中の買う時刻の人気で決まる() -> None:
    horses = pd.DataFrame({"race_id": ["r1"] * 3 + ["r2"] * 2, "horse_no": [1, 2, 3, 1, 2], "win": [9.0, 2.0, 5.0, 1.5, 3.0]})
    table = pd.DataFrame({"race_id": ["r1", "r1", "r1", "r2"], "a": [2, 2, 1, 1], "b": [0, 3, 2, 2], "c": [0, 0, 3, 0]})
    assert outsiders.deepest(table, horses).tolist() == [1, 2, 3, 2] and outsiders.marked(table, horses)[outsiders.DEEPEST].tolist() == [1, 2, 3, 2]


def far_and_near(count: int, far: float, near: float) -> pd.DataFrame:
    """期待値はどれも 1.2。7番人気以下の馬を含む組の払戻の平均が ``far``、含まない組が ``near`` の、作り物の全部の組。"""
    rng, side = np.random.default_rng(4), np.arange(count) % 2 == 0
    hit = rng.random(count) < np.where(side, far, near) / 10
    return pd.DataFrame({"race_id": [f"202401{at % 28 + 1:02d}r{at}" for at in range(count)], "期間": "作る", "p": 0.12, "ev": 1.2, "odds_hat": 10.0, "back": np.where(hit, 10.0, 0.0), outsiders.DEEPEST: np.where(side, 8, 3)})


def test_人気の無い馬を含む組と含まない組の差に_幅を付ける() -> None:
    found = outsiders.gap(far_and_near(40000, 1.4, 1.0), rounds=300)
    assert found["含む組"] == found["含まない組"] == 20000 and found["差"] == pytest.approx(0.4, abs=0.12) and 0 < found["幅の下"] < found["差"] < found["幅の上"]


def test_直す倍率は_作るの期間の払戻と期待値の比になる(monkeypatch: pytest.MonkeyPatch) -> None:
    some = far_and_near(40000, 1.4, 1.0)
    far, near = lines.scales(pd.concat([some, some.assign(期間="最後", back=99.0)]), 1.0)
    assert far == pytest.approx(1.4 / 1.2, abs=0.08) and near == pytest.approx(1.0 / 1.2, abs=0.08)
    with pytest.raises(ValueError, match="測り直した値"):
        lines.forms(some)
    monkeypatch.setattr(candidates_live, "FAR", far)
    monkeypatch.setattr(candidates_live, "NEAR", near)
    made = {name: form(some)["ev"][:2].tolist() for name, form in lines.forms(some).items()}
    assert len(made) == 5 and made["いまの形"] == [1.2, 1.2] and made["含む組だけを買う"] == [1.2, 0.0]
    assert next(ev for name, ev in made.items() if "候補" in name) == pytest.approx([1.2 * far, 1.2 * near])


def test_倍率は_買わなかった組だけでも測り直す() -> None:
    some = pd.concat([far_and_near(4000, 1.4, 1.0).assign(期間=period, ticket="馬連", a=1, b=2, c=0) for period in slices.PERIODS], ignore_index=True)
    some["race_id"] = [f"r{at}" for at in range(len(some))]
    now = some[some["back"] > 0]                                                        # 当たった組を全部買ったことにすると、買わなかった組の払戻は 0
    rows = lines.held(some, now)
    assert [row[:2] for row in rows] == [["全部の組", "含む組"], ["全部の組", "含まない組"], ["買わなかった組だけ", "含む組"], ["買わなかった組だけ", "含まない組"]]
    assert rows[0][2].endswith("（2,000 組）") and float(rows[0][5].split("（")[0]) == pytest.approx(1.4 / 1.2, abs=0.15) and rows[2][5].startswith("0.00（")


def test_見込みが低く出る理由を_作り方と当たりの数と払戻に分ける() -> None:
    some = pd.DataFrame({"期間": "作る", "p": 0.2, "odds_hat": 5.0, "ev": [0.8, 0.8, 1.0, 1.0], "back": [4.0, 0.0, 5.0, 0.0], outsiders.DEEPEST: [8, 7, 3, 6]})
    found = outsiders.why(some)
    assert list(found["含む組"].values()) == pytest.approx([2, 0.8, 1.0, 2.0, 2.5, 0.8])             # 期待値は 1.0 でなく 0.8（2つの予想が食い違う組）。当たりの数は見込み 0.4 に 1、払戻は 5 倍の見積もりに 4 倍
    assert list(found["含まない組"].values()) == pytest.approx([2, 1.0, 1.0, 2.5, 2.5, 1.0])
    three = pd.concat([some.assign(ev=some["ev"] + 0.2, 期間=period) for period in slices.PERIODS])
    rows = lines.reason(pd.concat([three, some.assign(ev=0.9)]))                                      # 期待値 1.0 に届かない組は数えない
    counts = {**dict.fromkeys(slices.PERIODS, "2"), "3期間": "6"}
    assert [row[:3] for row in rows] == [[period, side, count] for period, count in counts.items() for side in ("含む組", "含まない組")]


def test_足した組と外した組だけを_いまの形と比べる() -> None:
    now = bets("作る", 1, 3).assign(a=[1, 2, 3], b=0, c=0, paid=[0.0, 500.0, 0.0])
    new = pd.concat([now[1:], now[:1].assign(a=9, paid=300.0)], ignore_index=True)
    rows = lines.swapped("形", now, new)
    assert [row[1] for row in rows] == ["足した組", "外した組"] and rows[0][2] == rows[0][5] == "1 点・300%" and rows[1][2] == "1 点・0%" and rows[1][3] == "0 点・－"
    three = pd.concat([now, now.assign(期間="選ぶ"), now.assign(期間="最後")])
    more = pd.concat([new, now.assign(期間="選ぶ"), now.assign(期間="最後")])
    cells = lines.gained("形", three, more, rounds=200)[2:]
    assert cells[0].startswith("+300（") and cells[1] == "+0（+0〜+0）" and cells[3].startswith("+300（")


def test_並行記録の候補は_組の期待値だけを直して_決めた方式に渡す(monkeypatch: pytest.MonkeyPatch) -> None:
    good, bad = live_candidates.load(ANALYSIS / "banei", ("決めた方式", "今の方式", "期待値の線を0.10上げる"))
    assert list(good) == [candidates_live.NAME] and bad == {}
    seen: list[tuple] = []
    monkeypatch.setattr(candidates_live.backtest, "decisions", lambda *args, **rest: (seen.append((args, rest)), ([], {}))[1])
    horses = pd.DataFrame({"race_id": "r1", "horse_no": range(1, 10), "win": np.arange(1.0, 10.0)})
    table = pd.DataFrame({"race_id": "r1", "ticket": "馬連", "a": [1, 1], "b": [7, 2], "c": 0, "p": 0.06, "ev": np.array([1.16, 1.36], dtype="float32")})
    assert candidates_live.corrected(14, horses, table, "払戻の表", ("馬", "組")) == ([], {})
    (period, same, fixed, book, plan), rest = seen[0]
    assert period == "最後" and same is horses and book == "払戻の表" and plan is strategy.PLAN and rest == {"backup": ("馬", "組")}
    assert fixed["ev"].tolist() == pytest.approx([1.16 * candidates_live.FAR, 1.36 * candidates_live.NEAR]) and table["ev"].tolist() == pytest.approx([1.16, 1.36])
    bought_ones = strategy.usable(fixed, dict.fromkeys(range(1, 10), "△"), dict.fromkeys(range(1, 10), 1), plan)
    assert bought_ones["b"].tolist() == [7]


def test_実力を低く置くと_回収率の真ん中もその値になる() -> None:
    table = races([400, -100, -100, 100]).assign(paid=[500.0, 0.0, 0.0, 200.0])
    assert outlook.paybacks(table, 200, 1.2, rounds=2000).mean() == pytest.approx(1.2, abs=0.02)
    with pytest.raises(ValueError, match="高い実力"):
        outlook.paybacks(table, 10, 2.0)


def test_当たりの数で力が見える割合は_数と力が増えるほど上がる() -> None:
    assert outlook.seen_by_hits(30, 1.0) <= 0.05 < outlook.seen_by_hits(30, 1.5) < outlook.seen_by_hits(60, 1.5)
    assert outlook.seen_by_hits(30, 1.5) < outlook.seen_by_hits(30, 1.75)


def test_これからの確かめは_並行記録の最後に完了した回の日まで数える(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "実行の記録.csv"
    with pytest.raises(SystemExit, match="まだありません"):
        later.last_end(path)
    path.write_text("始めた時刻,終わりの日の次の日,結果,止まった段,秒\n1,2026-12-29,完了,,9\n2,2026-12-30,完了,,9\n3,2026-12-31,見送り,p02_copy_db,9\n4,2026-12-31,失敗,p05_facts,9\n", encoding="utf-8-sig")
    assert later.last_end(path) == "2026-12-30"
    seen: list[tuple] = []
    monkeypatch.setattr(later, "must_be_idle", lambda: None)
    monkeypatch.setattr(later, "last_end", lambda: "2026-12-30")
    monkeypatch.setattr(later.base, "PARALLEL_END", "")
    monkeypatch.setattr(later.subprocess, "run", lambda words, **rest: (seen.append((words, rest)), SimpleNamespace(returncode=3))[1])
    with pytest.raises(SystemExit) as stopped:                                          # 環境変数が無ければ、入れて流し直し、終わりの番号をそのまま返す
        later.main()
    assert stopped.value.code == 3 and len(seen) == 1 and seen[0][0][-1] == later.__file__ and seen[0][1]["env"]["LOCAL4_PARALLEL"] == "2026-12-30"


def test_並行記録が動いている間は_これからの確かめを流さない(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(later.run, "LOCK", tmp_path / "実行中.lock")
    later.must_be_idle()
    lock = later.run.only_one(later.run.LOCK)                                            # 確かめたあとの鍵は、返してある
    assert lock is not None
    with pytest.raises(SystemExit, match="動いています"):
        later.must_be_idle()
    lock.close()


def test_台帳の行から_結果の出たレースの買った組だけを作る() -> None:
    rows = pd.DataFrame({"race_id": ["r1", "r1", "r2", "r3"], "券種": ["単勝", "馬連", "", "単勝"], "a": [3, 1, 0, 2], "b": [0, 3, 0, 0], "c": 0, "金額": [100, 100, 0, 100], "開催日": "2026-12-28", "推奨度": "A", "印": ["◎3 ○1", "◎3 ○1", "◎1", "◎2"]})
    horses = pd.DataFrame({"race_id": "r1", "horse_no": [1, 2, 3], "win": [2.0, 9.0, 4.0]})
    table = pd.DataFrame({"race_id": "r1", "ticket": ["単勝", "馬連"], "a": [3, 1], "b": [0, 3], "c": 0, "p": [0.3, 0.1], "ev": [1.3, 1.4], "odds_hat": [4.0, 9.0]})
    book = money.Book(pd.DataFrame({"race_id": ["r1", "r1", "r2"], "ticket": ["単勝", "馬連", "単勝"], "a": [3, 1, 1], "b": [0, 2, 0], "c": 0, "payout": [420, 900, 100]}), pd.DataFrame({"race_id": [], "number": [], "kind": []}), pd.DataFrame({"race_id": ["r1", "r1"], "ticket": ["単勝", "馬連"], "sold": 1}))
    found = later.recorded(rows, horses, table, book)
    assert found["ticket"].tolist() == ["単勝", "馬連"] and found["back"].tolist() == [4.2, 0.0] and found["odds"].tolist() == [4.0, 9.0]
    assert found[checks.TOP].tolist() == [2, 2] and found[checks.ODDS].tolist() == [2.0, 2.0]


def test_材料ごとの点を足すと_予想のレースの平均からの差になる(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(3)
    rows = pd.DataFrame(rng.normal(size=(400, 3)), columns=["荷", "時計", "騎手"]).assign(race_id=[f"r{at // 10}" for at in range(400)])
    names = ["荷", "時計", "騎手"]
    model = lgb.train({"verbose": -1, "num_leaves": 7, "num_threads": 1}, lgb.Dataset(rows[names], rows["荷"] + 0.5 * rows["時計"]), num_boost_round=20)
    monkeypatch.setattr(kept, "MODELS", tmp_path)
    kept_models.keep({"a1": model.model_to_string()}, "2026-04-01", 1)
    score = pd.Series(model.predict(rows[names]))
    assert reasons.parts(rows, names, "2026-04-01", 1, "a1").sum(axis=1) == pytest.approx((score - score.groupby(rows["race_id"]).transform("mean")).to_numpy())


def test_理由の表は_いちばん大きな理由ごとに成績を分ける() -> None:
    table = pd.DataFrame({"race_id": ["r0", "r0", "r1"], "◎": [3, 3, 5]})
    gaps = pd.DataFrame({"race_id": ["r0", "r0", "r1"], "horse_no": [3, 4, 5], "荷": [0.3, 9.0, 0.1], "時計": [0.1, 9.0, 0.5]})
    found = reasons.table_of(reasons.of_top(table, gaps), races([200, -100]).assign(paid=[300.0, 0.0], 期間="作る"))
    assert found.index.tolist() == ["時計", "荷"] and found["3期間"].tolist() == pytest.approx([0.3, 0.2]) and found["作る"].tolist() == pytest.approx([0.3, 0.2])
    assert found["回収率 作る"].tolist() == [0.0, 3.0] and found["レース 作る"].tolist() == [1, 1]


def test_1番人気のオッズごとの全部の組の回収率は_期待値1以上だけで数える() -> None:
    some = pd.DataFrame({"期間": ["作る", "作る", "選ぶ", "最後", "最後"], "ev": [1.2, 0.9, 1.0, 1.5, 1.1], "back": [2.0, 99.0, 0.0, 3.0, 1.0], checks.ODDS: [1.5, 1.5, 1.9, 1.2, 3.0]})
    lines = [line for line in "\n".join(analysis.favourites(some, 14)).splitlines() if line.startswith("| 2倍未満") or line.startswith("| 3倍以上")]
    assert lines[0].split(" | ")[1:] == ["1 / 1 / 1", "200%", "0%", "300%", "167% |"] and "0 / 0 / 1" in lines[1]


def test_四半期の名前は_3か月ごとに変わる() -> None:
    assert [analysis.quarter_of(date) for date in ("2026-01-02", "2026-03-31", "2026-04-01", "2026-12-27")] == ["2026年1〜3月", "2026年1〜3月", "2026年4〜6月", "2026年10〜12月"]


def test_払戻の大きさごとの点を足すと_回収率になる() -> None:
    table = pd.concat([bets(period, seed, 200) for seed, period in enumerate(slices.PERIODS)])
    lines = [line.split(" | ") for line in "\n".join(analysis.sizes(table)).splitlines() if line.startswith("| ") and "倍" in line]
    whole = 100 * table.loc[table["期間"] == "最後", "back"].mean()
    assert len(lines) == 5 and sum(float(line[6]) for line in lines) == pytest.approx(whole, abs=0.3)


def test_開催日が少ないうちは_回収率の幅を出さない() -> None:
    table = bets("これから", 1, 60)
    assert later.results(table.assign(date="2026-12-28"))[0][6] == "－" and "〜" in later.results(table)[0][6]


def test_名前の付かない区分があれば止まる() -> None:
    with pytest.raises(ValueError, match="区分の名前"):
        slices.table_of(bets("作る", 1, 50), "列", slices.same("列", ["あ", "い"]))


def races(gains: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"date": [f"2026-01-{at + 1:02d}" for at in range(len(gains))], "stake": 100.0, "gain": gains, "hit": [gain > 0 for gain in gains]}, index=[f"r{at}" for at in range(len(gains))])


def test_連敗と落ち込みを日付つきで数える() -> None:
    table = races([200, -100, -100, 50, -100, -100, -100, 900, -100])
    lost = swings.streaks(table)
    assert [row["連敗"] for row in lost] == [3, 2, 1] and (lost[0]["始まり"], lost[0]["終わり"], lost[0]["減った額"]) == ("2026-01-05", "2026-01-07", -300)
    fell = swings.falls(table)
    assert fell[0]["落ち込み"] == 450 and (fell[0]["いちばん良かった日"], fell[0]["底の日"], fell[0]["戻った日"]) == ("2026-01-01", "2026-01-07", "2026-01-08")
    assert fell[1]["落ち込み"] == 100 and fell[1]["戻った日"] == ""


def test_引き直した世界の落ち込みは_連敗の額より小さくならない() -> None:
    world = swings.drawn(races([300, -100, -100, -100]), 40, rounds=200)
    assert (world["落ち込み"] >= 100 * world["連敗"]).all() and len(world) == 200


def test_自分の票で下がる倍率は_売上と点数と口数で決まる() -> None:
    one = stake.lowered(np.array([10.0]), np.array([1000.0]), np.array([1]), 10, np.array([0.75]))
    assert one[0] == pytest.approx(10 * 1010 / (1000 + 10 * 10 / 0.75))
    assert stake.lowered(np.array([10.0]), np.array([1e9]), np.array([1]), 10, np.array([0.75]))[0] == pytest.approx(10.0, abs=1e-5)
    assert stake.lowered(np.array([10.0]), np.array([1000.0]), np.array([5]), 10, np.array([0.75]))[0] > one[0]
    assert stake.lowered(np.array([10.0]), np.array([1000.0]), np.array([1]), 30, np.array([0.75]))[0] < one[0]


def staked() -> pd.DataFrame:
    """作り物の買った組。期間と券種ごとに4レース1点ずつで、当たりは1点（倍率 20 倍）。票数は 100 円単位。"""
    keys = [(ticket, period) for period in stake.PERIODS for ticket in stake.RATE for _ in range(4)]
    table = pd.DataFrame({"race_id": [f"r{at}" for at in range(len(keys))], "ticket": [key[0] for key in keys], "期間": [key[1] for key in keys], "stake": 100})
    table["paid"] = np.where(np.arange(len(keys)) % 4 == 0, 2000, 0)
    return table.assign(odds=table["paid"] / 100, votes=20000.0, points=1)


def test_1点の額を増やすほど_回収率は下がり_利益の額は増える() -> None:
    table = staked()
    rates = [stake.paid_back(table, yen).sum() / (len(table) * yen) for yen in stake.YEN]
    gains = [stake.paid_back(table, yen).sum() - len(table) * yen for yen in stake.YEN]
    assert rates == sorted(rates, reverse=True) and rates[0] < 5.0 and rates[0] == pytest.approx(5.0, abs=0.01)
    assert gains == sorted(gains)
    assert stake.paid_back(table, 1000, stake.SHIFT).sum() > stake.paid_back(table, 1000, -stake.SHIFT).sum()


def test_賭け金の表は_額ごとに1行で_計画の利益は残る割合を掛けて出す() -> None:
    table = staked()
    rows, plan = stake.results(table), stake.plans(table)
    assert [row[0] for row in rows] == [row[0] for row in plan] == [f"{yen:,} 円" for yen in stake.YEN]
    assert len(rows[0]) == 12 and len(plan[0]) == 3 + len(stake.PLANS)
    share = stake.paid_back(table, 1000).sum() / (len(table) * 1000) / 5.0
    assert plan[4][2] == common.pct(share, 2) and plan[4][1] == f"{len(table) * 1000 / stake.YEARS:,.0f}"
    assert [row[1] for row in stake.pools(table)] == ["12", "12", "12"] and stake.pools(table)[0][3] == "2,000,000"
