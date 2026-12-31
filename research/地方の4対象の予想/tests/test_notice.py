"""通知の文と、必ず買い目を出す守りのテスト（作り物のレースだけを使う）。"""

from __future__ import annotations

import dataclasses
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
import always_bets  # noqa: E402
import close_value  # noqa: E402
import decision  # noqa: E402
import notice_text  # noqa: E402
import roughness  # noqa: E402
import top_single  # noqa: E402
from sheet import RaceSheet  # noqa: E402

SOLD = ("単勝", "複勝", "枠連", "馬連", "馬単", "ワイド", "3連複", "3連単")
MARKS = {3: "◎", 1: "○", 5: "▲", 7: "☆", 2: "消"}


def horses(odds: bool = True) -> pd.DataFrame:
    size = 8
    price = np.arange(1, size + 1) * 2.0 if odds else np.full(size, np.nan)
    rank = np.arange(1, size + 1) * (1.0 if odds else np.nan)
    return pd.DataFrame({"horse_no": range(1, size + 1), "frame": range(1, size + 1), "name": [f"ウマ{at}" for at in range(1, size + 1)], "jockey": [f"騎手{at}" for at in range(1, size + 1)],
                         "rank": rank, "odds": price, "p_win": 1 / size, "p_top2": 2 / size, "p_top3": 3 / size})


def made(bets: list, kind: str = decision.NORMAL, target: str = base.KOCHI_FINAL, reasons: tuple[str, ...] = ("理由の文",)) -> decision.Decision:
    return decision.Decision("202601015411", target, dict(MARKS), bets, kind, "B", list(reasons))


def sheet(judged: decision.Decision, table: pd.DataFrame | None = None) -> RaceSheet:
    return RaceSheet("高知", 12, "架空の競走", "20:50", judged, horses() if table is None else table, SOLD, "20:36", roughness.judge(0.5, (0.2, 0.4)), "過去の成績の行")


TRIFECTA = [("3連単", 3, 1, 5, 100), ("3連単", 3, 5, 1, 100), ("3連単", 1, 3, 5, 100), ("3連単", 1, 5, 3, 100)]


def test_指示の項目が全部載る() -> None:
    out = notice_text.text(sheet(made([*TRIFECTA, ("ワイド", 1, 3, 0, 200)])))
    for word in ("高知 12R 架空の競走", "20:50 発走", base.KOCHI_FINAL, "推奨度 B（当たりやすさ）", "高知ファイナルの中では荒れやすい", "20:36 の発表分", "オッズから見た 4番人気以下が勝つ見込み 50%",
                 "レースの型: 高配当狙い（予想の勝つ見込み: 1位の馬 12%・4番人気以下の合計 62%）→ ◎ は人気馬に勝てそうな穴馬（8番）", "○▲△△ は ◎ を除いた勝つ見込みの順",
                 "◎ 8番（8枠）ウマ8 騎手8", "○ 1番（1枠）ウマ1 騎手1", "1番人気 2.0倍", "勝率 12%", "連対率 25%", "3着以内率 38%",
                 "3連単・ワイド・5点・合計 600円", "根拠: 理由の文", "注意する人気馬: 2番 ウマ2", "注目の穴馬: 7番 ウマ7", "過去の成績の行"):
        assert word in out, word


def test_印の順に並ぶ() -> None:
    lines = notice_text.horse_lines(sheet(made(TRIFECTA)))
    assert [line[0] for line in lines] == ["◎", "○", "▲", "△", "△", "☆", "注"]          # 注 は、買い目に入っているのに上の5頭に入らなかった 5番


def test_固いレースは_印は勝つ確率の順で_買い目と外した人気馬は決めた方式のまま() -> None:
    """勝つ確率は 1番が抜けて高い。決めた方式の ◎（買う馬）は 3番、消 は 2番。"""
    table = horses().assign(p_win=[0.45, 0.20, 0.12, 0.08, 0.06, 0.04, 0.03, 0.02])
    out = notice_text.text(sheet(made([*TRIFECTA, ("ワイド", 1, 3, 0, 200)]), table))
    for word in ("レースの型: 固い（予想の勝つ見込み: 1位の馬 45%・4番人気以下の合計 23%）→ ◎ は能力どおり、いちばん勝ちそうな馬", "◎ 1番（1枠）ウマ1", "○ 2番（2枠）ウマ2", "▲ 3番（3枠）ウマ3",
                 "3連単・ワイド・5点・合計 600円", "注意する人気馬: 2番 ウマ2", "注目の穴馬: 7番 ウマ7"):
        assert word in out, word


def test_混戦は_期待値で選んだ買う馬が本命で_残りは勝つ確率の順() -> None:
    """上位の勝つ確率が近い。決めた方式の ◎（買う馬）は 3番。"""
    table = horses().assign(p_win=[0.30, 0.25, 0.15, 0.10, 0.08, 0.06, 0.04, 0.02])
    out = notice_text.text(sheet(made([*TRIFECTA, ("ワイド", 1, 3, 0, 200)]), table))
    for word in ("レースの型: 混戦（予想の勝つ見込み: 1位の馬 30%・4番人気以下の合計 30%）→ ◎ は期待値で選んだ馬（3番）", "◎ 3番（3枠）ウマ3", "○ 1番（1枠）ウマ1", "▲ 2番（2枠）ウマ2",
                 "3連単・ワイド・5点・合計 600円", "注意する人気馬: 2番 ウマ2", "注目の穴馬: 7番 ウマ7"):
        assert word in out, word


def test_穴馬と外した人気馬は_上の印になっても行から落とさない() -> None:
    table = horses().assign(p_win=[0.10, 0.25, 0.13, 0.02, 0.08, 0.06, 0.32, 0.04])          # 決めた方式の ☆ の 7番がいちばん勝ちそうな穴馬で、消 の 2番が2番手
    out = notice_text.text(sheet(made(TRIFECTA), table))
    for word in ("レースの型: 高配当狙い", "◎ 7番（7枠）ウマ7", "○ 2番（2枠）ウマ2", "注意する人気馬: 2番 ウマ2", "注目の穴馬: 7番 ウマ7"):
        assert word in out, word


def test_本命の単勝の過去の成績は_型と単勝を買うかで選んで_型の行の下に出す() -> None:
    table = horses().assign(p_win=[0.30, 0.25, 0.15, 0.10, 0.08, 0.06, 0.04, 0.02])          # 混戦で、◎ は買う馬の 3番
    records = {"混戦・単勝も買う": "単勝も買う ◎ の成績", "混戦・単勝は買わない": "単勝は買わない ◎ の成績", "固い・単勝は買わない": "固い ◎ の成績"}
    for bets, word in (([*TRIFECTA, ("単勝", 3, 0, 0, 100)], "単勝も買う ◎ の成績"), (TRIFECTA, "単勝は買わない ◎ の成績")):
        one = RaceSheet("高知", 12, "架空の競走", "20:50", made(bets), table, SOLD, "20:36", roughness.judge(0.5, (0.2, 0.4)), "過去の成績の行", records)
        lines = notice_text.text(one).split("\n")
        at = next(index for index, line in enumerate(lines) if line.startswith("レースの型: 混戦"))
        assert lines[at + 1] == word and lines[at + 2] == notice_text.MARK_NOTE
    assert notice_text.single_lines(sheet(made(TRIFECTA), table)) == []          # 数えた値が無ければ出さない


def test_大井のレースの狙い馬は_大井だけの決まりの言い方と成績で出す_固い型でも出す() -> None:
    chances = [0.45, 0.17, 0.12, 0.10, 0.07, 0.05, 0.03, 0.01]          # 固い
    table = horses().assign(p_win=chances, ev_close=[0.8, 0.9, 1.0, 1.1, 1.0, 1.25, 1.2, np.nan])          # 大井の線（1.2）を超えるのは 6番と 7番。南関東の線（1.3）には届かない
    oi_names = [top_single.aimed_key(name, close_value.OI) for name in (top_single.AIMED, top_single.AIMED_PLACE)]
    records = {top_single.AIMED: "南関東の狙い馬の成績", top_single.AIMED_PLACE: "南関東の狙い馬の複勝の成績", oi_names[0]: "大井の狙い馬の成績", oi_names[1]: "大井の狙い馬の複勝の成績", "固い・単勝は買わない": "固い ◎ の成績"}
    judged = dataclasses.replace(made(TRIFECTA, target=base.SOUTH), race_id="2026010144120611")          # 9〜10 文字目が大井の番号
    one = RaceSheet("大井", 12, "架空の競走", "20:50", judged, table, SOLD, "20:36", roughness.judge(0.5, (0.2, 0.4)), "過去の成績の行", records)
    rule = close_value.rule_of(base.SOUTH, judged.race_id)
    assert notice_text.aimed_lines(one) == [f"単勝の狙い馬: 6番（{rule.means}）", "大井の狙い馬の成績", "大井の狙い馬の複勝の成績"] and rule.means != notice_text.AIMED_MEANS
    bet = "狙い馬の買い目: 単勝 6番・複勝 6番 各 100円（合計 200円。上の買い目とは別に、単勝の狙い馬で買う分）"
    assert notice_text.aimed_bet_lines(one) == [bet] and bet in notice_text.text(one).split("\n") and "3連単・4点・合計 400円" in notice_text.text(one)
    assert notice_text.type_lines(one)[-2] == "固い ◎ の成績"          # 固い型の ◎（勝つ確率の順の 3番）は狙い馬でないので、型ごとの ◎ の成績の行も出す
    bare = dataclasses.replace(one, single_records={top_single.AIMED: "南関東の狙い馬の成績", top_single.AIMED_PLACE: "南関東の狙い馬の複勝の成績"})
    assert notice_text.aimed_lines(bare) == [f"単勝の狙い馬: 6番（{rule.means}）"]          # 大井の成績が置き場に無ければ、南関東の決まりの成績を代わりに出さない
    kawasaki = dataclasses.replace(one, venue="川崎", decision=dataclasses.replace(judged, race_id="2026010145120611"))
    assert notice_text.aimed_lines(kawasaki) == [] and notice_text.aimed_bet_lines(kawasaki) == []          # 同じ馬の表でも、ほかの競馬場は南関東の決まり（固い型では選ばない）


def test_単勝の狙い馬がいれば_型の行の下に_その馬と選び方の成績を出す() -> None:
    chances = [0.30, 0.25, 0.15, 0.10, 0.08, 0.06, 0.04, 0.02]          # 混戦
    table = horses().assign(p_win=chances, ev_close=[0.8, 0.9, 1.0, 1.1, 1.0, 1.4, 1.2, np.nan])          # 狙い馬は 6番。◎ になる
    records = {top_single.AIMED: "狙い馬の成績", top_single.AIMED_PLACE: "狙い馬の複勝の成績", "混戦・単勝は買わない": "単勝は買わない ◎ の成績", "固い・単勝は買わない": "固い ◎ の成績"}
    one = RaceSheet("大井", 12, "架空の競走", "20:50", made(TRIFECTA, target=base.SOUTH), table, SOLD, "20:36", roughness.judge(0.5, (0.2, 0.4)), "過去の成績の行", records)
    lines = notice_text.text(one).split("\n")
    at = next(index for index, line in enumerate(lines) if line.startswith("レースの型: 混戦"))
    assert lines[at].endswith("◎ は期待値で選んだ馬（6番）") and lines[at + 1] == f"単勝の狙い馬: 6番（{notice_text.AIMED_MEANS}）"
    assert lines[at + 2:at + 5] == ["狙い馬の成績", "狙い馬の複勝の成績", notice_text.MARK_NOTE]          # ◎ が狙い馬なら、型ごとの ◎ の成績の行は出さない。南関東は、複勝の成績も出す
    bet = "狙い馬の買い目: 単勝 6番・複勝 6番 各 100円（合計 200円。上の買い目とは別に、単勝の狙い馬で買う分）"
    assert lines[lines.index("- 根拠: 理由の文") + 1] == bet and notice_text.aimed_bets(one) == [("単勝", 6, 0, 0, 100), ("複勝", 6, 0, 0, 100)]          # 決めた方式の買い目の下に、別の買い目として出す
    assert "3連単・4点・合計 400円" in notice_text.text(one)          # 決めた方式の買い目は、1点も変えない
    assert notice_text.aimed_card_lines(one) == ["狙い馬の単勝: 6 100円", "狙い馬の複勝: 6 100円"]          # 画像の買い目の欄には、券種ごとの短い行
    both = RaceSheet("大井", 12, "架空の競走", "20:50", made([*TRIFECTA, ("単勝", 6, 0, 0, 100)], target=base.SOUTH), table, SOLD, "20:36", roughness.judge(0.5, (0.2, 0.4)), "", records)
    assert notice_text.aimed_bet_lines(both) == [bet.removesuffix("）") + "。単勝 6番は上の買い目にもあるので、合わせて 200円）"]          # 決めた方式も同じ単勝を買うときは、重なることを添える
    skipped = RaceSheet("大井", 12, "架空の競走", "20:50", made([], decision.SKIP, base.SOUTH), table, SOLD, "20:36", roughness.judge(0.5, (0.2, 0.4)), "", records)
    assert notice_text.bet_part(skipped) == ["買い目: 見送り", "- 理由: 理由の文", bet]          # 決めた方式が見送りでも、狙い馬の買い目は出す
    firm = RaceSheet("大井", 12, "架空の競走", "20:50", made(TRIFECTA, target=base.SOUTH), table.assign(p_win=[0.45, 0.17, 0.12, 0.10, 0.07, 0.05, 0.03, 0.01]), SOLD, "20:36",
                     roughness.judge(0.5, (0.2, 0.4)), "過去の成績の行", records)
    assert notice_text.type_lines(firm)[1] == "固い ◎ の成績" and notice_text.aimed_lines(firm) == [] and notice_text.aimed_bet_lines(firm) == []          # 固い型のレースには、狙い馬も、狙い馬の買い目も無い
    assert notice_text.aimed_lines(sheet(made(TRIFECTA))) == []          # 締め切りの見立ての期待値の無い対象には出さない
    kochi = RaceSheet("高知", 12, "架空の競走", "20:50", made(TRIFECTA, target=base.KOCHI_FINAL), table.assign(ev_close=[0.8, 0.9, 1.0, 1.1, 1.0, 1.25, 1.2, np.nan]), SOLD, "20:36",
                      roughness.judge(0.5, (0.2, 0.4)), "過去の成績の行", records)
    assert notice_text.aimed_lines(kochi) == [f"単勝の狙い馬: 6番（{close_value.RULES[base.KOCHI_FINAL].means}）", "狙い馬の成績"]          # 高知ファイナルは線が 1.0 で、言い方も別
    assert notice_text.aimed_bet_lines(kochi) == [] and "狙い馬の買い目" not in notice_text.text(kochi)          # 高知ファイナルの狙い馬は印だけ（買い目も、複勝の成績の行も無い）
    south = RaceSheet("大井", 12, "架空の競走", "20:50", made(TRIFECTA, target=base.SOUTH), kochi.horses, SOLD, "20:36", roughness.judge(0.5, (0.2, 0.4)), "過去の成績の行", records)
    assert notice_text.aimed_lines(south) == []          # 同じ値でも、南関東の線（1.3）には届かない


def test_勝つ見込みが無ければ_型を決めずに買い目の印を出す() -> None:
    out = notice_text.text(sheet(made(TRIFECTA), horses().assign(p_win=np.nan)))
    assert notice_text.NO_CHANCE in out and notice_text.MARK_NOTE not in out and "◎ 3番（3枠）ウマ3" in out


@pytest.mark.parametrize("target", base.ALWAYS)
def test_必ず買い目を出す対象は買い目なしの通知を作れない(target: str) -> None:
    for bad in (made([], target=target), made([], decision.SKIP, target)):
        with pytest.raises(notice_text.BadSheet):
            notice_text.text(sheet(bad))


def test_見送りは理由を出す() -> None:
    out = notice_text.text(sheet(made([], decision.SKIP, base.SOUTH, ("期待値が足りない",))))
    assert "買い目: 見送り" in out and "理由: 期待値が足りない" in out and "推奨度 見送り" in out


def test_枠の券種は枠番と分かる() -> None:
    out = notice_text.text(sheet(made([("枠連", 1, 3, 0, 300)], target=base.SOUTH)))
    assert "枠連（枠番）: 1-3 300円" in out


def test_消の馬を買う通知は作れない() -> None:
    with pytest.raises(notice_text.BadSheet):
        notice_text.text(sheet(made([("ワイド", 2, 3, 0, 100)])))


def test_オッズが無ければ作らずに線で書く() -> None:
    out = notice_text.text(RaceSheet("高知", 12, "架空の競走", "20:50", made(TRIFECTA, decision.FALLBACK), horses(odds=False), SOLD))
    assert "人気－ オッズ－" in out and "オッズ なし" in out and "代わりの買い目" in out and notice_text.NO_TYPE in out


def frames() -> dict[int, int]:
    return {number: number for number in range(1, 9)}


def broken() -> decision.Decision:
    raise RuntimeError("モデルが読めない")


def test_ふだんの方式がこわれても代わりの買い目が出る() -> None:
    result = always_bets.decide([("ふだん", broken), ("空", lambda: made([])), ("代わり", lambda: made([("複勝", 3, 0, 0, 100)]))], frames(), SOLD)
    assert result.kind == decision.FALLBACK and result.bets and "代わり" in result.reasons[0]


def test_ふだんの方式が通ればそのまま() -> None:
    assert always_bets.decide([("ふだん", lambda: made(TRIFECTA)), ("代わり", broken)], frames(), SOLD).kind == decision.NORMAL


def test_全部だめなら理由を全部付けて止まる() -> None:
    with pytest.raises(always_bets.NoValidBet, match="モデルが読めない.*買い目が無い"):
        always_bets.decide([("ふだん", broken), ("空", lambda: made([]))], frames(), SOLD)


def test_荒れやすさは4番人気以下の勝つ見込みで決まる() -> None:
    chance = roughness.outsider_chance(pd.Series([1, 2, 3, 4, 5]), pd.Series([0.4, 0.2, 0.2, 0.1, 0.1]))
    assert chance == pytest.approx(0.2)
    assert [roughness.judge(value, (0.2, 0.4)).name for value in (0.1, 0.2, 0.4)] == ["堅い", "ふつう", "荒れやすい"]
