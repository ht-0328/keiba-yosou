"""Local4RaceCard（4対象の判断の記録から全頭の表の画像の中身を組む）と、通知に画像を添付する段のテスト。馬と数字は架空。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from 今週の予想.forecast_columns import HORSE_NAME, HORSE_NO, MARK, PLACE_VALUE, PROBABILITY, WIN_ODDS, WIN_VALUE
from 今週の予想.mark_rule import NO_MARK

from 発走前の通知.local4_message import Local4Message
from 発走前の通知.local4_race_card import Local4RaceCard
from 発走前の通知.local4_store import Local4Store
from 発走前の通知.race_image import RaceImage
from 発走前の通知.race_notice import RaceNotice

_RID = "2026122944140409"
_BANEI = "2026122983190501"


def _horse(number: int, frame: int, name: str, rank: int | None, odds: float | None, win: float, top3: float | None) -> dict:
    return {"horse_no": number, "rank": rank, "odds": odds, "p_win": win, "p_top2": None if top3 is None else (win + top3) / 2, "p_top3": top3, "frame": frame, "name": name, "jockey": f"騎手{number}"}


def _record(**changes) -> dict:
    record = {
        "対象": "交流重賞", "種類": "通常", "推奨度": "A", "文": "決めた方式の文",
        "見出し": {"場": "大井", "R": 9, "レース名": "テスト大賞典", "発走": "15:40"},
        "オッズの発表": {"時刻": "15:26", "発走の何分前": 14, "0時からの分": 926},
        "印": {"3": "◎", "1": "○", "4": "消"},
        "馬": [_horse(1, 1, "ウマイチ", 2, 4.0, 0.20, 0.50), _horse(2, 2, "ウマニ", 4, 30.0, 0.05, 0.15), _horse(3, 3, "ウマサン", 1, 2.0, 0.45, 0.80),
              _horse(4, 4, "ウマヨン", 3, 6.0, 0.10, 0.30), _horse(5, 5, "ウマゴ", 5, None, 0.02, None)],
        "買い目": [["複勝", 3, 0, 0, 100]], "買い目の行": ["複勝: 3 100円"], "根拠": ["複勝 3番: 当たる確率の見込み 80%"],
    }
    return record | changes


def test_全頭を載せる_印の無い馬も_印の順に() -> None:
    card = Local4RaceCard.from_record(_record(), {3: "逃げ"})
    assert card.heading == "大井 9R" and card.name == "テスト大賞典" and card.post == "15:40 発走"
    assert card.timing == "交流重賞・オッズ 15:26 の発表分" and card.race_day and card.badge == "推奨度 A"
    assert card.table[HORSE_NO].tolist() == [3, 1, 4, 2, 5]                      # ◎ ○ 消、無印は 3着以内の確率の高い順
    assert card.table[MARK].tolist() == ["◎", "○", "消", NO_MARK, NO_MARK]
    assert card.table[HORSE_NAME].tolist()[0] == "ウマサン" and card.frames[3] == 3 and card.jockeys[5] == "騎手5" and card.styles == {3: "逃げ"}
    first = card.table.iloc[0]
    assert first[WIN_ODDS] == 2.0 and first[PROBABILITY] == 0.80 and first[WIN_VALUE] == pytest.approx(0.90)
    last = card.table.iloc[-1]
    assert last[WIN_ODDS] != last[WIN_ODDS] and last[PROBABILITY] == 0.0 and last[WIN_VALUE] != last[WIN_VALUE]   # 値の無い馬は欠損（確率は 0 で描く）
    assert card.table[PLACE_VALUE].isna().all()                                  # 複勝オッズの無い記録は、複勝の期待値が欠損
    assert card.footer.lines == ("複勝: 3 100円",) and card.footer.total == "合計 1点 100円" and card.footer.notes == ("複勝 3番: 当たる確率の見込み 80%",)


def test_見立ての印があれば_それを出す() -> None:
    card = Local4RaceCard.from_record(_record(見立ての印={"3": "◎", "1": "○", "4": "▲", "2": "☆"}))
    assert card.table[HORSE_NO].tolist() == [3, 1, 4, 2, 5] and card.table[MARK].tolist() == ["◎", "○", "▲", "☆", NO_MARK]


def test_レースの型は_買い目の欄のいちばん上に出す() -> None:
    line = "レースの型: 混戦（予想の勝つ見込み: 1位の馬 30%・4番人気以下の合計 30%）→ ◎ は期待値で選んだ馬（3番）"
    card = Local4RaceCard.from_record(_record(レースの型={"名前": "混戦", "◎": 3, "文": line}))
    assert card.footer.notes == (line, "複勝 3番: 当たる確率の見込み 80%")
    single = "◎ の単勝の過去の成績（混戦・単勝は買わないの ◎）: …"
    card = Local4RaceCard.from_record(_record(レースの型={"名前": "混戦", "◎": 3, "文": line, "単勝の文": single}))
    assert card.footer.notes == (line, single, "複勝 3番: 当たる確率の見込み 80%")          # 単勝の過去の成績は、型の行のすぐ下
    aimed = {"馬番": 2, "文": ["単勝の狙い馬: 2番（…）", "単勝の狙い馬の単勝の過去の成績: …"]}
    card = Local4RaceCard.from_record(_record(レースの型={"名前": "固い", "◎": 3, "文": line, "単勝の文": single}, 単勝の狙い馬=aimed))
    assert card.footer.notes == (line, *aimed["文"], single, "複勝 3番: 当たる確率の見込み 80%")          # 単勝の狙い馬の行は、型の行と ◎ の成績の行の間
    assert Local4RaceCard.from_record(_record(レースの型={"名前": "混戦", "◎": 3, "文": line}, 単勝の狙い馬=None)).footer.notes == (line, "複勝 3番: 当たる確率の見込み 80%")
    assert Local4RaceCard.from_record(_record(レースの型=None)).footer.notes == ("複勝 3番: 当たる確率の見込み 80%",)          # 型を決められなかった記録


def test_狙い馬の買い目は_決めた方式の買い目の下に出して_合計に足す() -> None:
    bets = ["狙い馬の単勝: 2 100円", "狙い馬の複勝: 2 100円"]
    aimed = {"馬番": 2, "文": ["単勝の狙い馬: 2番（…）"], "買い目": [["単勝", 2, 0, 0, 100], ["複勝", 2, 0, 0, 100]], "買い目の行": bets}
    card = Local4RaceCard.from_record(_record(単勝の狙い馬=aimed))
    assert card.footer.lines == ("複勝: 3 100円", *bets) and card.footer.total == "合計 3点 300円" and card.footer.notes[0] == "単勝の狙い馬: 2番（…）"
    RaceImage().draw(card)                                                       # 描ける
    skipped = Local4RaceCard.from_record(_record(種類="見送り", 推奨度="見送り", 買い目=[], 買い目の行=[], 単勝の狙い馬=aimed))          # 決めた方式が見送りでも、狙い馬の買い目は出す
    assert skipped.footer.lines == tuple(bets) and skipped.footer.total == "合計 2点 200円" and skipped.badge == "見送り"
    marked = Local4RaceCard.from_record(_record(単勝の狙い馬={"馬番": 2, "文": ["単勝の狙い馬: 2番（…）"]})).footer          # 狙い馬を印にだけ使う対象・前の形の記録
    assert marked.lines == ("複勝: 3 100円",) and marked.total == "合計 1点 100円"


def test_買い目から外した人気馬は_買い目の欄に出す() -> None:
    card = Local4RaceCard.from_record(_record(見立ての印={"3": "◎", "1": "○", "4": "▲"}, 注意する人気馬=[4]))
    assert card.table[MARK].tolist()[:3] == ["◎", "○", "▲"] and card.footer.notes[-1] == "注意する人気馬（買い目から外した）: 4番"
    assert Local4RaceCard.from_record(_record()).footer.notes == ("複勝 3番: 当たる確率の見込み 80%",)


def test_複勝の期待値は_3着以内の確率に複勝オッズの低い方を掛ける() -> None:
    card = Local4RaceCard.from_record(_record(複勝オッズ={"1": 1.6, "3": 1.1, "5": 9.9}))
    values = dict(zip(card.table[HORSE_NO], card.table[PLACE_VALUE]))
    assert values[3] == pytest.approx(0.88) and values[1] == pytest.approx(0.80)
    assert values[2] != values[2] and values[5] != values[5]                     # 複勝オッズの無い馬と、確率の無い馬は欠損
    RaceImage().draw(card)                                                       # 描ける


def test_判断と同じ作りの期待値が記録にあれば_それを出して_断りを添える() -> None:
    horses = [dict(horse, ev_win=value, ev_place=placed) for horse, value, placed in zip(_record()["馬"], (0.82, 1.14, 0.91, None, None), (0.95, 1.31, 0.88, 1.02, None))]
    card = Local4RaceCard.from_record(_record(馬=horses, 複勝オッズ={"1": 1.6, "3": 1.1}))
    win, place = dict(zip(card.table[HORSE_NO], card.table[WIN_VALUE])), dict(zip(card.table[HORSE_NO], card.table[PLACE_VALUE]))
    assert win[1] == 0.82 and win[2] == 1.14 and win[3] == 0.91 and win[4] != win[4]          # 勝つ確率 × 今のオッズ（2番は 1.5）ではない。値の無い馬は欠損
    assert place[1] == 0.95 and place[3] == 0.88 and place[4] == 1.02 and place[5] != place[5]   # 3着以内の確率 × 複勝オッズの低い方（1番は 0.80）ではない
    assert card.footer.notes[-1].startswith("表の単勝・複勝の期待値は、確率 × 確定の払戻の見込み")
    RaceImage().draw(card)                                                       # 描ける
    only_win = [{name: value for name, value in horse.items() if name != "ev_place"} for horse in horses]
    card = Local4RaceCard.from_record(_record(馬=only_win, 複勝オッズ={"1": 1.6, "3": 1.1}))
    place = dict(zip(card.table[HORSE_NO], card.table[PLACE_VALUE]))
    assert place[1] == pytest.approx(0.80) and place[3] == pytest.approx(0.88)                    # 複勝の値が無ければ、複勝はこれまでの式
    assert card.footer.notes[-1].startswith("表の単勝の期待値は、確率 × 確定の払戻の見込み") and "今の複勝オッズ" in card.footer.notes[-1]
    assert not any(note.startswith("表の単勝") for note in Local4RaceCard.from_record(_record()).footer.notes)   # 値の無い記録には、断りを付けない


def test_見送りとオッズの無いレース() -> None:
    card = Local4RaceCard.from_record(_record(種類="見送り", 推奨度="見送り", オッズの発表=None, 買い目=[], 買い目の行=[], 根拠=["オッズの発表が届いていない"]))
    assert card.badge == "見送り" and card.timing == "交流重賞・オッズなし" and not card.race_day
    assert card.footer.none and card.footer.notes == ("オッズの発表が届いていない",)
    RaceImage().draw(card)                                                       # 描ける


def test_見出しの無い記録は_組めない() -> None:
    with pytest.raises(KeyError):
        Local4RaceCard.from_record({"対象": "南関東", "文": "文", "印": {}, "馬": []})


class _Inner:
    def build(self, rid: str) -> RaceNotice:
        return RaceNotice(f"これまで {rid}")


class _Styles:
    """推定脚質の部品の代わり。読まれたレースを覚える。"""

    def __init__(self, fail: bool = False) -> None:
        self.read_rids: list[str] = []
        self._fail = fail

    def read(self, rid: str) -> dict[int, str]:
        self.read_rids.append(rid)
        if self._fail:
            raise OSError("元DB を開けない")
        return {3: "差し"}


def _save(store: Local4Store, rid: str, record: dict) -> None:
    store.path(rid).parent.mkdir(parents=True, exist_ok=True)
    store.path(rid).write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")


def test_通知に_全頭の表の画像を添付する(tmp_path: Path) -> None:
    store, styles = Local4Store(tmp_path), _Styles()
    _save(store, _RID, _record())
    notice = Local4Message(_Inner(), store, styles=styles, log=lambda text: None).build(_RID)
    assert notice.text == "決めた方式の文" and notice.attachments == (store.image_path(_RID),)
    assert store.image_path(_RID) == tmp_path / "2026-12-29" / f"{_RID}.png" and store.image_path(_RID).stat().st_size > 1000
    assert styles.read_rids == [_RID]
    assert store.days("2026-12-01", "2026-12-31") == ["2026-12-29"]             # 画像のファイルは、記録として数えない


def test_ばんえいは脚質を読まない_脚質が読めなくても画像は出す(tmp_path: Path) -> None:
    store, styles, said = Local4Store(tmp_path), _Styles(fail=True), []
    _save(store, _BANEI, _record(対象="ばんえい"))
    _save(store, _RID, _record())
    message = Local4Message(_Inner(), store, styles=styles, log=said.append)
    assert message.build(_BANEI).attachments == (store.image_path(_BANEI),) and styles.read_rids == []
    assert message.build(_RID).attachments == (store.image_path(_RID),) and "推定脚質を読めませんでした" in said[0]


def test_画像を描けなければ_文だけを出す(tmp_path: Path) -> None:
    store, said = Local4Store(tmp_path), []
    _save(store, _RID, {"対象": "南関東", "文": "決めた方式の文"})                    # 見出しも馬の表も無い記録
    notice = Local4Message(_Inner(), store, log=said.append).build(_RID)
    assert notice.text == "決めた方式の文" and notice.attachments == () and "画像を描けませんでした" in said[0]
