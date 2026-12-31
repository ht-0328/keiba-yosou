"""地方の4対象の1レースの判断の記録から、全頭の表の画像の中身を組む。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from 今週の予想.forecast_columns import HORSE_NAME, HORSE_NO, MARK, PLACE_VALUE, PROBABILITY, WIN_ODDS, WIN_VALUE
from 今週の予想.mark_rule import MARK_ORDER, NO_MARK

from 発走前の通知.bet_footer import BetFooter

#: 画像の買い目の欄の札。
FOOTER_LABEL = "買い目"
#: 記録の項目の名前（書くのは研究「地方の4対象の予想」の analysis/live/decide.py）。
HEAD, HORSES, MARKS, LINES, BETS, REASONS, GRADE, KIND, ODDS, TARGET = "見出し", "馬", "印", "買い目の行", "買い目", "根拠", "推奨度", "種類", "オッズの発表", "対象"
#: 通知に出す印（見立ての印。◎ はレースの型で決め、○▲△△ は勝つ確率の順）。この項目の無い記録は、決めた方式の印（``MARKS``）を出す。
SHOWN_MARKS = "見立ての印"
#: レースの型（固い・高配当狙い・混戦）と ◎ の決め方の1行（``文``）。型を決められなかった記録・前の形の記録には無い。買い目の欄のいちばん上に出す。
RACE_TYPE, TYPE_TEXT = "レースの型", "文"
#: 同じ項目の中の、◎ の単勝の過去の成績の1行（数えた値の無い記録には無い）。型の行のすぐ下に出す。
SINGLE_TEXT = "単勝の文"
#: 単勝の狙い馬（南関東・高知ファイナル・交流重賞。いないレース・ほかの対象の記録には無い）の行（``文`` の並び: 狙い馬の行と、その選び方の過去の成績の行）。型の行のすぐ下に出す。
AIMED = "単勝の狙い馬"
#: 狙い馬の買い目（南関東。決めた方式の買い目とは別の買い目）の行。買い目の欄の、決めた方式の買い目の下に出す。合計には両方を足す。
AIMED_LINES = "買い目の行"
#: 決めた方式が買い目から外した人気馬（馬番の一覧）。通知の印が 消 でなくなることがあるので、買い目の欄に1行で出す。
LEFT_OUT = "注意する人気馬"
#: 記録の、馬番 → 複勝オッズの低い方（届いていた発表のもの。無ければ項目ごと無いか空）。
PLACE_ODDS = "複勝オッズ"
#: 記録の馬の表の、判断と同じ作りの期待値の列（当たる確率 × 確定の払戻の見込み。書くのは研究の analysis/live/table_values.py。南関東とばんえい）。
#: 単勝は、判断が買う馬を選ぶのに使った値。複勝は同じ作りの値で、買い目には使っていない。列の無い記録（ほかの対象・オッズが古いレース・前の形の記録）は、今のオッズとの掛け算。
EV_WIN, EV_PLACE = "ev_win", "ev_place"
#: 判断と同じ作りの値を出したときに、買い目の欄に添える断り（表の数字が、表の確率 × 表のオッズ と合わない理由）。
BOTH_NOTE = "表の単勝・複勝の期待値は、確率 × 確定の払戻の見込み（今のオッズとの掛け算ではない。単勝は買う馬を選ぶのに使った値、複勝は同じ作りで買い目には使っていない）"
WIN_NOTE = "表の単勝の期待値は、確率 × 確定の払戻の見込み（今のオッズとの掛け算ではない。買う馬を選ぶのに使った値）。複勝の期待値は 3着以内の確率 × 今の複勝オッズの低い方"
#: 買い目の無い判断の「種類」。
SKIP = "見送り"


@dataclass(frozen=True)
class Local4RaceCard:
    """表の画像（``RaceImage``）に描く中身。これまでの地方の通知（``LocalRaceCard``）と同じ列の表で、印は決めた方式のもの。
    走る馬を全頭載せる（印の無い馬は「－」）。推定脚質は、これまでの通知と同じ部品（``RaceStyles``）が読んだものを受け取る。
    単勝と複勝の期待値は、記録に判断と同じ作りの値（``EV_WIN``・``EV_PLACE``）があればそれを出し、買い目の欄に断りを添える（値の無い馬は「-」）。
    無ければ、これまでの表と同じ式（勝つ確率 × 単勝オッズ、3着以内の確率 × 複勝オッズの低い方）。複勝オッズが届いていなければ「-」。"""

    #: 場と R（例 ``大井 9R``）。
    heading: str
    #: レース名。
    name: str
    #: 発走時刻（例 ``15:40 発走``）。
    post: str
    #: 対象と、使ったオッズの発表時刻（例 ``交流重賞・オッズ 15:26 の発表分``）。
    timing: str
    #: 買う時刻のオッズが届いていたか（時点の札の色）。
    race_day: bool
    #: 印の順（◎○▲△☆注消、最後に無印）に並べた全頭。列名は ``今週の予想.forecast_columns``。
    table: pd.DataFrame
    #: 馬番 → 枠番。
    frames: Mapping[int, int]
    #: 馬番 → 騎手名。
    jockeys: Mapping[int, str]
    #: 見出しの札（例 ``推奨度 A``。見送りは ``見送り``）。
    badge: str
    #: 画像の買い目の欄。
    footer: BetFooter
    #: 馬番 → 推定脚質（逃げ・先行・差し・追込）。無い馬は表に「-」と出る。
    styles: Mapping[int, str] = field(default_factory=dict)

    @classmethod
    def from_record(cls, record: Mapping[str, Any], styles: Mapping[int, str] | None = None) -> Local4RaceCard:
        """判断の記録（``Local4Store`` の JSON）から組む。見出しや馬の表の無い記録は ``KeyError``。"""
        head, horses = record[HEAD], pd.DataFrame(record[HORSES])
        found = record.get(ODDS)
        skip = record.get(KIND) == SKIP
        return cls(heading=f"{head['場']} {head['R']}R", name=str(head.get("レース名") or ""), post=f"{head['発走']} 発走",
                   timing=f"{record[TARGET]}・" + (f"オッズ {found['時刻']} の発表分" if found else "オッズなし"), race_day=bool(found),
                   table=cls._table(horses, {int(number): mark for number, mark in (record.get(SHOWN_MARKS) or record[MARKS]).items()},
                                    {int(number): float(low) for number, low in (record.get(PLACE_ODDS) or {}).items()}),
                   frames=dict(zip(horses["horse_no"].astype(int), horses["frame"].astype(int))) if len(horses) else {},
                   jockeys=dict(zip(horses["horse_no"].astype(int), horses["jockey"].astype(str))) if len(horses) else {},
                   badge=SKIP if skip else f"推奨度 {record[GRADE]}", footer=cls._footer(record, skip), styles=dict(styles or {}))

    @staticmethod
    def _table(horses: pd.DataFrame, marks: Mapping[int, str], place: Mapping[int, float]) -> pd.DataFrame:
        """全頭の表。印の順、同じ印の中は 3着以内の確率の高い順。単勝と複勝の期待値は、判断と同じ作りの値の列（``EV_WIN``・``EV_PLACE``）があればそれ。
        無ければ、単勝は 勝つ確率 × 単勝オッズ、複勝は 3着以内の確率 × 複勝オッズの低い方（``place``。これまでの表と同じ式）。オッズが無ければ欠損。"""
        if horses.empty:
            return pd.DataFrame(columns=[HORSE_NO, HORSE_NAME, MARK, WIN_ODDS, PROBABILITY, WIN_VALUE, PLACE_VALUE])
        number = horses["horse_no"].astype(int)
        odds, win, top3 = (pd.to_numeric(horses[name], errors="coerce") for name in ("odds", "p_win", "p_top3"))
        win_value = pd.to_numeric(horses[EV_WIN], errors="coerce") if EV_WIN in horses else win * odds
        place_value = pd.to_numeric(horses[EV_PLACE], errors="coerce") if EV_PLACE in horses else top3 * number.map(dict(place)).astype(float)
        table = pd.DataFrame({HORSE_NO: number, HORSE_NAME: horses["name"].astype(str), MARK: number.map(marks).fillna(NO_MARK), WIN_ODDS: odds,
                              PROBABILITY: top3.fillna(0.0), WIN_VALUE: win_value, PLACE_VALUE: place_value})
        order = table[MARK].map({mark: at for at, mark in enumerate(MARK_ORDER)}).fillna(len(MARK_ORDER))
        return table.assign(_order=order).sort_values(["_order", PROBABILITY], ascending=[True, False], kind="stable").drop(columns="_order").reset_index(drop=True)

    @staticmethod
    def _footer(record: Mapping[str, Any], skip: bool) -> BetFooter:
        """買い目の行・合計・根拠。見送りは「なし」と理由。狙い馬の買い目（``AIMED_LINES``）があれば、決めた方式が見送りでも、買い目の行に出す。"""
        reasons = tuple(str(reason) for reason in record.get(REASONS, ()))
        kind = record.get(RACE_TYPE) or {}
        aimed = tuple(str(line) for line in (record.get(AIMED) or {}).get(TYPE_TEXT, ()))
        reasons = (*(str(kind[name]) for name in (TYPE_TEXT,) if kind.get(name)), *aimed, *(str(kind[name]) for name in (SINGLE_TEXT,) if kind.get(name)), *reasons)
        if record.get(LEFT_OUT):
            reasons += (f"{LEFT_OUT}（買い目から外した）: " + "・".join(f"{int(number)}番" for number in record[LEFT_OUT]),)
        columns = {name for horse in record.get(HORSES, ()) for name in horse}
        if EV_WIN in columns:
            reasons += (BOTH_NOTE if EV_PLACE in columns else WIN_NOTE,)
        aimed_record = record.get(AIMED) or {}
        own_lines = () if skip else tuple(str(line) for line in record.get(LINES) or ())
        aimed_lines = tuple(str(line) for line in aimed_record.get(AIMED_LINES) or ())
        if not own_lines and not aimed_lines:
            return BetFooter(FOOTER_LABEL, notes=reasons)
        bets = (*(record.get(BETS, ()) if own_lines else ()), *(aimed_record.get(BETS) or () if aimed_lines else ()))
        total = sum(int(bet[-1]) for bet in bets)
        return BetFooter(FOOTER_LABEL, (*own_lines, *aimed_lines), f"合計 {len(bets)}点 {total:,}円", reasons)
