"""締め切りの見立ての期待値と、それで選ぶ「単勝の狙い馬」（南関東・高知ファイナル・交流重賞）。

締め切りの見立ての期待値 = 予想の勝つ確率 × 買う時刻の単勝オッズ × exp(締め切りまでのオッズの動きの予想)。
買う時刻のオッズは、締め切りまでに動く（売れる馬は下がる）。動いたあとのオッズで見ても割に合う馬だけを残すための値。
- 南関東 … 予想の勝つ確率は盤の p_close（south/board.py。先生を、締め切りの見立てのオッズに当てたもの）、オッズの動きの予想は盤の drift_all（south/moves.py）。
- 高知ファイナル … 予想の勝つ確率は全場で学んだ先生、オッズの動きの予想は高知ファイナルのレースだけで学んだもの（live/aimed_value.py。確かめは single/）。
- 交流重賞 … 予想の勝つ確率は全場で学んだ先生と南関東で学んだ先生の平均、オッズの動きの予想は交流重賞のレースだけで学んだもの（同じ live/aimed_value.py）。

単勝の狙い馬 = 対象ごとの決まり（``RULES``。競馬場だけの決まりは ``VENUE_RULES``）を満たす馬のうち、選ぶ値がレースの中でいちばん高い馬。いないレースが多い。
- 南関東（川崎・浦和・船橋）… 値が ``LINE`` 以上・予想の勝つ確率が ``CHANCE_MIN`` 以上・オッズが下がらない見込み（動きの予想が ``STAY`` 以上）の馬だけ。固い型のレース（race_kind.py）では選ばない。
  この馬の単勝と複勝を買う（``bets``。決めた方式の買い目とは別の買い目として、通知に足す）。
- 南関東の大井 … 選ぶ値は、今のオッズの期待値（予想の勝つ確率 × 買う時刻の単勝オッズ。オッズの動きの予想を掛けない）。
  これが ``OI_LINE`` 以上・予想の勝つ確率が ``OI_CHANCE_MIN`` 以上・オッズが大きくは下がらない見込み（動きの予想が ``OI_STAY`` 以上）の馬だけ。固い型のレースでも選ぶ。
  買う券種は同じ（単勝と複勝）。大井では、締め切りまでにオッズが上がる見込みを当てにした馬が勝てず、今のオッズのままで割に合う馬が勝っていたため（確かめは single/s07_oi.py）。
- 高知ファイナル … 値が 1.0 以上・予想の勝つ確率が 3% 以上・オッズが下がらない見込み（動きの予想が 0 以上）の馬だけ。
- 交流重賞 … 値が 1.0 以上・予想の勝つ確率が 10% 以上の馬だけ。
線と選び方の確かめは single/（数字は reports/ の 単勝の探索/）。通知（outlook_marks.py）と、その確かめ（summary/・single/）で、同じこの部品を使う。
南関東の決まりの確かめは single/s06_aimed_bets.py（条件の1つずつの効き目と、単勝・複勝の成績）、大井の決まりの確かめは single/s07_oi.py。「値が 1.3 以上・確率 1% 以上」だけの形の確かめは single/s05_report.py。
"""

from __future__ import annotations

from collections.abc import Collection

import numpy as np
import pandas as pd

import base
import race_kind
from aim_rule import AimRule

#: 馬の表の列の名前。
COLUMN = "ev_close"
#: 単勝の狙い馬にする線（締め切りの見立ての期待値がこれ以上）。
LINE = 1.3
#: 予想の勝つ確率がこれより低い馬は選ばない。
CHANCE_MIN = 0.03
#: オッズの動きの予想（対数）がこれより低い馬（締め切りまでにオッズが下がる見込みの馬）は選ばない。
STAY = 0.0
#: 大井だけの決まりの値（線・確率の下限・オッズの動きの予想の下限）。
OI_LINE, OI_CHANCE_MIN, OI_STAY = 1.2, 0.01, -0.1
#: 大井の競馬場の番号（race_id の 9〜10 文字目）と名前。
OI_CODE, OI = "44", "大井"
#: 狙い馬で買う券種と、1点の額。
TICKETS = ("単勝", "複勝")
STAKE = 100
#: 固い型かを決める、馬の表の勝つ確率の列（通知の表の列。race_kind.py が型を決めるのと同じ列）。
KIND_CHANCE = "p_win"
#: オッズの動きの予想（対数）を、この幅に収めてから使う（外れた予想で値が跳ねないように）。
CLIP = 1.5
#: 通知に出す言い方。
NAME = "締め切りの見立ての期待値で選んだ馬"
MEANS = "締め切りまでにオッズが動いたあとでも割に合う見込みの馬。"
OI_MEANS = "今のオッズのままで割に合う見込みの馬。"
#: 条件の無い決まり（研究の表に、全部の馬の値を入れるときに使う。選ぶ条件は、数える側が付ける）。
ANY = AimRule(0.0, 0.0, "")
#: 対象ごとの決まり。無い対象には、単勝の狙い馬が無い。
RULES = {
    base.SOUTH: AimRule(LINE, CHANCE_MIN, f"{MEANS}固い型でないレースで、締め切りの見立ての期待値が {LINE:g} 以上・予想の勝つ見込みが {CHANCE_MIN:.0%} 以上・オッズが下がらない見込みの馬のうち、いちばん高い",
                        stay=STAY, open_only=True, tickets=TICKETS),
    base.KOCHI_FINAL: AimRule(1.0, 0.03, f"{MEANS}締め切りの見立ての期待値が 1 以上・予想の勝つ見込みが 3% 以上・オッズが下がらない見込みの馬のうち、いちばん高い", stay=0.0, teacher="all"),
    base.GRADED: AimRule(1.0, 0.10, f"{MEANS}締め切りの見立ての期待値が 1 以上・予想の勝つ見込みが 10% 以上の馬のうち、いちばん高い"),
}
#: 競馬場だけの決まり（対象・競馬場の番号 → 決まり）。その競馬場のレースには、対象の決まり（``RULES``）の代わりにこれを使う。
VENUE_RULES = {
    (base.SOUTH, OI_CODE): AimRule(OI_LINE, OI_CHANCE_MIN, f"{OI_MEANS}{OI}では、今のオッズの期待値が {OI_LINE:g} 以上・予想の勝つ見込みが {OI_CHANCE_MIN:.0%} 以上・"
                                   "オッズが大きくは下がらない見込みの馬のうち、いちばん高い", stay=OI_STAY, tickets=TICKETS, now=True, place=OI),
}


def venue_of(race_id: str) -> str:
    """レースの競馬場の番号（race_id の 9〜10 文字目）。"""
    return str(race_id)[8:10]


def rule_of(target: str, race_id: str = "") -> AimRule | None:
    """そのレースの決まり。競馬場だけの決まりがあればそれ、無ければ対象の決まり。決まりの無い対象は None。"""
    return VENUE_RULES.get((target, venue_of(race_id)), RULES.get(target))


def rules_of(target: str) -> dict[str, AimRule]:
    """その対象の決まりの全部（競馬場の番号 → 決まり。対象の決まりは空の番号）。"""
    own = {"": RULES[target]} if target in RULES else {}
    return own | {code: rule for (name, code), rule in VENUE_RULES.items() if name == target}


def values(chance: pd.Series, odds: pd.Series, drift: pd.Series, rule: AimRule = RULES[base.SOUTH]) -> pd.Series:
    """馬ごとの選ぶ値（締め切りの見立ての期待値。決まりが ``now`` なら今のオッズの期待値）。決まりの確率・動きの条件を満たさない馬と、材料の欠けた馬は空（NaN）。線は見ない（``picks`` が見る）。"""
    found = chance.astype(float) * odds.astype(float)
    if not rule.now:
        found = found * np.exp(drift.astype(float).clip(-CLIP, CLIP))
    able = chance.astype(float) >= rule.chance_min
    if rule.stay is not None:
        able &= drift.astype(float) >= rule.stay
    return found.where(able)


def picks(table: pd.DataFrame, line: float = LINE) -> pd.Series:
    """レースごとの単勝の狙い馬（race_id → 馬番）。いないレースは入らない。``table`` は race_id・horse_no・``COLUMN`` の列を持つ馬の表。

    同じ値なら馬番の小さい馬。
    """
    able = table[table[COLUMN] >= line]
    ordered = able.sort_values(["race_id", COLUMN, "horse_no"], ascending=[True, False, True], kind="stable")
    return ordered.drop_duplicates("race_id").set_index("race_id")["horse_no"].astype(int)


def closed(horses: pd.DataFrame, rule: AimRule) -> bool:
    """このレースでは狙い馬を選ばないか。固い型では選ばない決まりのとき、固い型のレースと、勝つ確率が無くて型を決められないレース。"""
    return rule.open_only and (KIND_CHANCE not in horses or race_kind.firm(horses[KIND_CHANCE]) is not False)


def pick(horses: pd.DataFrame, target: str, race_id: str = "") -> int | None:
    """1レースの単勝の狙い馬の馬番。決まりの無い対象か、``horses`` に列 ``COLUMN`` が無いか（値を作れなかったとき）、選ばないレースか、線を超える馬がいなければ None。

    ``race_id`` は、競馬場だけの決まりを当てるために渡す（``horses`` の列 ``COLUMN`` も、同じ決まりで作った値であること）。
    """
    rule = rule_of(target, race_id)
    if rule is None or COLUMN not in horses or horses.empty or closed(horses, rule):
        return None
    found = picks(horses.assign(race_id=""), rule.line)
    return int(found.iloc[0]) if len(found) else None


def bets(horses: pd.DataFrame, target: str, sold: Collection[str], race_id: str = "") -> list[tuple[str, int, int, int, int]]:
    """狙い馬の買い目（券種・馬番・0・0・額。decision.py の買い目と同じ形）。狙い馬がいないか、買う券種の無い対象なら空。発売の無い券種は入れない。"""
    aimed = pick(horses, target, race_id)
    if aimed is None:
        return []
    return [(ticket, aimed, 0, 0, STAKE) for ticket in rule_of(target, race_id).tickets if ticket in sold]
