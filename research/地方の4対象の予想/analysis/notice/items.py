"""指示された通知の 24 項目が、1つの RaceSheet で埋まっているかを調べる。"""

from __future__ import annotations

from collections.abc import Callable

import decision
from sheet import RaceSheet

#: 当てはまる馬や買い目が無いことがある項目（無いときは、文に「なし」「見送り」と出る）。
MAY_BE_NONE = ("推奨券種", "買い目", "点数", "合計金額", "注意すべき人気馬", "注目する穴馬")


def _marked(column: str) -> Callable[[RaceSheet], bool]:
    """印の付いた馬の全部に、その値があるか。"""
    def filled(sheet: RaceSheet) -> bool:
        values = sheet.horses.loc[sheet.horses["horse_no"].isin(list(sheet.decision.marks)), column]
        return len(values) == len(sheet.decision.marks) and bool(values.notna().all() and (values.astype(str) != "").all())
    return filled


def _bought(sheet: RaceSheet) -> bool:
    return bool(sheet.decision.bets)


ITEMS: dict[str, Callable[[RaceSheet], bool]] = {
    "競馬場": lambda sheet: bool(sheet.venue), "レース番号": lambda sheet: sheet.number > 0, "レース名": lambda sheet: bool(sheet.name), "発走時刻": lambda sheet: bool(sheet.post),
    "分類": lambda sheet: bool(sheet.decision.target), "印": lambda sheet: bool(sheet.decision.marks), "馬番": _marked("horse_no"), "枠番": _marked("frame"), "馬名": _marked("name"), "騎手": _marked("jockey"),
    "人気": _marked("rank"), "オッズ": _marked("odds"), "勝率": _marked("p_win"), "連対率": _marked("p_top2"), "3着以内率": _marked("p_top3"),
    "推奨度": lambda sheet: sheet.decision.confidence in tuple("ABCD") or sheet.decision.kind == decision.SKIP, "荒れやすさ": lambda sheet: sheet.roughness is not None,
    "推奨券種": _bought, "買い目": _bought, "点数": _bought, "合計金額": _bought, "根拠": lambda sheet: bool(sheet.decision.reasons),
    "注意すべき人気馬": lambda sheet: "消" in sheet.decision.marks.values(), "注目する穴馬": lambda sheet: "☆" in sheet.decision.marks.values(),
}


def empty(sheet: RaceSheet) -> list[str]:
    """埋まっていない項目。"""
    return [name for name, filled in ITEMS.items() if not filled(sheet)]
