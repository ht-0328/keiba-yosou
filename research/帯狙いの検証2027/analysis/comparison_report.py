"""買い方の比べの表を作る: 線を決める期間で線を決め、1日の上限を当て、年ごと・期間ごとの成績を並べる（docs/01 の 6〜8）。"""

from __future__ import annotations

import pandas as pd

from .candidate_builder import BLEND, MARKET, MODEL, NOW, NOW_WIDE, OLD_FLAT, OLD_OBI, SECOND, efficiency_key
from .day_budget import within_day_budget
from .obi_rules import CHECK_YEARS, DESIGN_YEARS, RACES_PER_DAY, VALUE_FLOORS
from .result_summary import ResultSummary

#: 表に出す買い方の順と、その説明。
_LABELS = {
    NOW: "現（今の通知の ◎ の買い目の形）",
    NOW_WIDE: "注（☆・注 を2着にも）",
    OLD_FLAT: "律（既存の帯狙い・一律 100円×100点）",
    OLD_OBI: "甲（既存の帯狙い・全部帯）",
    MARKET: "市（帯の効率・市場の確率。合と同じレース）",
    MODEL: "予（帯の効率・予想の確率）",
    BLEND: "合（帯の効率・合わせた確率）",
    SECOND: "合2（結果を見てから足した案。合わせた確率の期待値 1.2 以上・1,000倍未満）",
}


class ComparisonReport:
    """``races`` はレース単位の表（添字 rid。列 ``date``・``year``・``race_no``・``venue``）。"""

    def __init__(self, races: pd.DataFrame) -> None:
        self._races = races
        self._summary = ResultSummary()

    def write(self, candidates: pd.DataFrame) -> tuple[str, pd.DataFrame]:
        frame = candidates.join(self._races[["date", "year", "race_no", "venue"]], on="rid")
        design = frame[frame["year"].isin(DESIGN_YEARS)]
        lines, bought, notes = {}, {}, []
        for source in (MODEL, BLEND):
            floor, line, table = self._decide(design, source)
            lines[source] = (floor, line)
            notes.append(table)
            chosen = frame[(frame["key"] == efficiency_key(source, floor)) & (frame["chance"] >= line)]
            bought[source] = within_day_budget(chosen)
        second = design[design["key"] == SECOND]
        second_line = self._line(second, design["date"].nunique())
        notes.append(f"### {_LABELS[SECOND]} の線\n\n買うレースの線（1レースの帯の確率）: {second_line:.5f}（線を決める期間で1開催日あたり {RACES_PER_DAY:g} レース）\n")
        bought[SECOND] = within_day_budget(frame[(frame["key"] == SECOND) & (frame["chance"] >= second_line)])
        market = frame[(frame["key"] == efficiency_key(MARKET, 0.0)) & frame["rid"].isin(bought[BLEND]["rid"])]
        bought[MARKET] = within_day_budget(market)
        for key in (NOW, NOW_WIDE, OLD_FLAT, OLD_OBI):
            bought[key] = within_day_budget(frame[frame["key"] == key])
        every = pd.concat([part.assign(strategy=key) for key, part in bought.items()], ignore_index=True)
        return self._text(every, lines, notes), every

    def _decide(self, design: pd.DataFrame, source: str) -> tuple[float, float, str]:
        """期待値の下限ごとに、1開催日あたり ``RACES_PER_DAY`` レースを買う線を置き、線を決める期間の回収率がいちばん高い下限を選ぶ。"""
        days = design["date"].nunique()
        rows = []
        for floor in VALUE_FLOORS:
            part = design[design["key"] == efficiency_key(source, floor)]
            line = self._line(part, days)
            got = within_day_budget(part[part["chance"] >= line])
            rows.append({"期待値の下限": floor, "買うレースの線（1レースの帯の確率）": round(line, 5), **self._summary.row(got, part["rid"].nunique(), design["year"].nunique())})
        table = pd.DataFrame(rows)
        best = table.loc[table["回収率"].idxmax()]
        text = f"### {_LABELS[source]} の線（線を決める期間 {design['year'].min()}〜{design['year'].max()}年）\n\n{table.to_markdown(index=False)}\n\n選んだ下限: {best['期待値の下限']:g}\n"
        return float(best["期待値の下限"]), float(best["買うレースの線（1レースの帯の確率）"]), text

    @staticmethod
    def _line(part: pd.DataFrame, days: int) -> float:
        """1開催日あたり ``RACES_PER_DAY`` レースを買うことになる、1レースの帯の確率の線。"""
        ranked = part["chance"].sort_values(ascending=False)
        return float(ranked.iloc[min(int(days * RACES_PER_DAY), len(ranked)) - 1])

    def _text(self, every: pd.DataFrame, lines: dict[str, tuple[float, float]], notes: list[str]) -> str:
        parts = ["# 買い方の比べ（1レース 1万円・1日 2万円まで。確定オッズ）", "",
                 "JV-Data 由来の値を含むため Git の対象外。印・人気・オッズは確定のもので、発走前に見える値ではない（docs/01 の 3）。", "",
                 "## 線の決め方", "", *notes]
        for title, years in (("線を決める期間", DESIGN_YEARS), ("固定して評価する期間", CHECK_YEARS)):
            inside = every[every["year"].isin(years)]
            span = sorted(set(inside["year"]))
            if not span:
                continue
            parts += [f"## {title}（{span[0]}〜{span[-1]}年）の合計", "", self._period(inside, span).to_markdown(index=False), ""]
        parts += ["## 年ごと", "", self._yearly(every).to_markdown(index=False), ""]
        return "\n".join(parts)

    def _period(self, inside: pd.DataFrame, span: list[int]) -> pd.DataFrame:
        target = int(self._races["year"].isin(span).sum())
        rows = [{"買い方": _LABELS[key], **self._summary.row(inside[inside["strategy"] == key], target, len(span))} for key in _LABELS]
        return pd.DataFrame(rows)

    def _yearly(self, every: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for key in _LABELS:
            for year, part in every[every["strategy"] == key].groupby("year"):
                row = self._summary.row(part, int((self._races["year"] == year).sum()), 1)
                rows.append({"買い方": key, "年": year, **{name: row[name] for name in (
                    "対象のレース", "買ったレース", "帯の回数", "うち100円の帯", "うち複数口の帯", "帯の回数の見込み（合わせた確率）", "投資", "払戻", "回収率",
                    "最大の連敗", "いちばん深い落ち込み", "いちばん大きい払戻", "いちばん大きい払戻を除いた収支")}})
        return pd.DataFrame(rows)
