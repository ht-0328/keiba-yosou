"""印を付けた過去のレースから、いつも同じ形の成績の表を作る。"""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd

from yosou.favorites_out_of_top3.dataset import FavoriteBand
from yosou.shared.win_value import HIGH, LINE, WIN_VALUE_BANDS

from 共通.bootstrap_interval import BootstrapInterval
from 共通.perf import PERF_COLUMNS, STAKE_YEN, percent
from 共通.render import Table

from 今週の予想.forecast_columns import MARK, WIN_VALUE_BAND
from 今週の予想.mark_rule import NO_MARK, NOTE_MARK, OUT_MARK, TOP_MARK, VALUE_MARK

from 印の成績.perf_rows import perf_row_of
from 印の成績.popularity_baseline import RATE_NAMES, PopularityBaseline
from 印の成績.race_filters import TOP_FILTERS

#: 印ごとの表に並べる印（今週の予想の印の並び）。
MARKS: tuple[str, ...] = (TOP_MARK, "○", "▲", "△", VALUE_MARK, NOTE_MARK, OUT_MARK, NO_MARK)
#: 上位3つの印と、比べる人気（◎○▲ ↔ 1〜3番人気）。
TOP_MARKS: tuple[str, ...] = (TOP_MARK, "○", "▲")
TOP_POPULARITIES: tuple[int, ...] = (1, 2, 3)
#: 基準の行の名前。
BASELINE_LABEL = "└ 同じ人気の馬全体"
#: 印ごとの表の見出し（印・1レースの頭数のあとに、成績7つ）。
MARK_HEADERS: tuple[str, ...] = ("印", "1レースの頭数", *PERF_COLUMNS)
#: ◎ の期待値の帯ごとの行の名前。
ALL_TOP_LABEL = "◎ 全体"


def _band_label(band: str) -> str:
    return f"◎（期待値 {band}）"


def _line_text(line: float | None) -> str:
    return "—" if line is None or pd.isna(line) else f"{line * 100:.0f}ポイント"


def _fold_lines_text(lines: dict[str, dict[str, float]], fold: str, band: str) -> str:
    """印の区切り（例 2023年）に入る、人気馬の予想の区切り（同じ名前か、2023年前半・2023年後半）の線を順に並べる。"""
    texts = [_line_text(lines[name].get(band)) for name in sorted(lines) if name.startswith(fold)]
    shown = [text for text in texts if text != "—"]
    return "・".join(texts) if shown else "—"


def _top_at(band: str) -> Callable[[pd.DataFrame], pd.Series]:
    return lambda m: (m[MARK] == TOP_MARK) & (m[WIN_VALUE_BAND] == band)


#: 年ごとの表で見る印（◎ は1番人気かどうかと、期待値 1.00 以上かでも分ける）。
_YEARLY: tuple[tuple[str, Callable[[pd.DataFrame], pd.Series]], ...] = (
    ("◎（1番人気）", lambda m: (m[MARK] == TOP_MARK) & (m["popularity"] == 1)),
    ("◎（1番人気以外）", lambda m: (m[MARK] == TOP_MARK) & (m["popularity"] != 1)),
    (_band_label(HIGH), _top_at(HIGH)),
    *((mark, (lambda mark: lambda m: m[MARK] == mark)(mark)) for mark in MARKS[1:]),
)


class MarkReport:
    """印を付けた表（``BacktestMarker.mark`` の戻り値）から、次の6つの表を作る。

    1. 印ごとの成績（成績7つ）と、同じ人気の馬全体の成績（``PopularityBaseline``）。◎ は1番人気かどうか・期待値の帯でも分け、消（危険な人気馬）は1番人気かどうかの内訳も出す。
    2. ◎○▲ の3頭のうち3着以内に来た頭数の割合と、1〜3番人気の3頭の同じ割合。
    3. ◎○▲ のうち2頭とも3着以内に来た割合（組ごと）と、1〜3番人気の同じ組。
    4. 年ごとの印の成績。
    5. 区切りごとのレース数と、危険な人気馬の線と、◎の期待値 1.00 以上のレース数。
    6. ◎ の単勝の期待値の帯（1.00 以上・未満）ごとの単勝の成績（レース数・1開催日あたり・成績・単勝回収率の 90% の幅。設計書「近走と適性から3着以内を予想」の 16 の 6 の採用の基準を見る表）。
       「1.00 以上」の内訳として、絞り込み（2モデル一致・3連単の支持あり。``TOP_FILTERS``）ごとの行も出す（研究「回収率100超の施策」の施策 2・1-A）。
    ``conditions`` は表の注に書く条件（予測のファイル・期間 など）。
    """

    def tables(self, marked: pd.DataFrame, conditions: str, lines: dict[str, dict[str, float]] | None = None) -> list[Table]:
        races = marked["race_id"].nunique()
        not_favorite_top = ((marked[MARK] == TOP_MARK) & (marked["popularity"] != 1)).sum() / races
        same_three = marked[marked[MARK].isin(TOP_MARKS)].groupby("race_id")["popularity"].apply(
            lambda values: set(values) == set(TOP_POPULARITIES)).mean()
        summary = (f"{conditions} レース数 {races:,}。◎が1番人気以外だったレース {percent(not_favorite_top)}。"
                   f"◎○▲が1〜3番人気と同じ3頭だったレース {percent(same_three)}。")
        return [self._marks(marked, races, summary), self._top_counts(marked), self._top_pairs(marked),
                self._yearly(marked), self._folds(marked, lines or {}), self._bands(marked)]

    def _marks(self, marked: pd.DataFrame, races: int, summary: str) -> Table:
        baseline = PopularityBaseline(marked)
        rows: list[list[str]] = []

        def add(label: str, chosen: pd.DataFrame, with_baseline: bool = True) -> None:
            if chosen.empty:
                rows.append([label, "0", "0", "0-0-0-0", *["—"] * len(RATE_NAMES)])
                return
            rows.append([label, f"{len(chosen) / races:.2f}", *perf_row_of(chosen).cells()])
            if with_baseline:
                rates = baseline.rates(chosen)
                rows.append([BASELINE_LABEL, "", "", "", *(percent(rates[name]) for name in RATE_NAMES)])

        for mark in MARKS:
            add(mark, marked[marked[MARK] == mark])
        favorite = marked["popularity"] == 1
        add("◎（1番人気）", marked[(marked[MARK] == TOP_MARK) & favorite])
        add("◎（1番人気以外）", marked[(marked[MARK] == TOP_MARK) & ~favorite])
        for band in WIN_VALUE_BANDS:
            add(_band_label(band), marked[_top_at(band)(marked)])
        add("消のうち 1番人気", marked[(marked[MARK] == OUT_MARK) & favorite])
        add("消のうち 2〜5番人気", marked[(marked[MARK] == OUT_MARK) & ~favorite])
        add("1番人気 全体", marked[favorite], with_baseline=False)
        add("全頭", marked, with_baseline=False)
        note = (summary + " ◎は、1着の予想があれば単勝 30倍以下の馬の中で単勝の期待値（1着になる確率 × 確定の単勝オッズ）が1位の馬、無ければ3着以内の確率が1位の馬。"
                f"◎（期待値 {HIGH}）は、◎の単勝の期待値が線（{LINE:.2f}）以上のレース（表6）。"
                f" 「{BASELINE_LABEL}」は、印の馬と同じ人気の馬全体の成績を、印の馬の人気の内訳で重み付けして平均したもの"
                "（人気どおりに同じ頭数を買った場合）。回収率は確定オッズの払戻で数えた。競走中止など着順の付かない馬は着外に数える。")
        return Table(list(MARK_HEADERS), rows, title="1. 印ごとの成績", note=note)

    def _top_counts(self, marked: pd.DataFrame) -> Table:
        races = marked["race_id"].unique()
        headers = ["3頭", "0頭", "1頭", "2頭", "3頭すべて", "2頭以上", "1頭以上"]

        def row(label: str, chosen: pd.DataFrame) -> list[str]:
            counts = (chosen["finish"] <= 3).groupby(chosen["race_id"]).sum().reindex(races, fill_value=0)
            share = counts.value_counts(normalize=True).reindex([0, 1, 2, 3], fill_value=0.0)
            return [label, *(percent(share[n]) for n in (0, 1, 2, 3)), percent(share[2] + share[3]), percent(1 - share[0])]

        rows = [row("◎○▲", marked[marked[MARK].isin(TOP_MARKS)]),
                row("1〜3番人気", marked[marked["popularity"].isin(TOP_POPULARITIES)])]
        return Table(headers, rows, title="2. ◎○▲の3頭のうち3着以内に来た頭数（レースの割合）",
                     note="1〜3番人気の行は、同じレースの1〜3番人気の3頭で同じように数えたもの（比べる基準）。")

    def _top_pairs(self, marked: pd.DataFrame) -> Table:
        marks = self._top3_by(marked[marked[MARK].isin(TOP_MARKS)], MARK)
        popularities = self._top3_by(marked[marked["popularity"].isin(TOP_POPULARITIES)], "popularity")
        pairs = (((TOP_MARK, "○"), (1, 2)), ((TOP_MARK, "▲"), (1, 3)), (("○", "▲"), (2, 3)))
        rows = [[f"{a}と{b}", percent(_both(marks, a, b)), f"{x}と{y}番人気", percent(_both(popularities, x, y))]
                for (a, b), (x, y) in pairs]
        return Table(["印の組", "2頭とも3着以内", "人気の組", "2頭とも3着以内（人気）"], rows,
                     title="3. 2頭とも3着以内に来たレースの割合")

    def _yearly(self, marked: pd.DataFrame) -> Table:
        years = marked["race_date"].astype(str).str[:4]
        rows = []
        for label, pick in _YEARLY:
            chosen = marked[pick(marked)]
            for year, group in chosen.groupby(years[chosen.index]):
                rows.append([label, year, *perf_row_of(group).cells()])
        return Table(["印", "年", *PERF_COLUMNS], rows, title="4. 年ごとの印の成績")

    def _folds(self, marked: pd.DataFrame, lines: dict[str, dict[str, float]]) -> Table:
        rows = []
        for fold, group in marked.groupby("fold", sort=True):
            rows.append([fold, f"{group['race_id'].nunique():,}", f"{int(group['is_danger'].sum()):,}",
                         *(_fold_lines_text(lines, fold, band.label) for band in FavoriteBand),
                         f"{(group[_top_at(HIGH)(group)])['race_id'].nunique():,}"])
        return Table(["区切り", "レース数", "危険な人気馬（消）", *(f"{band.label}の線" for band in FavoriteBand), f"◎の期待値 {HIGH}のレース"], rows,
                     title="5. 区切りごとのレース数と危険の線",
                     note="危険の線は、人気馬の予想の区切りごとに、その区切りの検証期間で決め直した値（テスト期間の結果は使っていない）。"
                          "人気馬の予想の区切りが半年ごとのときは、前半・後半の順に並べる。"
                          f"◎の期待値 {HIGH}のレースは、◎の単勝の期待値が線以上のレース。")

    def _bands(self, marked: pd.DataFrame) -> Table:
        days = marked["race_date"].nunique()
        baseline = PopularityBaseline(marked)
        tops = marked[marked[MARK] == TOP_MARK]
        headers = ["◎の期待値", "レース数", "1開催日あたり", "着別度数", "勝率", "単勝回収率", "単勝回収率の90%の幅", "同じ人気の馬全体の単勝回収率",
                   "複勝回収率"]
        rows = []
        picks = [(band, tops[tops[WIN_VALUE_BAND] == band]) for band in WIN_VALUE_BANDS] + [(ALL_TOP_LABEL, tops)]
        picks += [(f"{HIGH}（{top_filter.label.split('・', 1)[1]}）", tops[top_filter.select(tops)]) for top_filter in TOP_FILTERS]
        for label, chosen in picks:
            if chosen.empty:
                rows.append([label, "0", "0.00", "0-0-0-0", "—", "—", "—", "—", "—"])
                continue
            rates = perf_row_of(chosen).rates()
            low, high = BootstrapInterval().of(chosen["race_date"], pd.Series(float(STAKE_YEN), index=chosen.index),
                                               chosen["win_payout"].astype(float))
            rows.append([label, f"{len(chosen):,}", f"{len(chosen) / days:.2f}", perf_row_of(chosen).counts(), percent(rates["勝率"]),
                         percent(rates["単勝回収率"]), f"{percent(low)}〜{percent(high)}", percent(baseline.rates(chosen)["単勝回収率"]),
                         percent(rates["複勝回収率"])])
        return Table(headers, rows, title="6. ◎の単勝の期待値の帯ごとの単勝の成績",
                     note=f"開催日 {days:,}日。帯は、◎の単勝の期待値が線（{LINE:.2f}）以上か未満か。"
                          f"90% の幅は、開催日を単位にしたブートストラップ。採用の基準は、「{HIGH}」の単勝回収率と幅の下の端が"
                          "どちらも 100% を超えること（設計書「近走と適性から3着以内を予想」の 16 の 6）。"
                          f"「{HIGH}（2モデル一致）」は、◎ の単勝の期待値が LightGBM と CatBoost のそれぞれの確率でも 1.00 以上のレース、"
                          f"「{HIGH}（3連単の支持あり）」は、◎ の 3連単から見た勝率が単勝から見た勝率以上（比 1.0 以上）のレース"
                          "（研究「回収率100超の施策」の施策 2・1-A。同じ採用の基準で見る）。確定オッズでの検証なので、実際に買うときより良く出る。")

    def _top3_by(self, rows: pd.DataFrame, key: str) -> pd.DataFrame:
        """レース × （印か人気）→ 3着以内に来たか。"""
        return rows.assign(top3=rows["finish"] <= 3).pivot_table(index="race_id", columns=key, values="top3", aggfunc="first")


def _both(table: pd.DataFrame, a, b) -> float:
    """2頭とも3着以内に来たレースの割合。どちらかがいないレースは来なかったとみなす。"""
    if a not in table.columns or b not in table.columns:
        return 0.0
    return float((table[a].fillna(False).astype(bool) & table[b].fillna(False).astype(bool)).mean())
