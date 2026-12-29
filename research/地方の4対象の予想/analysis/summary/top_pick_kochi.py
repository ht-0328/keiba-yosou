"""◎ の選び方の比べのための、高知ファイナルの「馬の表」を、保存済みの研究の表から作る（学習しない・研究の表を作り直さない）。

    PYTHONUTF8=1 OMP_NUM_THREADS=4 .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/summary/top_pick_kochi.py" < /dev/null

列の出どころ（どれも発走 14 分前の発表分。3期間 = 作る・選ぶ・最後）:
- 馬・odds・finish … kochi/data/改善/horses-K14.parquet（k23_periods.py の出力。買う時刻に見えていた馬と、決めた方式の点数 s1〜s3）。
- p_market … 単勝オッズの逆数を、レースの中で足して 1 にしたもの（market.market_columns の mkt、race_view の share と同じ作り）。
- p_mix … 決めた方式の予想（final_fit。市場の確率の対数が出発点）の点数 s1 の、レースの中の softmax（race_view の p1 と同じ）。
  買う時刻のオッズの無いレースは空（そのレースの保存済みの点数は確定オッズで作られているので使わない）。
- p_own … 代替の予想（no_odds.py。市場の列を、材料から見込んだ売れ方に置き換えた同じ作りの予想）の点数 s1 の softmax。
  kochi/data/改善/spare-K14.parquet（全レース）。そのレースのオッズ・人気・票数は使っていない（過去のレースの人気と確定オッズは材料と学習に入っている）。
- win_pay・place_pay … data/payouts.parquet の単勝・複勝（印ごとの成績を作る backtest.mark_rows と同じ元）。
- live_mark … 決めた方式（strategy.decide。予算は推奨度ごと）の印。保存済みの点数から作り直す。
走らなかった馬（返還の馬）は落とし、3つの確率は残った馬の中で足して 1 にし直す。
出力: 印の比べ/horses-高知ファイナル.parquet と、確かめ（標準出力）。
"""

from __future__ import annotations

import sys
from pathlib import Path

ANALYSIS = Path(__file__).resolve().parents[1]
for folder in (ANALYSIS, ANALYSIS / "kochi", Path(__file__).resolve().parent):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import here  # noqa: E402
import backtest  # noqa: E402
import base  # noqa: E402
import common  # noqa: E402
import money  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seen_boards  # noqa: E402
import seen_periods  # noqa: E402
import top_pick  # noqa: E402

MINUTES = base.MAIN_MINUTES
KEYS = ["race_id", "horse_no"]
CHANCES = ("p_market", "p_own", "p_mix")
OUT = base.REPORTS / "印の比べ" / f"horses-{here.TARGET}.parquet"
#: 答え合わせに使う、既にある文書の印ごとの成績（期間 → ファイルと、表の前の見出し）。
DOCUMENTS = {"作る": ("18-成績.md", "## 印ごとの成績: 割安な馬が ◎（選んだ形）（作る"), "選ぶ": ("18-成績.md", "## 印ごとの成績: 割安な馬が ◎（選んだ形）（選ぶ"),
             "最後": ("最後の評価.md", "# 高知ファイナルの最後の評価")}
CHECKED_MARKS = ("◎", "○")


def chance(table: pd.DataFrame, column: str) -> pd.Series:
    """点数の、レースの中の softmax（stage_model.order_from_scores の1着の段と同じ）。"""
    race = table["race_id"]
    weight = np.exp(table[column] - table[column].groupby(race).transform("max"))
    return weight / weight.groupby(race).transform("sum")


def shares(table: pd.DataFrame) -> pd.DataFrame:
    """3つの確率を、レースの中で足して 1 にする（欠けのあるレースは空のまま）。"""
    out = table.copy()
    for name in CHANCES:
        out[name] = out[name] / out[name].groupby(out["race_id"]).transform(lambda part: part.sum(min_count=len(part)))
    return out


def seen() -> pd.DataFrame:
    """買う時刻に見えていた馬と、3つの確率（見えていた馬の中で足して 1）。"""
    rows = seen_periods.horses(MINUTES)[[*KEYS, "race_date", "odds", "finish", "s1"]]
    spare = pd.read_parquet(seen_periods.WORK / f"spare-K{MINUTES}.parquet")[[*KEYS, "s1"]].rename(columns={"s1": "own"})
    table = rows.merge(spare, on=KEYS, how="left", validate="one_to_one")
    table["period"] = [base.period_of(here.TARGET, date) for date in table["race_date"]]
    table["p_market"] = 1.0 / table["odds"]
    table["p_own"] = chance(table, "own")
    # オッズの無いレースの保存済みの点数は、確定オッズで作られたもの。買う時刻には無かったので使わない
    table["p_mix"] = chance(table, "s1").where(table["odds"].notna())
    return shares(table)


def marks() -> pd.DataFrame:
    """決めた方式の印（馬番ごと）。オッズの無いレースは、決めた方式のとおり代替の買い目の印。"""
    rows = [(one.race_id, number, mark) for board in seen_boards.boards(MINUTES).values() for one in backtest.decided(board) for number, mark in one.marks.items()]
    return pd.DataFrame(rows, columns=[*KEYS, "live_mark"])


def paid(book: money.Book, ticket: str, name: str) -> pd.DataFrame:
    """その券種の、当たった馬の 100 円あたりの払戻。"""
    hit = book.payouts[(book.payouts["ticket"] == ticket) & (book.payouts["a"] > 0)]
    return hit.rename(columns={"a": "horse_no", "payout": name})[[*KEYS, name]].astype({"horse_no": "int64"})


def horses() -> pd.DataFrame:
    """馬の表（top_pick.COLUMNS）。1行 = 1レースの、走った1頭。"""
    book = money.Book.read()
    table = seen().merge(marks(), on=KEYS, how="left")
    for ticket, name in (("単勝", "win_pay"), ("複勝", "place_pay")):
        table = table.merge(paid(book, ticket, name), on=KEYS, how="left", validate="one_to_one")
    table = table.fillna({"win_pay": 0.0, "place_pay": 0.0, "live_mark": ""})
    gone = book.refunds.loc[book.refunds["kind"] == "馬", ["race_id", "number"]].rename(columns={"number": "horse_no"}).drop_duplicates().assign(gone=True)
    table = table.merge(gone, on=KEYS, how="left")
    table = shares(table[table["gone"].isna()])
    return table.sort_values(["race_date", "race_id", "horse_no"]).reset_index(drop=True)[list(top_pick.COLUMNS)]


def missing(table: pd.DataFrame) -> pd.DataFrame:
    """期間ごとのレース数・頭数と、欠けのあるレースの数。"""
    race = table.groupby("race_id")
    flags = pd.DataFrame({"period": race["period"].first(), "頭数": race.size(), **{f"{name}の欠け": race[name].apply(lambda part: part.isna().any()) for name in ("odds", *CHANCES)},
                          "着順の無い馬がいる": race["finish"].apply(lambda part: part.isna().any()), "単勝の払戻が無い": race["win_pay"].max() <= 0, "複勝の払戻が無い": race["place_pay"].max() <= 0})
    return flags.assign(レース=1).groupby("period", sort=False).sum()[["レース", "頭数", *[name for name in flags.columns if name not in ("period", "頭数")]]]


def documented(period: str) -> dict[str, list[str]]:
    """既にある文書の、印ごとの成績の表（印 → 頭数・勝率・連対率・3着以内率・単勝の回収率・複勝の回収率…）。"""
    name, heading = DOCUMENTS[period]
    text = (here.OUT / name).read_text(encoding="utf-8")
    lines = text[text.index(heading):].splitlines()
    start = next(at for at, line in enumerate(lines) if line.startswith("| 印 |"))
    rows = {}
    for line in lines[start + 2:]:
        if not line.startswith("|"):
            break
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        rows[cells[0]] = cells[1:]
    return rows


def counted(part: pd.DataFrame) -> list[str]:
    """backtest.mark_table と同じ並びの、頭数・勝率・連対率・3着以内率・単勝と複勝の回収率。"""
    rates = [(part["finish"] <= place).mean() for place in (1, 2, 3)]
    return [f"{len(part):,}", *[common.pct(rate) for rate in rates], common.pct(part["win_pay"].mean() / 100), common.pct(part["place_pay"].mean() / 100)]


def compare(table: pd.DataFrame) -> None:
    """既にある文書の ◎・○ の成績と、この表から数えた値を並べる。"""
    for period in DOCUMENTS:
        written = documented(period)
        for mark in CHECKED_MARKS:
            mine = counted(table[(table["period"] == period) & (table["live_mark"] == mark)])
            print(f"  {period} {mark}: この表 {mine}・文書 {written[mark][:len(mine)]}・{'同じ' if mine == written[mark][:len(mine)] else '違う'}")


def check(table: pd.DataFrame) -> None:
    """確かめを標準出力に出す。"""
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.unicode.east_asian_width", True)
    print("1. 期間ごとのレース数・頭数と、欠けのあるレースの数")
    print(missing(table).to_string())
    whole = seen_periods.races()
    lost = whole[~whole["race_id"].isin(set(table["race_id"]))]
    print(f"   対象の全レース（中止も入る）: {whole.groupby('period', sort=False).size().to_dict()}・馬の表に無いレース（期間, データ区分 → 数。9 = 中止）: {lost.groupby(['period', 'stage']).size().to_dict()}")
    gone = money.Book.read().refunds.query("kind == '馬'").rename(columns={"number": "horse_no"})
    print(f"   着順の無い馬 {int(table['finish'].isna().sum())} 頭・そのうち返還の馬（走らなかった馬） {len(table[table['finish'].isna()].merge(gone, on=KEYS))} 頭")
    print("2. レースごとの確率の合計と 1 のずれの最大（欠けのあるレースを除く）")
    sums = table.groupby("race_id")[list(CHANCES)].sum(min_count=1)
    print("  ", {name: float((sums[name] - 1).abs().max()) for name in CHANCES})
    print("3. 既にある文書（kochi/18-成績.md・最後の評価.md）の印ごとの成績との突き合わせ（頭数・勝率・連対率・3着以内率・単勝の回収率・複勝の回収率）")
    compare(table)
    print("4. 勝ち馬が1頭のレース・単勝の払戻のあるレースの割合")
    race = table.groupby("race_id")
    winners, pays = race["finish"].apply(lambda part: int((part == 1).sum())), race["win_pay"].max() > 0
    period = race["period"].first()
    print(pd.DataFrame({"勝ち馬が1頭": winners == 1, "勝ち馬が2頭以上": winners > 1, "勝ち馬なし": winners == 0, "単勝の払戻あり": pays}).groupby(period, sort=False).mean().to_string())
    odd = table[(table["finish"] == 1) != (table["win_pay"] > 0)]
    print(f"   1着と単勝の払戻が食い違う馬: {len(odd)} 頭")


def main() -> None:
    table = horses()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(OUT, index=False)
    print(f"書きました: {OUT}（{len(table):,} 頭・{table['race_id'].nunique():,} レース）")
    check(table)


if __name__ == "__main__":
    main()
