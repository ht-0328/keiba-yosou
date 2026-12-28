"""古いオッズで決めたときの成績（a11・a15・a17〜a19・a21・a22 が作った CSV）を、読む形の 結果.md にする。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/a20_old_report.py"

- 数えることはしない（並べるだけ）。K14 の買い目が保存済みと同じかと、数えたときの共有の表の更新時刻だけは、ここで確かめて書く。
- 結論の文章は audit/古いオッズ/結論.md（手で書く。無ければ空き）を先頭に入れる。
出力は audit/古いオッズ/結果.md。
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]

import a11_old_sections as sections  # noqa: E402
import a19_old_tables as tables  # noqa: E402
import a22_arrivals_now as arrivals  # noqa: E402
import base  # noqa: E402
import common  # noqa: E402
import old_bets  # noqa: E402
import old_odds  # noqa: E402
import old_scores as scores  # noqa: E402
import opened  # noqa: E402
import pandas as pd  # noqa: E402
import write_guard  # noqa: E402

NAMES = {"K14": "14 分前（今の表と同じ）", "K17": "17 分前", "K20": "20 分前", "K22": "22 分前", "5分おき0-K17": "5分おき（分が5の倍数の発表）・17 分前", "5分おき4-K17": "5分おき（今の並び）・17 分前",
         "5分おき4-K16": "5分おき（今の並び）・16 分前", "K12": "参考: 12 分前（届かない）", "K10": "参考: 10 分前（届かない）", tables.NOW: "**今の届き方の見込み**"}
AGAIN = {old_odds.again(version): f"{version.minutes} 分前・その時刻で学び直す" for version in old_odds.RELEARNED}
ALWAYS = (base.GRADED, base.KOCHI_FINAL)          # 全レースで買い目を出す対象
SHARED = ("races.parquet", "entries.parquet", "payouts.parquet", "refunds.parquet", "sold.parquet", "raw-0B41.parquet", "raw-0B41-最後.parquet", "final-単勝.parquet")
PERIODS = ("作る", "選ぶ", "最後")
POWER = "単勝の対数尤度"
SPREAD = ("K10", "K12", "K14", "K17", "K20", "K22", "5分おき4-K17", "5分おき4-K16")          # 5分おき（分が5の倍数）は 20 分前とほぼ同じ断面なので入れない


def count(value: float) -> str:
    return f"{value:,.0f}"


def points(value: float, digits: int = 0) -> str:
    """回収率の差（ポイント）。"""
    return "－" if value != value else f"{value * 100:+.{digits}f}"


def width(row: pd.Series) -> str:
    return f"{common.pct(row['下'], 0)}〜{common.pct(row['上'], 0)}"


def gap(row: pd.Series) -> str:
    return f"{points(row['差'], 1)}（{points(row['差の下'])}〜{points(row['差の上'])}）"


def changed(row: pd.Series) -> str:
    """買い目が 14 分前と変わったレースと、その中の当たり。混ぜた見込みと 14 分前には無い。"""
    total, before, after = (row[name] for name in tables.CHANGED)
    return "－" if not total > 0 else f"{count(total)}（{count(before)} → {count(after)}）"


def score_table(rows: pd.DataFrame, always: bool) -> str:
    """1つの対象の、期間 × 版の表。"""
    head = ["期間", "断面", "対象", *(["買い目を出した", "うち代替"] if always else ["買った", "購入率"]), "点数", "的中率", "回収率", "95%の幅", "14 分前との差（95%の幅）", "続いて出る差", "上位5件を除く", "純利益", "買い目が変わったレース（その中の当たり: 14 分前 → この版）"]
    body = []
    for _, row in rows.iterrows():
        shown = [f"{count(row['買い目を出したレース'])}（{common.pct(row['買い目提示率'])}）", count(row["代替"])] if always else [count(row["買ったレース"]), common.pct(row["購入率"])]
        body.append([row["期間"], {**NAMES, **AGAIN}[row["版"]], count(row["対象レース"]), *shown, count(row["点数"]), common.pct(row["的中率"]), f"**{common.pct(row['回収率'])}**", width(row), *(["－", "－"] if row["版"] == tables.BASIS else [gap(row), points(row["続いて出る差"], 1)]), common.pct(row["上位5件を除く"]),
                     f"{row['純利益']:+,.0f}", changed(row)])
    return common.table(head, body)


def short_table(found: pd.DataFrame) -> str:
    """対象ごとの、14 分前と今の届き方の見込みを並べた表。"""
    body = []
    for (target, span), part in found.groupby(["対象", "期間"], sort=False):
        by = part.set_index("版")
        now, basis = by.loc[tables.NOW], by.loc[tables.BASIS]
        body.append([target, span, common.pct(basis["回収率"]), *[common.pct(by.loc[name, "回収率"]) for name in ("K17", "K20", "K22")], f"**{common.pct(now['回収率'])}**", width(now), gap(now), points(now["続いて出る差"], 1),
                     common.pct(now["上位5件を除く"]), f"{basis['純利益']:+,.0f} → {now['純利益']:+,.0f}"])
    return common.table(["対象", "期間", "14 分前", "17 分前", "20 分前", "22 分前", "今の届き方の見込み", "95%の幅", "14 分前との差（95%の幅）", "続いて出る差", "上位5件を除く", "純利益（14 分前 → 今の届き方）"], body)


def spread_table(found: pd.DataFrame) -> str:
    """買う時刻を 10〜22 分前の間でずらしたときの、回収率の広がり（14 分前の値が、どのくらい運で動く数字かの目安）。"""
    body = []
    for (target, span), part in found[found["版"].isin(SPREAD)].groupby(["対象", "期間"], sort=False):
        rates = part.set_index("版")["回収率"]
        body.append([target, span, common.pct(rates[tables.BASIS]), f"**{common.pct(rates.mean())}**", f"{common.pct(rates.min())}〜{common.pct(rates.max())}"])
    return common.table(["対象", "期間", "14 分前", f"{len(SPREAD)}つの時刻の平均", "いちばん低い時刻〜高い時刻"], body)


def age_table() -> str:
    """時期ごとの、断面が実際に発走の何分前の発表だったか。"""
    ages = pd.read_csv(old_odds.DATA / "断面の古さ.csv")
    ages = ages[ages["target"] == "4対象"].set_index(["時期", "series", "minutes"])
    body = []
    for span in [name for _, _, name in sections.SPANS]:
        cells = [ages.loc[(span, version.series, version.minutes)] for version in old_odds.VERSIONS]
        body.append([span, count(cells[0]["レース"]), *[f"{cell['まん中']:.0f}（{cell['九割点']:.0f}）" for cell in cells]])
    return common.table(["時期", "レース", *[NAMES[version.name] for version in old_odds.VERSIONS]], body)


def arrival_table() -> str:
    """発表が5分おきになってからの通知が、発走の何分前の発表を使ったか（場ごと）。"""
    used = pd.read_csv(arrivals.FILE)
    near = used["発走の何分前"] <= tables.NEAR
    groups = [*used.groupby("場").groups.items(), ("全部", used.index)]
    return common.table(["場", "通知", "まん中", "いちばん古い", "約 16 分前の発表", "約 21 分前の発表"],
                        [[name, len(at), *[f"{value:.0f} 分前" for value in (used.loc[at, "発走の何分前"].median(), used.loc[at, "発走の何分前"].max())], common.pct(near[at].mean(), 0), common.pct(1 - near[at].mean(), 0)] for name, at in groups])


def banei_times() -> str:
    table = pd.read_csv(old_odds.DATA / "ばんえいの時刻.csv")
    table[["分", "名"]] = table["形"].str.extract(r"(\d+) 分前・(.+)")
    table = table.astype({"分": int})
    return times(table, ("使う", "使わない", "混ぜる"), lambda row: f"{common.pct(row['回収率'], 0)}（{common.pct(row['払戻の上位5件を除いた回収率'], 0)}・{common.pct(row['購入率'], 0)}）")


def south_times() -> str:
    path = old_odds.DATA / "南関東の時刻.csv"
    if not path.exists():
        return "**未完**（a18_south_times.py をまだ流していない。流してから、この道具をもう一度動かすと、ここに入る）。作る・選ぶだけの前からある表は south/14-時刻の比べ.md。"
    table = pd.read_csv(path).rename(columns={"形": "名"})
    table = pd.concat([table, table[table["名"] == "単勝"].assign(名=POWER)], ignore_index=True)
    return times(table, (POWER, "単勝", "枠連", "両方"), lambda row: f"{row[POWER]:.4f}" if row["名"] == POWER else f"{common.pct(row['回収率'], 0)}（{common.pct(row['除5'], 0)}・{common.pct(row['購入率'], 0)}）")


def times(table: pd.DataFrame, forms: tuple[str, ...], text: Callable[[pd.Series], str]) -> str:
    """分 × 形 × 期間の表。"""
    cells = {(row["分"], row["名"], row["期間"]): text(row) for _, row in table.iterrows()}
    minutes = sorted(table["分"].unique(), reverse=True)
    return common.table(["分前", *[f"{form}・{period}" for form in forms for period in PERIODS]], [[minute, *[cells.get((minute, form, period), "－") for form in forms for period in PERIODS]] for minute in minutes])


def information() -> str:
    """単勝オッズの当て方の良さ（14 分前との差）と、確定までの動き。"""
    table = pd.read_csv(old_odds.DATA / "オッズの情報.csv")
    cells = {(row["分"], row["対象"]): f"{row['14分前との差']:+.3f}（±{row['差の標準誤差']:.3f}）" for _, row in table.iterrows()}
    moved = table[table["対象"] == scores.WHOLE].set_index("分")["確定までの動き"]
    names = list(dict.fromkeys(table["対象"]))
    return common.table(["分前", *[f"{name}（{count(table.loc[table['対象'] == name, 'レース'].iloc[0])} レース）" for name in names], "確定までに動く大きさ（まん中）"],
                        [[minute, *[cells[(minute, name)] for name in names], common.pct(math.exp(moved[minute]) - 1, 0)] for minute in sorted(moved.index, reverse=True)])


def stamps() -> str:
    """数えたときの、共有の表の更新時刻。"""
    return "\n".join(f"- {name}: {datetime.fromtimestamp((base.DATA / name).stat().st_mtime):%Y-%m-%d %H:%M:%S}" for name in SHARED)


def reproduced() -> str:
    return "\n".join(f"- {old_bets.check(target, period, old_bets.load(target, period, tables.BASIS)[0])}" for target in base.TARGETS for period in PERIODS)


def main() -> None:
    write_guard.install(old_odds.OUT)
    for target in base.TARGETS:
        opened.confirm(target)
    found = pd.read_csv(tables.FILE)
    written = old_odds.OUT / "結論.md"
    main_rows, again = found[~found["版"].isin(AGAIN)], found[found["版"].isin([*AGAIN, tables.BASIS]) & found["対象"].isin(tables.AGAIN)]
    share = {name: found[f"割合{name}"].iloc[0] for name in (tables.FRESH, tables.LATE)}
    text = ["# 古いオッズで決めたら、決めた方式の成績はどう変わるか", "", written.read_text(encoding="utf-8").strip() if written.exists() else "（結論はまだ書いていない）", "",
            "## 1. 数え方", "",
            "- 決めた方式の中身（学んだモデル・線・買い目の作り方）は、どの版でも 14 分前のオッズで決めたまま。買う時刻に見る断面だけを古いものに替えた。並行記録の「届いた分の版」と同じ考え方。",
            "- 「K 分前」= 発走の K 分前までに発表された最後のオッズ。買う時刻より 20 分以上前で止まっているときは「古い」（決めた方式の決まりのまま）。",
            "- 「5分おき」= 分を 5 で割った余りが決まった時刻にだけ発表が届くとしたもの。1分おきの時期では、その分の発表だけを残すのと同じ。「今の並び」は、2026-12-26 からの発表（発走の 1・6・11・16・21 分前）に合わせたもの。",
            f"- 「今の届き方の見込み」= 12/26 からの通知が実際に使った発表の割合（約 16 分前の発表 {common.pct(share[tables.FRESH], 0)}・約 21 分前の発表 {common.pct(share[tables.LATE], 0)}）で、「今の並び・16 分前」と「今の並び・17 分前」（使うのは 21 分前の発表）を混ぜた平均。",
            f"- 「続いて出る差」= 14 分前と比べて損益の入れ替わりが大きい {scores.SWAPPED} レースを、両方の版から除いたときの回収率の差。ふつうの差との違いが大きいときは、差のほとんどが少数の当たり外れの入れ替わりで出ている。損益の変わったレースが {2 * scores.SWAPPED} 以下のときは出さない（－）。",
            "- 母数は、期間の全レース（中止と、払戻の記録が無いレースは除く）。4対象の合計は「決めた金額」のまま足したもの。", "- どの期間も、もう成績を見た期間。この表で方式や時刻を選び直さない。", "",
            "## 2. 断面は、実際には発走の何分前の発表だったか（まん中・かっこは9割点）", "", age_table(), "",
            "### 今の届き方（2026-12-26 からの通知が、実際に使った発表）", "", arrival_table(), "",
            "## 3. まとめ: 14 分前と、今の届き方の見込み", "", short_table(main_rows), "",
            "### 買う時刻をずらしたときの広がり", "", "10〜22 分前の、どの時刻の断面で決めても同じ方式。時刻を数分ずらすだけで動く分は、当たりの入れ替わり（運）が大きい。1つの時刻の数字より、平均のほうが当てになる。", "", spread_table(main_rows), ""]
    for at, target in enumerate((scores.WHOLE, base.BANEI, base.GRADED, base.KOCHI_FINAL, base.SOUTH), 4):
        text += [f"## {at}. {target}", "", score_table(main_rows[main_rows["対象"] == target], target in ALWAYS), ""]
    text += ["## 9. 参考: その時刻のオッズで学び直した版（ばんえい・高知）", "", "交流重賞は、学ぶ中身が買う時刻によらないので、学び直しても上の表と同じ。南関東は、枠連の払戻の見込みのモデルが 14・12・10 分前の分しか無いので、決めた形のままの学び直しは作れない（代わりに 10 の表）。", ""]
    for target in (base.BANEI, base.KOCHI_FINAL):
        text += [f"### {target}", "", score_table(again[again["対象"] == target], target in ALWAYS), ""]
    text += ["## 10. 前からある「時刻の比べ」に、最後の期間を足した表", "", "欄は「回収率（上位5件を除いた回収率・購入率）」。どの時刻も、その時刻のオッズで学び直している。「－」は**未完**（まだ数えていない）。", "", "### ばんえい（使う = オッズを使う形・使わない = 使わない形・混ぜる = 決めた形）", "", banei_times(), "",
             "### 南関東（単勝 = 期待値 1.10 以上の1頭・枠連 = 自分の値付けで 1.10 以上の全部。決めた方式の枠連とは値付けも線も違う）", "", f"「{POWER}」は、勝った馬につけていた勝つ確率の対数の平均で、0 に近いほど当てる力が高い。", "", south_times(), "",
             "## 11. 参考: 単勝オッズそのものの情報が、時刻でどれだけ減るか", "", "勝った馬の「単勝オッズから見た勝つ確率」の対数の平均の、14 分前との差（かっこは標準誤差）。負が大きいほど、勝つ馬を当てる力が落ちている。買い目の当たり外れの運に左右されにくい。発表が1分おきだった 2024-11〜2026-08 だけで数えた。", "", information(), "",
             "## 12. 確かめ", "", "### 14 分前の買い目が、保存済みの買い目と同じか", "", reproduced(), "", "### 数えたときの共有の表の更新時刻", "", stamps(), ""]
    (old_odds.OUT / "結果.md").write_text("\n".join(text) + "\n", encoding="utf-8", newline="\n")
    print(short_table(main_rows))


if __name__ == "__main__":
    main()
