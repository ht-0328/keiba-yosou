"""◎ の選び方の比べの表を書く（4対象）。

対象ごとの馬の表（印の比べ/horses-<対象>.parquet。作るのは top_pick_<対象>.py）を読み、選び方ごとの成績（top_pick）を数えて、
印の比べ/<対象>.md と、4対象を並べた 印の比べ/まとめ.md に書く。馬の表がまだ無い対象は飛ばす。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

for folder in (Path(__file__).resolve().parents[1], Path(__file__).resolve().parent):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import base  # noqa: E402
import top_pick  # noqa: E402

FOLDER = base.REPORTS / "印の比べ"
RATES = ("勝率", "連対率", "複勝率", "単勝の回収率", "複勝の回収率", "単勝の回収率（高い払戻の上位5件を除く）", "1番人気の割合")
GAPS = ("勝率の差", "複勝率の差", "単勝の回収率の差", "複勝の回収率の差")
#: 対象ごとの、確率の出どころ（馬の表を作る部品 top_pick_<対象>.py が読む、保存済みの研究の表）。
SOURCES = {
    base.BANEI: ["独自能力だけ = オッズを使わない形の2段目の勝つ確率。そのレースのオッズ・人気は使わない（過去の走のオッズ・人気と、同じ日の前のレースの結果は使う）。",
                 "市場＋独自 = オッズを使う形の2段目の勝つ確率（決めた方式が ◎○▲ の順に使う確率）。",
                 "いまの通知の ◎ = 買う馬（単勝を買う馬など）。"],
    base.GRADED: ["独自能力だけ = 専用の予想の勝つ確率。そのレースのオッズ・人気は使わない（過去の走の市場の評価は使う）。",
                  "市場＋独自 = 市場の確率を出発点に専用の予想の材料でずらした勝つ確率。研究で作って採らなかった予想で、いまの通知は使っていない（試しの選び方）。",
                  "いまの通知の ◎ = 複勝を買う馬（市場の確率だけで決める）。"],
    base.KOCHI_FINAL: ["独自能力だけ = 「代替」の予想（オッズが届かないときに使う形）の勝つ確率。そのレースのオッズ・人気は使わない（過去の走のオッズ・人気は使う）。",
                       "市場＋独自 = 決めた方式の予想（市場の確率を出発点に材料を足したもの）の勝つ確率。",
                       "いまの通知の ◎ = 3連単の軸（2〜9番人気から選ぶ）。○ が1番人気。"],
    base.SOUTH: ["独自能力だけ = 能力の予想の勝つ確率。そのレースのオッズ・人気は使わない（過去の走のオッズ・人気は使う）。",
                 "市場＋独自 = 決めた方式が買い目の判断に使う勝つ確率（予想・市場・枠連から読んだ強さを混ぜたもの）。",
                 "いまの通知の ◎ = 単勝を買う馬か、枠連で買う枠の中の確率1位の馬。"],
}
WAY_HEAD = ["対象", "選び方", "レース", "勝率", "複勝率", "単勝の回収率", "複勝の回収率", "1番人気の割合"]
GAP_HEAD = ["対象", "選び方", "レース", "同じ馬を選んだ割合", *GAPS]
LIKE_HEAD = ["対象", "予想", "レース", "勝ち馬の確率の対数の平均", "市場との差"]
SCORE_HEAD = ["選び方", "レース", "勝率", "連対率", "複勝率", "単勝の回収率", "複勝の回収率", "単勝の回収率（高い払戻の上位5件を除く）", "平均人気", "平均オッズ", "1番人気の割合"]


def percent(value: float) -> str:
    return "－" if pd.isna(value) else f"{value * 100:.1f}%"


def gap(value: float, error: float) -> str:
    """差（ポイント）と標準誤差。標準誤差の 2 倍を超えていれば、偶然とは言いにくい。"""
    return "－" if pd.isna(value) else f"{value * 100:+.1f}（±{error * 100:.1f}）"


def cell(name: str, row: pd.Series) -> str:
    value = row.get(name)
    if name in RATES:
        return percent(value)
    if name in GAPS:
        return gap(value, row.get(f"{name}の標準誤差"))
    if name in ("平均人気", "平均オッズ", "勝ち馬の確率の対数の平均"):
        return "－" if pd.isna(value) else f"{value:.2f}" if name != "勝ち馬の確率の対数の平均" else f"{value:.4f}"
    if name == "市場との差":
        return "－" if pd.isna(value) else f"{value:+.4f}（±{row.get('差の標準誤差'):.4f}）"
    if name == "同じ馬を選んだ割合":
        return percent(value)
    if name == "レース":
        return f"{int(value):,}"
    return str(value)


def table(rows: pd.DataFrame, head: list[str]) -> list[str]:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return lines + ["| " + " | ".join(cell(name, row) for name in head) + " |" for _, row in rows.iterrows()]


def periods(frame: pd.DataFrame) -> list[str]:
    """表に出てくる期間の名前（作る・選ぶ・最後の順、最後に合計）。"""
    seen = list(dict.fromkeys(frame["期間"]))
    return [name for name in ("作る", "選ぶ", "最後") if name in seen] + ([top_pick.ALL] if top_pick.ALL in seen else [])


def sections(title: str, frame: pd.DataFrame, head: list[str]) -> list[str]:
    lines = [f"## {title}", ""]
    for period in periods(frame):
        lines += [f"### {period}", "", *table(frame[frame["期間"] == period], head), ""]
    return lines


def counted(target: str, raw: pd.DataFrame, horses: pd.DataFrame) -> list[str]:
    """数えたレースと、外したレースの数。"""
    spans = base.PERIODS[target]
    rows = []
    for period in [name for name in spans if name in set(raw["period"])]:
        whole, used = raw.loc[raw["period"] == period, "race_id"].nunique(), horses.loc[horses["period"] == period, "race_id"].nunique()
        rows.append(f"| {period} | {spans[period][0]} 〜 {spans[period][1]} の前の日 | {whole:,} | {used:,} | {whole - used:,} |")
    return ["## 数えたレース", "", "| 期間 | 日付 | 馬の表のレース | 数えたレース | 外したレース（オッズか予想の欠けた馬がいる・勝ち馬がいない） |", "|---|---|---|---|---|", *rows, ""]


def write(target: str) -> dict[str, pd.DataFrame] | None:
    """1対象の表を書いて、成績・単純に1番人気との差・勝ち馬の確率を返す（馬の表が無ければ None）。"""
    path = FOLDER / f"horses-{target}.parquet"
    if not path.exists():
        return None
    raw = pd.read_parquet(path)
    horses = top_pick.usable(top_pick.ranked(raw))
    picked = top_pick.picks(horses)
    scores, versus = top_pick.summary(picked), top_pick.against(picked)
    second = top_pick.against(picked, top_pick.SECOND)
    second = second[second["選び方"].str.endswith("除く")]
    gap_head = ["選び方", "レース", "同じ馬を選んだ割合", *GAPS]
    lines = [f"# ◎ の選び方の比べ（{target}）", "",
             "- 人気とオッズは、発走 14 分前の発表分（10 分前に始める通知が使える分）。回収率は、選んだ ◎ の単勝・複勝を 100 円ずつ買ったときの確定の払戻。",
             "- 全レースを数える（買ったレースだけではない）。どの選び方も同じレース。",
             "- 差は「選び方 − 比べる相手」をレースごとに引いた平均で、（±）は標準誤差。差が標準誤差の 2 倍を超えなければ、偶然と区別できない。",
             "- 「作る」「選ぶ」は予想の形を決めるのに見た期間、「最後」は形を決めたあとに1回だけ数えた期間。",
             "- 市場だけ = 買う時刻の単勝オッズの逆数の割合。", *(f"- {line}" for line in SOURCES[target]), "",
             *counted(target, raw, horses), *sections("選び方ごとの ◎ の成績", scores, SCORE_HEAD),
             *sections("◎ が1番人気だったとき・1番人気でなかったとき", top_pick.split(picked), ["選び方", "◎", *SCORE_HEAD[1:8]]),
             *sections("単純に1番人気を選んだときとの差（同じレース）", versus, gap_head),
             *sections("1番人気を除く選び方と、単純に2番人気を選んだときとの差（同じレース）", second, gap_head),
             *sections("勝ち馬に付けていた確率（大きいほど言い当てている。市場との差が正なら、市場を上回る）", top_pick.likelihood(horses), ["予想", "レース", "勝ち馬の確率の対数の平均", "市場との差"])]
    (FOLDER / f"{target}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"成績": scores.assign(対象=target), "差": versus.assign(対象=target), "確率": top_pick.likelihood(horses).assign(対象=target)}


def across(found: list[dict[str, pd.DataFrame]], key: str, period: str, head: list[str]) -> list[str]:
    """4対象を縦に並べた表（1つの期間）。"""
    rows = pd.concat([tables[key] for tables in found], ignore_index=True)
    return [f"### {period}", "", *table(rows[rows["期間"] == period], head), ""]


def main() -> None:
    found = [tables for tables in (write(target) for target in (base.BANEI, base.GRADED, base.KOCHI_FINAL, base.SOUTH)) if tables is not None]
    if not found:
        print("馬の表がまだありません")
        return
    lines = ["# ◎ の選び方の比べ（4対象のまとめ）", "",
             "対象ごとの詳しい表（期間ごと・◎ が1番人気のとき／でないとき・確率の出どころ）は、同じフォルダの <対象>.md。", ""]
    for title, key, head in (("選び方ごとの ◎ の成績", "成績", WAY_HEAD), ("単純に1番人気を選んだときとの差（同じレース。± は標準誤差）", "差", GAP_HEAD),
                             ("勝ち馬に付けていた確率（市場との差が正なら、市場を上回る）", "確率", LIKE_HEAD)):
        lines += [f"## {title}", ""]
        for period in (top_pick.ALL, "最後"):
            lines += across(found, key, period, head)
    (FOLDER / "まとめ.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("書きました", FOLDER, [tables["成績"]["対象"].iloc[0] for tables in found])


if __name__ == "__main__":
    main()
