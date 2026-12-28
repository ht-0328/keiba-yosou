"""結果.md に貼る表を、保存済みの記録（試した方式.csv・03・06・09 の csv）から作る。計算はしない。 n25_tables.py → banei/11-比べの表.md"""

from __future__ import annotations

import re

import pandas as pd

import runs
import common

PERCENT = lambda value: "－" if value != value else f"{value * 100:.0f}%"
SPAN = ("作る", "選ぶ")


def pair(rows: pd.DataFrame, column: str, show=PERCENT) -> str:
    found = rows.set_index("期間")[column]
    return " / ".join(show(found.get(period, float("nan"))) for period in SPAN)


def cells(rows: pd.DataFrame) -> list[str]:
    return [pair(rows, "購入率"), pair(rows, "平均点数", lambda value: f"{value:.1f}"), pair(rows, "的中率"), pair(rows, "回収率"), pair(rows, "上位5件を除く"), pair(rows, "黒字の月"), pair(rows, "純利益", lambda value: f"{value:,.0f}")]


HEAD = ["購入率（作る / 選ぶ）", "平均点数", "的中率", "回収率", "上位5件を除く", "黒字の月", "純利益（円）"]


def tried(log: pd.DataFrame, title: str, pattern: str) -> list[str]:
    """形の名前が ``pattern`` に合うものを、名前の（）の中を見出しにして並べる。"""
    some = log[log["形"].str.contains(pattern, regex=True)]
    rows = [[re.search(pattern, name).group(1), *cells(part)] for name, part in some.groupby("形", sort=False)]
    return [f"### {title}", "", common.table(["形", *HEAD], rows), ""]


def materials() -> list[str]:
    table = pd.read_csv(runs.FOLDER / "03-材料の効き.csv").set_index("抜いた組")
    names = ("能力・作る", "能力・選ぶ", "市場に足す分・作る", "市場に足す分・選ぶ")
    whole = table.iloc[0]
    rows = [(name, int(whole["材料の数"] - row["材料の数"]), *[(whole[column] - row[column]) * 1000 for column in names]) for name, row in table.iloc[1:].iterrows()]
    rows.sort(key=lambda row: -(row[2] + row[3]))
    return ["### 材料の組を1つ抜いたときの、当たり具合の落ち方（対数尤度の差 ×1000。プラスが大きいほど効いている。種1）", "", common.table(["抜いた組", "材料の数", *names], [[row[0], row[1], *[f"{value:+.1f}" for value in row[2:]]] for row in rows]), ""]


def checks(name: str, title: str) -> list[str]:
    path = runs.FOLDER / name
    if not path.exists():
        return []
    table = pd.read_csv(path)
    rows = []
    for label, part in table.groupby("形", sort=False):
        rows.append([label, pair(part, "購入率"), pair(part, "平均点数", lambda value: f"{value:.1f}"), pair(part, "レースの的中率"), pair(part, "回収率"), pair(part, "95%の幅の下"), pair(part, "払戻の上位5件を除いた回収率")])
    return [f"### {title}", "", common.table(["形", "購入率（作る / 選ぶ）", "平均点数", "的中率", "回収率", "95%の幅の下", "上位5件を除く"], rows), ""]


def main() -> None:
    log = pd.read_csv(runs.FOLDER / "試した方式.csv")
    lines = [f"試した形: {log['形'].nunique()}（作る・選ぶの両方で数えた。重なりは除いてある）", ""]
    lines += tried(log, "決めた形の候補（印と消を通した判断。14 分前・混ぜる形）", r"^判断 (.+)$")
    for kinds in ("単勝", "複勝", "枠連", "馬連", "馬単", "ワイド", "3連複", "3連単", "馬連＋ワイド＋3連複", "3連複＋3連単", "7券種"):
        lines += tried(log, f"購入率の比べ: {kinds}（混ぜる形）", rf"^main-mix {re.escape(kinds)} (購入率.+)$")
    lines += tried(log, "券種ごとに線を持つ組み合わせ（混ぜる形）", r"^main-mix (券種ごと.+)$")
    lines += tried(log, "レースの中身で分けたとき（混ぜる形）", r"^main-mix (.+（25%の線）)$")
    lines += tried(log, "オッズを使う形だけの購入率の比べ（馬連＋ワイド＋3連複）", r"^main-seen 馬連＋ワイド＋3連複 (購入率.+)$")
    lines += tried(log, "オッズを使わない形だけの購入率の比べ（馬連＋ワイド＋3連複）", r"^main-blind 馬連＋ワイド＋3連複 (購入率.+)$")
    lines += materials()
    lines += checks("09-予算と点数.csv", "予算と点数") + checks("06-崩れの確かめ-線.csv", "線を動かしたとき") + checks("06-崩れの確かめ-時刻.csv", "買う時刻を変えたとき（10・8 分前は、実際には買えない時刻。参考）") + checks("06-崩れの確かめ-種.csv", "1段目の種を変えたとき")
    (runs.FOLDER / "11-比べの表.md").write_text("\n".join(["# ばんえい: 比べの表", "", *lines]), encoding="utf-8", newline="\n")
    print(len(lines))


if __name__ == "__main__":
    main()
