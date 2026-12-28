"""重点改善（2026-12-28 夜）で数えた表を1つの記録にまとめ、試した形を 試した方式.csv に足す。計算はしない（e18〜e26 の出力を読むだけ）。

    python e27_tables.py            # 出力は south/17-重点改善の表.md と、south/試した方式.csv の「重点改善」の行
"""

from __future__ import annotations

import csv
import sys

import pandas as pd
import setup

import common
import seen

OUT = setup.OUT / "17-重点改善の表.md"
KIND = "重点改善"
MODELS = {"all+south": "決めた方式の予想", "all": "全場で学んだ予想だけ", "south": "南関東で学んだ予想だけ"}
FULL = ["期間", "買ったレース", "購入率", "平均点数", "的中率", "回収率", "95%の幅", "上位5件を除く", "純利益", "最大連敗", "最大の落ち込み"]


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(seen.FOLDER / f"{name}.csv")


def pct(value: float, digits: int = 1) -> str:
    return common.pct(value, digits)


def full(row: pd.Series) -> list[str]:
    """成績の決まった項目（FULL の並び）。"""
    if not row["レース"]:
        return [row["期間"], "0", "0.0%", *["－"] * 8]
    return [row["期間"], f"{row['レース']:,.0f}", pct(row["購入率"]), f"{row['平均点数']:.1f}", pct(row["的中率"]), pct(row["回収率"]), f"{pct(row['下'], 0)}〜{pct(row['上'], 0)}", pct(row["除5"]), f"{row['純利益']:+,.0f}",
            f"{row['最大連敗']:.0f}", f"{row['最大の落ち込み']:,.0f}"]


def three(rows: pd.DataFrame) -> str:
    """3期間の回収率を「作る/選ぶ/最後」の形で。"""
    back = rows.set_index("期間")["回収率"]
    return "/".join(pct(back[period], 0).rstrip("%") for period in seen.NAMES)


def by_rate() -> list[str]:
    rates, out = read("rates"), ["## 1. 購入率の比べ（今の並べ方 = 期待値の平均の高い順）", "", "線は「作る」で決め、そのまま「選ぶ」「最後」に当てた。純利益は1点 100 円。", ""]
    now = rates["並べ方"].iloc[0]
    for offset, some in rates[rates["並べ方"] == now].groupby("分前", sort=False):
        out += [f"### {offset} 分前", "", common.table(["購入率の目標", *FULL], [[row["購入率の目標"], *full(row)] for _, row in some.iterrows()]), ""]
    lots = read("random")
    out += ["### くじで選んだときとの比べ", "", "今の形で買ったレースの中から、同じ数のレースをくじで選んだとき（1,000 回）の回収率の広がりと、実際の位置（1 に近いほど、くじより良い。並べ方が効いていれば 0.95 を超える）。", "",
            common.table(["分前", "購入率の目標", "期間", "レース", "実際", "くじの真ん中", "くじの 5〜95%", "位置"], [[row["分前"], row["購入率の目標"], row["期間"], f"{row['レース']:.0f}", pct(row["回収率"]), pct(row["くじの真ん中"]), f"{pct(row['くじの下'], 0)}〜{pct(row['くじの上'], 0)}", f"{row['位置']:.2f}"] for _, row in lots.iterrows()]), ""]
    return out


def by_order() -> list[str]:
    rates = read("rates")
    levels = list(rates["購入率の目標"].unique())
    out = ["## 2. ほかの並べ方", "", f"欄は回収率（%）の 作る/選ぶ/最後。並べ方は {rates['並べ方'].nunique()} 通り。「今の形」の列は、その買い方で買えるレースを全部買ったとき。買えるレースが足りない購入率は、買えるレースの全部。", ""]
    for offset, some in rates.groupby("分前", sort=False):
        rows = [[name, *[three(part[part["購入率の目標"] == level]) for level in levels]] for name, part in some.groupby("並べ方", sort=False)]
        out += [f"### {offset} 分前", "", common.table(["並べ方", *levels], rows), ""]
    return out


def by_form() -> list[str]:
    forms, out = read("forms"), ["## 3. 買うレースと買う組を絞る形", "", "線（枠連 1.20・単勝 1.10）は動かさず、どのレース・どの組を残すかだけを替えた。", ""]
    main = forms[forms["予想"] == seen.FORMS[0]]
    for offset, some in main.groupby("分前", sort=False):
        out += [f"### {offset} 分前", "", common.table(["形", *FULL], [[row["形"], *full(row)] for _, row in some.iterrows()]), ""]
    worst = forms.groupby(["形", "分前", "予想"], sort=False)["回収率"].min()
    keys = [(offset, model) for offset in (14, 12) for model in seen.FORMS]
    rows = [[name, *[pct(worst[name, offset, model], 0) for offset, model in keys]] for name in forms["形"].unique()]
    lottery = read("lottery")
    tried = next(name for name in lottery if name.endswith("以上になる割合") and "通り" in name)
    lots = [[row["分前"], MODELS[row["予想"]], row["形"], pct(row["いちばん悪い期間"]), pct(row["くじの真ん中"]), pct(row["くじの上位5%"]), pct(row["くじがこれ以上になる割合"]), pct(row[tried], 0)] for _, row in lottery.iterrows()]
    return [*out, "### 予想を替えたときの、いちばん悪い期間の回収率", "", common.table(["形", *[f"{offset}分前・{MODELS[model]}" for offset, model in keys]], rows), "",
            "### レースの残し方の、くじとの比べ", "", "今の形で買ったレースから、同じ数をくじで残したときの「いちばん悪い期間の回収率」（4,000 回）。右端は、試した数だけくじの並べ方を作ったときの1番が、この形以上になる割合。", "",
            common.table(["分前", "予想", "形", "いちばん悪い期間", "くじの真ん中", "くじの上位5%", "くじがこれ以上", tried.replace("の1番がこれ以上になる割合", "の1番がこれ以上")], lots), ""]


def by_year() -> list[str]:
    years = read("other-years")
    rows = [[row["分け方"], f"{row['枠連の線']:.2f}・{row['単勝の線']:.2f}", row["期間"], f"{row['前の点数']:,}", pct(row["前の回収率"]), f"{row['後の点数']:,}", pct(row["後の回収率"]), f"{100 * row['差']:+.1f}", f"{100 * row['差の下']:+.1f}〜{100 * row['差の上']:+.1f}"] for _, row in years.iterrows()]
    return ["## 4. 別の年での確かめ（2022 年 1 月〜2024 年 6 月）", "", "見つけるのに使っていない年で、買い目を2つに分けた差が同じ向きに出るか。**確定オッズと、別の予想で数えたので、この回収率では買えない。見るのは差だけ。**", "",
            common.table(["分け方（前 − 後）", "線（枠連・単勝）", "期間", "前の点数", "前の回収率", "後の点数", "後の回収率", "差", "差の95%の幅"], rows), ""]


def causes() -> list[str]:
    parts, hits, lines, view = [read(f"cause-{name}") for name in ("parts", "hits", "lines", "view")]
    out = ["## 5. 最後の期間で下がった原因", "", "### 買い目を分けた成績（決めた方式の予想）", ""]
    out += [common.table(["分前", "分け方", *FULL], [[row["分前"], row["分け方"], *full(row)] for _, row in parts[parts["予想"] == seen.FORMS[0]].iterrows()]), ""]
    head = ["分前", "分け方", "いつ", "レース", "点数", "当たり", "市場の見込み", "当たり÷市場", "運を除いた見込み", "ずれ（σ）", "回収率", "当たりの平均払戻", "見込みの平均払戻"]
    cells = [[row["分前"], row["分け方"], row["いつ"], f"{row['レース']:,.0f}", f"{row['点数']:,.0f}", f"{row['当たり']:.0f}", f"{row['市場の見込み']:.1f}", f"{row['当たり'] / row['市場の見込み']:.2f}", f"{row['運を除いた見込み']:.1f}", f"{row['ずれ（σ）']:+.1f}", pct(row["回収率"]),
              f"{row['当たりの平均払戻（倍）']:.1f}", f"{row['見込みの平均払戻（倍）']:.1f}"] for _, row in hits.iterrows()]
    period, month = [cell for cell in cells if cell[2] in seen.NAMES], [[*cell[:1], *cell[2:]] for cell in cells if cell[1] == "全部" and cell[2] not in seen.NAMES]
    supply = hits[(hits["分け方"] == "全部") & ~hits["いつ"].isin(seen.NAMES)][["行われた", "記録なし", "古い"]].astype(int).to_numpy().tolist()
    out += ["### 当たりの数と見込み", "", "市場の見込み = 確定オッズから読む当たる確率の合計。枠連は当たりがその約 1.34 倍、単勝は約 1.27 倍ないと、収支が合わない（払戻率 74.5%・79% の逆数）。", "", common.table(head, period), "",
            "### 月ごと（全部の買い目）", "", common.table([*head[:1], *head[2:], "行われたレース", "オッズの記録なし", "オッズが古い"], [[*cell, *more] for cell, more in zip(month, supply)]), ""]
    each = [[row["分前"], row["券種"], f"{row['線']:.2f}", *full(row)] for _, row in lines.iterrows()]
    out += ["### 枠連だけ・単勝だけを、線を替えて買ったとき", "", common.table(["分前", "券種", "線", *FULL], each), ""]
    some = [[row["分前"], row["いつ"], f"{row['レース']:,}", f"{row['締め切りの見立てとの差']:+.1f}±{row['その揺れ']:.1f}", f"{row['確定の市場との差']:+.1f}±{row['その揺れ（確定）']:.1f}"] for _, row in view.iterrows()]
    return [*out, "### 予想の当てる力", "", "勝った馬に付けた確率の log の、市場との差（× 1000）。プラスなら市場より当てている。", "", common.table(["分前", "いつ", "レース", "締め切りの見立ての市場との差", "確定の市場との差"], some), ""]


def by_fix() -> list[str]:
    bands, same, forms = read("fix-bands"), read("fix-overlap"), read("fix-forms")
    rows = [[row["分前"], row["直し方"], row["帯"], row["period"], f"{row['組']:,}", f"{row['当たり']:.0f}", pct(row["見込みの回収率"], 0), pct(row["実際の回収率"], 0), f"{row['当たり÷見込み']:.2f}", f"{row['払戻÷見込み']:.2f}"] for _, row in bands[bands["帯"].isin(["1.0〜1.2", "1.2〜1.5", "1.5〜2.0", "2.0 以上"])].iterrows()]
    over = [[row["分前"], row["直し方"], row["期間"], f"{row['直す前の組']:,}", f"{row['直した後の組']:,}", f"{row['両方にある組']:,}", pct(row["直した後のうち前からある割合"])] for _, row in same.iterrows()]
    cells = [[row["分前"], row["直し方"], f"{row['枠連の線']:.2f}", row["残すレース"], *full(row)] for _, row in forms.iterrows()]
    return ["## 6. 枠連の見積もりの直し", "", "### 期待値の帯ごとの、見込みと実際（枠連の候補の全部）", "", common.table(["分前", "直し方", "期待値の帯", "期間", "組", "当たり", "見込みの回収率", "実際の回収率", "当たり÷見込み", "払戻÷見込み"], rows), "",
            "### 買う枠連の組の重なり（直す前の線 1.20 と、直した後の線 1.10）", "", common.table(["分前", "直し方", "期間", "直す前の組", "直した後の組", "両方にある組", "直した後のうち前からある割合"], over), "",
            "### 直し方・線・残すレースごとの成績", "", common.table(["分前", "直し方", "枠連の線", "残すレース", *FULL], cells), ""]


def against() -> list[str]:
    now, notices = read("against-now"), read("against-notices")
    return ["## 7. 今の本番の方式との比べ", "", "### 今の本番の決まりを、過去のレースで再現したもの（12 分前・再現の表にある同じレース・2026-11-15 まで）", "",
            "この決まりの線は、この期間の成績を見て選ばれている。だから再現の成績は高めに出る。", "", common.table(["方式", *FULL], [[row["方式"], *full(row)] for _, row in now.iterrows()]), "",
            "### 実際の通知（2026-11-18 から）", "", "2026-12-16 までは古い決まり、12-17 からが今の決まり。", "", common.table(["方式", *FULL], [[row["方式"], *full(row)] for _, row in notices.iterrows()]), ""]


def how_long() -> list[str]:
    table = read("how-long")
    rows = [[row["分前"], row["案"], row["月数"], f"{100 * row['もう見た期間の差']:+.1f}", f"±{100 * row['回収率の幅（半分）']:.0f}", f"±{100 * row['差の幅（半分）']:.0f}", pct(row["上回る割合・差が見たとおり"], 0), pct(row["上回る割合・差が半分"], 0), pct(row["上回る割合・差がゼロ"], 0)] for _, row in table.iterrows()]
    return ["## 8. 並行記録で、いつ良し悪しが分かるか", "", "もう見た期間の開催日を選び直して見積もった。差 = 案の回収率 − 今の形の回収率（ポイント）。", "",
            common.table(["分前", "案", "月数", "もう見た期間の差", "案の回収率の幅", "差の幅", "今の形を上回る割合（差が見たとおり）", "（差が半分）", "（差がゼロ）"], rows), ""]


def tried() -> list[list[str]]:
    """試した方式.csv に足す行。"""
    sources = {"並べ方": (read("rates"), ["並べ方", "購入率の目標"]), "形": (read("forms"), ["予想", "形"]), "枠連の見積もりの直し": (read("fix-forms"), ["直し方", "枠連の線", "残すレース"]), "線": (read("cause-lines"), ["券種", "線"])}
    rows = []
    for name, (table, keys) in sources.items():
        for _, row in table.iterrows():
            title = f"K{row['分前']} " + " ".join(str(row[key]) for key in keys)
            rows.append([f"{KIND}・{name}", title, row["期間"], f"{row['レース']:.0f}", *[pct(row[key]) for key in ("購入率", "的中率", "回収率")], *[pct(row[key], 0) for key in ("下", "上")], pct(row["除5"]), "もう見た3期間で数えた"])
    for _, row in read("other-years").iterrows():
        rows.append([f"{KIND}・別の年", f"{row['分け方']}（線 {row['枠連の線']:.2f}・{row['単勝の線']:.2f}）", row["期間"], *[""] * 7, f"確定オッズ。回収率の差 {100 * row['差']:+.1f}"])
    return rows


def record(rows: list[list[str]]) -> dict[str, int]:
    with setup.TRIED.open(encoding="utf-8-sig", newline="") as handle:
        kept = [row for row in csv.reader(handle) if not row[0].startswith(KIND)]
    with setup.TRIED.open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerows(kept + rows)
    names = {(row[0], row[1]) for row in [*kept[1:], *rows]}
    return {"全部": len(names)} | {kind: sum(name[0] == kind for name in names) for kind in dict.fromkeys(row[0] for row in rows)}


def main() -> None:
    head = ["# 南関東の重点改善の表", "", "2026-12-28 夜の数え直し。読み方と結論は `結果.md` の「重点改善」にある。", "",
            "- 作る = 2024-07-01〜2025-06-30、選ぶ = 2025-07-01〜2026-03-31、最後 = 2026-04-01〜2026-12-27。**3つとも、もう見た期間。** 使っていないデータでの結果ではない。",
            "- 回収率の幅は、開催日ごとに選び直した 95% の幅。上位5件を除く = 購入金額はそのままで、払戻の高い5件をゼロにした回収率。", "- 対象のレースの区分は、作った時点のもの（格付けの無い交流重賞が、まだ南関東に入っている）。", ""]
    text = "\n".join([*head, *by_rate(), *by_order(), *by_form(), *by_year(), *causes(), *by_fix(), *against(), *how_long()])
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"書きました: {OUT}（{len(text.splitlines())} 行）", record(tried()))


if __name__ == "__main__":
    sys.exit(main())
