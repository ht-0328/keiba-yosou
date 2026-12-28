"""利益の出る条件・損の出る条件の総当たり: 条件（1つ・2つの組み合わせ）ごとの回収率を作る期間で数え、選ぶ期間で続くかを確かめる。

    uv run python "research/地方の予想の作り直し/analysis/a25_segments.py" 12

- もとにする買い方（どのレースにも1点ずつある形）: 期待値がいちばん高い馬の単勝／予想1位の単勝／予想1位の複勝。
- 条件: 競馬場・クラス・距離・レース番号・月・曜日・頭数・市場の割れ方・馬場・その馬の人気・オッズ・期待値・予想と市場の比・オッズの動きの見込み など。
- 作る期間で「回収率 120% 以上・買い目 MIN_BUILD 点以上」だった条件を拾い、選ぶ期間の成績を見る。
  たくさんの条件を見れば、偶然 120% を超える条件が必ず出る。だから「拾った条件が選ぶ期間でどうなったか」の全体（中央・100% 超えの割合）を、
  拾わなかった条件と比べる。続く条件が本当にあるなら、拾った条件の選ぶ期間の成績は、全体よりはっきり高いはず。
最後の評価の期間は読まない。出力は reports/地方の予想の作り直し/25-条件ごとの成績の総当たり.md と data/segments-K<K>.parquet。
"""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import a14_marks  # noqa: E402
import a16_strategies  # noqa: E402
import common  # noqa: E402
import frame  # noqa: E402

MIN_BUILD = 150
MIN_CHECK = 100
LINE = 1.20


def cut(values: pd.Series, edges: list[float], labels: list[str]) -> pd.Series:
    return pd.cut(values, [-np.inf, *edges, np.inf], labels=labels).astype(str)


def conditions(table: pd.DataFrame) -> pd.DataFrame:
    """条件の列（どれも文字の区分）。買う時刻までに分かることだけ。"""
    out = pd.DataFrame(index=table.index)
    out["競馬場"] = table["venue"].astype(str)
    out["クラス"] = cut(table["f_class_order"], [2, 4, 6, 8], ["〜2", "3〜4", "5〜6", "7〜8", "9〜"])
    out["距離"] = cut(table["f_distance_m"], [1000, 1300, 1500, 1800], ["〜1000", "〜1300", "〜1500", "〜1800", "1801〜"])
    out["レース番号"] = cut(table["f_race_no"], [3, 6, 9], ["1〜3R", "4〜6R", "7〜9R", "10R〜"])
    out["季節"] = cut(table["f_month"], [3, 6, 9], ["1〜3月", "4〜6月", "7〜9月", "10〜12月"])
    out["曜日"] = pd.to_datetime(table["race_date"]).dt.dayofweek.map({0: "月", 1: "火", 2: "水", 3: "木", 4: "金", 5: "土", 6: "日"})
    out["頭数"] = cut(table["m_field"], [7, 9, 11], ["〜7頭", "8〜9頭", "10〜11頭", "12頭〜"])
    out["1番人気の支持"] = cut(table["m_top1"], [0.25, 0.35, 0.45, 0.6], ["〜25%", "〜35%", "〜45%", "〜60%", "60%〜"])
    out["上位3頭の支持"] = cut(table["m_top3"], [0.6, 0.7, 0.8], ["〜60%", "〜70%", "〜80%", "80%〜"])
    out["馬場"] = table["f_condition_no"].fillna(-1).astype(int).astype(str)
    out["その馬の人気"] = cut(table["m_rank"], [1, 2, 3, 5, 8], ["1番人気", "2番人気", "3番人気", "4〜5番人気", "6〜8番人気", "9番人気〜"])
    out["その馬のオッズ"] = cut(table["win"], [2, 4, 8, 15, 30], ["〜2倍", "〜4倍", "〜8倍", "〜15倍", "〜30倍", "30倍〜"])
    out["期待値"] = cut(table["ev"], [0.9, 1.0, 1.15, 1.3, 1.6], ["〜0.9", "〜1.0", "〜1.15", "〜1.3", "〜1.6", "1.6〜"])
    out["予想÷市場"] = cut(table["edge"], [0.85, 1.0, 1.15, 1.3, 1.6], ["〜0.85", "〜1.0", "〜1.15", "〜1.3", "〜1.6", "1.6〜"])
    out["オッズの動きの見込み"] = cut(table["drift_full"], [-0.3, -0.1, 0.1, 0.3], ["大きく下がる", "下がる", "ほぼ同じ", "上がる", "大きく上がる"])
    out["勝つ確率"] = cut(table["pw"], [0.1, 0.2, 0.35, 0.5], ["〜10%", "〜20%", "〜35%", "〜50%", "50%〜"])
    out["能力と市場のずれ"] = cut(table["a_vs_market"], [-0.5, -0.15, 0.15, 0.5], ["市場がずっと高い", "市場が高い", "同じくらい", "能力が高い", "能力がずっと高い"])
    out["キャリア"] = cut(table["f_runs_before"], [3, 10, 30], ["〜3走", "〜10走", "〜30走", "31走〜"])
    out["年齢"] = cut(table["f_age"], [2, 3, 5], ["2歳", "3歳", "4〜5歳", "6歳〜"])
    out["中央から"] = table["f_from_jra"].fillna(0).astype(int).astype(str)
    out["遠征"] = table["f_visitor"].fillna(0).astype(int).astype(str)
    out["10分前からの動き"] = cut(table["m_move10"], [-0.15, -0.05, 0.05, 0.15], ["大きく売れた", "売れた", "ほぼ同じ", "売れなくなった", "大きく売れなくなった"])
    return out.astype(object).where(out.notna(), "不明").astype(str)          # 値の無い行は「不明」の区分にする


def families(table: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """もとにする買い方ごとの、買う馬の行（払戻 ``paid`` は 1 円あたり）。出走しなかった馬（返還）は除く。"""
    pool = table[table["pw"] >= 0.05]
    value = pool.loc[pool.groupby("race_id")["ev"].idxmax()]
    first = table.loc[table.groupby("race_id")["pw"].idxmax()]
    out = {"期待値がいちばん高い馬の単勝": value.assign(paid=value["win_payout"] / 100.0), "予想1位の単勝": first.assign(paid=first["win_payout"] / 100.0),
           "予想1位の複勝": first[first["m_field"] >= 5].assign(paid=first["place_payout"] / 100.0)}
    return {name: rows[rows["ran"]] for name, rows in out.items()}


def cells(rows: pd.DataFrame, keys: pd.DataFrame, names: tuple[str, ...]) -> pd.DataFrame:
    """条件の区分ごとの、点数・回収率・払戻の上位5件を除いた回収率。"""
    frame_ = pd.DataFrame({"paid": rows["paid"].to_numpy()})
    picked = keys.loc[rows.index, list(names)]
    key = picked[names[0]]
    for name in names[1:]:
        key = key + "・" + picked[name]
    frame_["key"] = key.to_numpy()
    grouped = frame_.groupby("key")["paid"]
    out = grouped.agg(n="size", total="sum").reset_index()
    top5 = grouped.apply(lambda values: values.nlargest(5).sum()).to_numpy()
    out["payback"] = out["total"] / out["n"]
    out["payback_without5"] = (out["total"] - top5) / (out["n"] - 5).clip(lower=1)
    out.insert(0, "condition", "×".join(names))
    return out


def main() -> None:
    common.lower_priority()
    offset = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    table = a14_marks.prepare(a16_strategies.prepare(frame.deck(offset, "作る＋選ぶ"), ("full",)), "full")
    table = table.rename(columns={"ev_full": "ev_full_"})          # a14 の ev（オッズの動き込み）を使う
    keys = conditions(table)
    names = list(keys.columns)
    wanted = [(name,) for name in names] + list(combinations(names, 2))
    records = []
    for family, rows in families(table).items():
        for period in ("作る", "選ぶ"):
            part = rows[frame.period_mask(rows["race_date"], period)]
            for group in wanted:
                found = cells(part, keys, group)
                found.insert(0, "family", family)
                found.insert(1, "period", period)
                records.append(found)
    every = pd.concat(records, ignore_index=True)
    every.to_parquet(common.DATA / f"segments-K{offset}.parquet", index=False)
    wide = every.pivot_table(index=["family", "condition", "key"], columns="period", values=["n", "payback", "payback_without5"]).dropna()
    wide.columns = [f"{value}_{period}" for value, period in wide.columns]
    wide = wide.reset_index()
    wide = wide[(wide["n_作る"] >= MIN_BUILD) & (wide["n_選ぶ"] >= MIN_CHECK)]
    out = [f"# 条件ごとの成績の総当たり（発走 {offset} 分前・予想 full）", "",
           f"条件 {len(names)} 個の、1つずつと2つの組み合わせ。作る期間 {MIN_BUILD} 点以上・選ぶ期間 {MIN_CHECK} 点以上の区分だけ数えた。最後の評価の期間は含めていない。", ""]
    for family, group in wide.groupby("family", sort=False):
        picked = group[group["payback_作る"] >= LINE]
        solid = picked[picked["payback_without5_作る"] >= 1.0]
        both = picked[picked["payback_選ぶ"] >= LINE]
        rows = [["全部の区分", f"{len(group):,}", common.pct(group["payback_選ぶ"].median()), common.pct((group["payback_選ぶ"] >= 1.0).mean()), common.pct((group["payback_選ぶ"] >= LINE).mean())],
                [f"作る期間で {LINE:.0%} 以上だった区分", f"{len(picked):,}", common.pct(picked["payback_選ぶ"].median()) if len(picked) else "－",
                 common.pct((picked["payback_選ぶ"] >= 1.0).mean()) if len(picked) else "－", common.pct((picked["payback_選ぶ"] >= LINE).mean()) if len(picked) else "－"],
                ["そのうち、作る期間で上位5件を除いても 100% 以上", f"{len(solid):,}", common.pct(solid["payback_選ぶ"].median()) if len(solid) else "－",
                 common.pct((solid["payback_選ぶ"] >= 1.0).mean()) if len(solid) else "－", common.pct((solid["payback_選ぶ"] >= LINE).mean()) if len(solid) else "－"]]
        out += [f"## {family}", "", common.table(["区分の集まり", "区分の数", "選ぶ期間の回収率の中央", "選ぶ期間で 100% 以上の割合", f"選ぶ期間で {LINE:.0%} 以上の割合"], rows), "",
                f"作る期間と選ぶ期間の両方で {LINE:.0%} 以上だった区分は {len(both):,} 個。偶然だけで残る数の見込みは "
                f"{len(picked) * (group['payback_選ぶ'] >= LINE).mean():.1f} 個（作る期間で拾った数 × 選ぶ期間で {LINE:.0%} 以上の区分の割合）。", ""]
        show = both.sort_values("payback_without5_選ぶ", ascending=False).head(25)
        out += [common.table(["条件", "区分", "作る期間の点数", "作る期間の回収率", "上位5件を除く", "選ぶ期間の点数", "選ぶ期間の回収率", "上位5件を除く "],
                             [[row["condition"], row["key"], f"{int(row['n_作る']):,}", common.pct(row["payback_作る"]), common.pct(row["payback_without5_作る"]),
                               f"{int(row['n_選ぶ']):,}", common.pct(row["payback_選ぶ"]), common.pct(row["payback_without5_選ぶ"])] for _, row in show.iterrows()]), ""]
        worst = group[(group["payback_作る"] <= 0.7) & (group["payback_選ぶ"] <= 0.7) & (group["condition"].str.count("×") == 0)].sort_values("payback_作る").head(12)
        out += ["損の出る条件（1つの条件で、両方の期間とも 70% 以下）:", "",
                common.table(["条件", "区分", "作る期間の点数", "作る期間の回収率", "選ぶ期間の点数", "選ぶ期間の回収率"],
                             [[row["condition"], row["key"], f"{int(row['n_作る']):,}", common.pct(row["payback_作る"]), f"{int(row['n_選ぶ']):,}", common.pct(row["payback_選ぶ"])]
                              for _, row in worst.iterrows()]), ""]
    (common.REPORTS / "25-条件ごとの成績の総当たり.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(line for line in out if not line.startswith("| ") or "区分" in line)[:5000])


if __name__ == "__main__":
    main()
