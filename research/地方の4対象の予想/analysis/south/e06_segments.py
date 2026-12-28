"""レースの区分（一般・特別・準重賞・重賞・新馬・2歳・3歳・古馬・最下級・最上級 など）で、単勝1点の成績が違うか・違いが続くか。

- いちばん良かった形（12 分前・期待値の線）の買い目を、区分ごとに半年4つで数える。
- 「続くか」: 作る期間の回収率の順と、選ぶ期間の回収率の順のつながり（順位の相関）と、区分に差が無いとしたときの散らばりとの比べ（買い目を区分の間で混ぜ直す）。
- 上限の側（確定オッズ・2022 年〜）の区分ごとの成績も、同じ表に入れる。
出力は south/06-レースの区分.md。
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import setup

import base
import bench
import common


def segments(races: pd.DataFrame) -> pd.DataFrame:
    """1行1レースの、区分の印（重なってよい）。"""
    text, name = races["condition"].fillna(""), races["name"].fillna("")
    old = races["age_code"].isin(["13", "14", "49"])
    clock = pd.to_numeric(races["post_time"], errors="coerce")
    has = text.str.contains
    out = {
        "重賞（地方）": races["grade"].isin(["P", "Q", "R", "S"]), "準重賞": races["grade"] == "T", "特別（格の符号 E）": races["grade"] == "E", "一般（符号なし・名前なし）": (races["grade"] == "") & (name == ""),
        "新馬": has("新馬"), "2歳（新馬を除く）": (races["age_code"] == "11") & ~has("新馬"), "3歳": races["age_code"] == "12", "古馬": old,
        "古馬 A・B": old & has("[ＡＢ][１２３]"), "古馬 C1": old & has("Ｃ１"), "古馬 C2": old & has("Ｃ２"), "古馬 C3（最下級）": old & has("Ｃ３"), "最上級（A・OP）": old & has("Ａ[１２]|ＯＰ"),
        "選抜・選定": has("選抜|選定"), "昼（17時より前）": clock < 1700, "ナイター": clock >= 1700, "最終レース": races["race_no"] == races.groupby(["date", "venue"])["race_no"].transform("max"),
        "9頭以下": races["starters"] <= 9, "10〜11頭": races["starters"].between(10, 11), "12頭以上": races["starters"] >= 12,
        "1300m以下": races["distance"] < 1300, "1400〜1500m": races["distance"].between(1300, 1549), "1600m以上": races["distance"] >= 1550,
        "良": races["going_dirt"] == "1", "稍重〜不良": races["going_dirt"].isin(["2", "3", "4"]),
        "浦和": races["venue"] == "42", "船橋": races["venue"] == "43", "大井": races["venue"] == "44", "川崎": races["venue"] == "45",
    }
    return pd.DataFrame({key: np.asarray(value, dtype=bool) for key, value in out.items()}, index=races["race_id"])


def spread(flags: pd.DataFrame, paid: pd.Series, minimum: int = 30) -> float:
    """区分ごとの回収率の散らばり（標準偏差）。"""
    values = [paid[flags[name].to_numpy()].mean() for name in flags if flags[name].sum() >= minimum]
    return float(np.std(values))


def main() -> None:
    common.lower_priority()
    table = bench.load(12)
    table["v"] = table["p_close"] * table["win"] * np.exp(table["drift_win"].clip(-1.5, 1.5))
    best = bench.best_of(table, "v")
    marks, lines = segments(bench.races()), []
    chosen = best[best["value"] >= bench.line_for(best, 0.30)].dropna(subset=["paid"])
    flags = marks.reindex(chosen["race_id"]).reset_index(drop=True)
    chosen = chosen.reset_index(drop=True)
    build = (chosen["race_date"] < setup.PERIODS["作る"][1]).to_numpy()
    pairs = []
    for name in marks:
        part = chosen[flags[name].to_numpy()]
        halves = bench.spans(part, setup.HALVES)
        both = bench.spans(part, setup.PERIODS)
        lines.append([name, *[f"{common.pct(stats['回収率'], 0)}（{stats['点']}）" for stats in halves.values()], *[common.pct(stats["回収率"]) for stats in both.values()], *[common.pct(stats["除5"]) for stats in both.values()]])
        if min(stats["点"] for stats in both.values()) >= 30:
            pairs.append([stats["回収率"] for stats in both.values()])
    link = pd.DataFrame(pairs).corr(method="spearman").iloc[0, 1]
    rng = np.random.default_rng(1228)
    notes = []
    for title, mask in (("作る", build), ("選ぶ", ~build)):
        paid, some = chosen.loc[mask, "paid"].reset_index(drop=True), flags[mask].reset_index(drop=True)
        shuffled = [spread(some, pd.Series(rng.permutation(paid.to_numpy()))) for _ in range(300)]
        notes.append(f"{title}: 区分の間の散らばり {spread(some, paid) * 100:.1f} ポイント・区分に差が無いとしたときの散らばり {np.mean(shuffled) * 100:.1f}（95% 点 {np.quantile(shuffled, 0.95) * 100:.1f}）")
    text = common.table(["区分", *setup.HALVES, "作る", "選ぶ", "作る（上位5件を除く）", "選ぶ（上位5件を除く）"], lines)
    summary = "\n".join([f"- 作る期間と選ぶ期間の、区分の順位のつながり: {link:+.2f}（{len(pairs)} 区分。0 はつながり無し）", *[f"- {note}" for note in notes]])
    (setup.OUT / "06-レースの区分.md").write_text(f"# レースの区分ごとの成績（12 分前・購入率 30% の線・単勝1点。かっこは点数）\n\n{summary}\n\n{text}\n", encoding="utf-8", newline="\n")
    print(summary, text, sep="\n")


if __name__ == "__main__":
    sys.exit(main())
