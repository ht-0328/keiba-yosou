"""試した形を、良くないものも全部 1 つの表（試した方式.csv）にまとめる。数え直しはしない。

    uv run python "research/地方の4対象の予想/analysis/pools/c09_trials.py"

- 元: c07（期待値の線）・c11（単勝1点）・c12（隣どうしの組）・c13（隣どうしを入れる・入れない）・c06（枠と馬番の選び方）・c16（同じことを買う時刻の見込みだけで）・c08（券種とオッズ帯）・c15（枠の買い方）。
- 幅は、c15 は開催日ごとの組み直し（report）、ほかは標準誤差の ±1.96 倍。確定オッズで選んだものは、ひとことに「参考（買えない）」と書く。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pool_paths  # noqa: E402

COLUMNS = ["対象", "分前", "形", "期間", "点数", "的中", "回収率", "幅の下", "幅の上", "上位5件を除く", "ひとこと"]
REFERENCE = "参考（買えない。確定オッズで選んだ）"
OLD = "参考（10分前。発表が届くまでの4分を引くと買えない）"


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(pool_paths.REPORT / name, encoding="utf-8-sig")


def remark(final: pd.Series, minutes: pd.Series) -> np.ndarray:
    return np.select([final, minutes == 10], [REFERENCE, OLD], "")


def finished(table: pd.DataFrame, shape: pd.Series, hits: str) -> pd.DataFrame:
    """共通の列にそろえる。"""
    out = table.assign(形=shape, 的中=table[hits])
    if "幅の下" not in out:
        out["幅の下"], out["幅の上"] = out["回収率"] - 1.96 * out["標準誤差"], out["回収率"] + 1.96 * out["標準誤差"]
    return out[COLUMNS]


def by_value() -> pd.DataFrame:
    table = pd.concat([pd.read_parquet(path) for path in sorted(pool_paths.DATA.glob("value-*.parquet"))], ignore_index=True)
    table["ひとこと"] = remark(table["オッズ"].str.contains("参考"), table["分前"])
    return finished(table, table["券種"] + "・" + table["確率"] + "・" + table["オッズ"] + "・期待値" + table["線"].astype(str) + "以上・" + table["買い方"], "当たり")


def by_win() -> pd.DataFrame:
    parts = [read(path.name).assign(分前=int(path.stem.split("-K")[1])) for path in sorted(pool_paths.REPORT.glob("確定と買う時刻の比べ-K*.csv"))]
    table = pd.concat(parts, ignore_index=True)
    table["ひとこと"] = remark(table["予想"].str.contains("参考"), table["分前"])
    return finished(table, "単勝1点・" + table["予想"] + "・期待値の上位" + (table["購入率の線"] * 100).astype(int).astype(str) + "%のレース", "当たり")


def by_frames() -> pd.DataFrame:
    table = pd.concat([read(path.name) for path in sorted(pool_paths.REPORT.glob("枠の買い方-K*.csv"))], ignore_index=True)
    table = table.assign(点数=(table["購入額"] / 100).astype(int), 幅の下=table["95%の幅の下"], 幅の上=table["95%の幅の上"], 上位5件を除く=table["払戻の上位5件を除いた回収率"], ひとこと="材料＋市場の確率。的中はレースの数")
    return finished(table, table["券種の形"] + "・期待値" + table["線"].astype(str) + "以上・1レース" + table["点数の上限"].astype(str) + "点まで", "的中レース")


def by_neighbors() -> pd.DataFrame:
    parts = []
    for path in sorted(pool_paths.REPORT.glob("隣どうしの効き-K*.csv")):
        table = read(path.name)
        for name in ("入れる", "入れない"):
            parts.append(table.assign(形="市場だけの確率・" + table["券種"] + "・期待値の順に" + table["点数/レース"].astype(str) + "点・隣どうしの上乗せを" + name, 回収率=table[name], ひとこと="差の標準誤差 " + table["差の標準誤差"].round(3).astype(str)))
    table = pd.concat(parts, ignore_index=True)
    return table.assign(ひとこと=np.where(table["分前"] == 10, OLD, table["ひとこと"])).reindex(columns=COLUMNS)


def by_bands() -> pd.DataFrame:
    """隣どうしの組（c12）と、オッズ・人気の帯（c08）。"""
    near = read("隣どうしの組.csv")
    near = near.assign(分前=14, ひとこと=remark(near["オッズの時刻"].str.contains("参考"), pd.Series(14, index=near.index)), 点数=near["組の数"])
    near = finished(near, near["券種"] + "・隣どうし" + near["隣どうしの数"].astype(str) + "・" + near["オッズの時刻"] + near["帯"], "当たり")
    band = read("損の小ささ.csv")
    band = band.assign(分前=14, ひとこと=remark(band["オッズの時刻"].str.contains("参考"), pd.Series(14, index=band.index)), 点数=band["組の数"])
    return pd.concat([near, finished(band, band["券種"] + "・全部の組・" + band["オッズの時刻"] + "の" + band["切り口"] + band["帯"], "当たり")])


def by_switch() -> pd.DataFrame:
    """枠と馬番の選び方（c06）。"""
    table = read("枠の研究.csv")
    base_name = "同じ決着を" + table["枠"] + "か馬番で・" + table["組の形"] + "・" + table["合成オッズの帯"] + "・"
    rules = {"いつも馬番": "", "いつも枠": "", "高いほう（確定を知っていた場合）": REFERENCE, "同じ組・見込みで選ぶ": "帯は確定の馬番オッズで切った（枠が良く見える）"}
    parts = [table.assign(分前=14, 形=base_name + rule, 点数=table["組の数"], 的中=table["当たり"], 回収率=table[rule], ひとこと=note) for rule, note in rules.items()]
    return pd.concat(parts).dropna(subset=["回収率"]).reindex(columns=COLUMNS)


def by_rule() -> pd.DataFrame:
    """枠か馬番かの決まり（c16。買う時刻の見込みだけで選ぶ）。"""
    table = read("枠の選び方.csv")
    note = "いつも馬番との差 " + (table["回収率の差"] * 100).round(1).astype(str) + "±" + (table["差の標準誤差"] * 100).round(1).astype(str) + " ポイント"
    return table.assign(分前=14, 形="同じ決着を" + table["枠"] + "か馬番で・" + table["組の形"] + "・見込み" + table["見込みの帯"] + "・" + table["決まり"], 点数=table["組の数"], 的中=table["当たり"], 回収率=table["回収率・決まり"], ひとこと=note).reindex(columns=COLUMNS)


def main() -> None:
    table = pd.concat([by_frames(), by_win(), by_value(), by_neighbors(), by_rule(), by_switch(), by_bands()], ignore_index=True)
    table.to_csv(pool_paths.REPORT / "試した方式.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    print(len(table), table.groupby(["対象", "期間"]).size().unstack(), table[["対象", "分前", "形"]].drop_duplicates().shape)


if __name__ == "__main__":
    main()
