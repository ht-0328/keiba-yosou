"""先生のモデルの比べ（確定オッズに当てたとき）: 全場の共通／南関東の共通／南関東を重く／競馬場ごと／共通＋競馬場の補正／共通＋距離の補正／平均。

物差しは勝ち馬の対数尤度（1レースあたり）。共通との差を、レースごとの差の標準誤差で割ったものも出す。どの形を使うかは「2022〜2024 年前半」と「作る」で決め、「選ぶ」では確かめるだけ。
出力は south/03-モデルの比べ.md。
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import setup

import a21_softmax
import base
import common
import teach

SPANS = {"2022年": ("2022-01-01", "2023-01-01"), "2023年": ("2023-01-01", "2024-01-01"), "24年前半": ("2024-01-01", "2024-07-01"), **setup.PERIODS}


def table() -> pd.DataFrame:
    races = pd.read_parquet(base.DATA / "races.parquet")
    ids = set(races.loc[(races["target"] == setup.TARGET) & (races["date"] >= "2022-01-01") & (races["date"] < base.FINAL_FROM), "race_id"])
    rows = pd.read_parquet(common.FEATURES, columns=["race_id", "horse_no", "race_date", "venue", "ran", "finish", "win_odds"], filters=[("year", ">=", 2022)])
    rows = rows[rows["race_id"].isin(ids) & rows["ran"] & (rows["win_odds"] > 0)]
    rows["won"] = (rows["finish"] == 1).astype(int)
    rows = rows[rows.groupby("race_id")["won"].transform("sum") == 1]
    raw = pd.concat([pd.read_parquet(common.DATA / f"teacher-variants-{year}.parquet") for year in range(2022, 2027)])
    rows = rows.merge(raw[["race_id", "horse_no", *[f"s{seed}" for seed in range(1, 6)]]], on=["race_id", "horse_no"])
    forms: dict[str, list[pd.DataFrame]] = {}
    for path in sorted(teach.RAW.glob("*.parquet")):
        name = path.stem if path.stem.startswith("fix") else ("alone" if path.stem.startswith("alone") else path.stem.split("-")[0]) + "-" + path.stem.rsplit("-", 1)[1]
        some = pd.read_parquet(path)
        forms.setdefault(name, []).append(some.rename(columns={some.columns[-1]: name}))
    for name, parts in forms.items():
        if not name.startswith("all"):
            rows = rows.merge(pd.concat(parts), on=["race_id", "horse_no"], how="left")
    rows["lm"] = np.log((1 / rows["win_odds"]) / (1 / rows["win_odds"]).groupby(rows["race_id"]).transform("sum"))
    return rows.sort_values(["race_date", "race_id", "horse_no"]).reset_index(drop=True)


def log_p(rows: pd.DataFrame, raw: np.ndarray) -> pd.Series:
    """勝ち馬に付けた確率の対数（レースごと）。"""
    p = a21_softmax.group_softmax(raw + rows["lm"].to_numpy(float), a21_softmax.race_starts(rows["race_id"]))
    won = (rows["won"] == 1).to_numpy()
    return pd.Series(np.log(np.clip(p[won], 1e-9, None)), index=rows.loc[won, "race_date"])


def main() -> None:
    common.lower_priority()
    rows = table()
    seeds = [f"s{seed}" for seed in range(1, 6)]
    base_raw = rows[seeds].mean(axis=1).to_numpy(float)
    mean = {form: rows[names].mean(axis=1).to_numpy(float) for form in ("south", "heavy", "alone") if (names := [name for name in rows if name.startswith(f"{form}-")])}
    ways = {"市場だけ": np.zeros(len(rows)), "全場の共通（5つの種の平均）": base_raw, "全場の共通（種 1 だけ）": rows["s1"].to_numpy(float)}
    ways.update({f"{title}": mean[form] for form, title in (("south", "南関東4場の共通"), ("heavy", "全場・南関東を3倍に重く（種 1 だけ）"), ("alone", "競馬場ごとに独立")) if form in mean})
    for kind in ("場", "距離"):
        if f"fix-{kind}" in rows:
            ways[f"共通＋{'競馬場' if kind == '場' else '距離'}の補正"] = base_raw + rows[f"fix-{kind}"].to_numpy(float)
    if "south" in mean:
        ways["全場の共通と南関東の共通の平均"] = (base_raw + mean["south"]) / 2
        ways["共通 0.7・南関東 0.3"] = base_raw * 0.7 + mean["south"] * 0.3
    if "heavy" in mean and "south" in mean:
        ways["共通・重く・南関東の平均"] = (base_raw + mean["heavy"] + mean["south"]) / 3
    if "alone" in mean and "south" in mean:
        ways["共通・南関東・競馬場ごとの平均"] = (base_raw + mean["south"] + mean["alone"]) / 3
    for shrink in (0.6, 0.8, 1.2):
        ways[f"共通のずれを {shrink} 倍"] = base_raw * shrink
    ground, lines = log_p(rows, base_raw), []
    for title, raw in ways.items():
        found, cells = log_p(rows, np.where(np.isfinite(raw), raw, np.nan)), []
        for first, end in SPANS.values():
            mask = (found.index >= first) & (found.index < end)
            gap = found[mask].to_numpy() - ground[mask].to_numpy()
            good = np.isfinite(gap)
            cells += [f"{found[mask].mean():.4f}" if good.all() else "－", f"{gap.mean() * 1000:+.1f}（{gap.mean() / (gap.std() / len(gap) ** 0.5 + 1e-12):+.1f}）" if good.all() else "－"]
        lines.append([title, *cells])
    text = common.table(["形", *[f"{name}{what}" for name in SPANS for what in ("", " 差×1000（÷標準誤差）")]], lines)
    (setup.OUT / "03-モデルの比べ.md").write_text("# 先生のモデルの比べ（確定オッズに当てた勝ち馬の対数尤度）\n\n" + text + "\n", encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    sys.exit(main())
