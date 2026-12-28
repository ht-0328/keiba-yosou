"""上限の予想（a30）に入れる能力の予想の種類を増やすと、確定の市場に足せるものが増えるか。

    uv run python "research/地方の予想の作り直し/analysis/a39_ability_sets.py" 2022 2023

学びを移した予想（a32）は、上限の予想より良くはならない。a36 で「作り方」を変えても上限は上がらなかったので、ここでは「材料」の側を増やす。
今の材料は LightGBM の 1着・3着以内・2着以内の3種類。これに、出来上がっている別の種類の能力の予想を足す。

- 足す種類: 順位学習（ability-lgb_rank）・共通＋競馬場別補正（data/venue/models-ability.parquet の D）・XGBoost（ability-xgb_win）・CatBoost（ability-cat_win）。無いものは飛ばす。
- 採る決まり（見る前に決めた）: 2022〜2023 年の勝ち馬の対数尤度が、レースごとの差の平均 ÷ その標準誤差 で 2 を超えて良くなり、年ごとにも両方良いこと。回収率では選ばない。
- 年 Y のレースは、Y より前の年だけで学んだモデルで当てる。乱数の種 1・2 の平均どうしを比べる（1回の学びのぶれを小さくする）。
作る期間・選ぶ期間・最後の評価の期間は読まない（引数は 2022・2023 年だけを受け付ける）。
出力は data/teacher-abilities-<年>.parquet と reports/地方の予想の作り直し/39-能力の予想の種類を増やす.md。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import a21_softmax  # noqa: E402
import a30_teacher_full as teacher  # noqa: E402
import a36_teacher_variants as variants  # noqa: E402
import common  # noqa: E402

YEARS = (2022, 2023)
SEEDS = (1, 2)
#: 足す能力の予想: 名前 → (ファイル, 出力の列)
SOURCES = {
    "rank": ("ability-lgb_rank.parquet", "score"),
    "venue": ("venue/models-ability.parquet", "raw_D"),
    "xgb": ("ability-xgb_win.parquet", "score"),
    "cat": ("ability-cat_win.parquet", "score"),
}
TITLES = {"rank": "順位学習", "venue": "共通＋競馬場別補正", "xgb": "XGBoost", "cat": "CatBoost"}


def available() -> list[str]:
    return [name for name, (file, _) in SOURCES.items() if (common.DATA / file).exists()]


def attach(table: pd.DataFrame, name: str) -> tuple[pd.DataFrame, list[str]]:
    """能力の予想を1種類足す（値・レースの中の平均との差・レースの中の順位。a30 と同じ3つの形）。"""
    file, column = SOURCES[name]
    extra = pd.read_parquet(common.DATA / file, columns=["race_id", "horse_no", column]).rename(columns={column: f"a_{name}"})
    out = table.merge(extra, on=["race_id", "horse_no"], how="left")
    key = f"a_{name}"
    out[f"{key}_c"] = out[key] - out.groupby("race_id")[key].transform("mean")
    out[f"{key}_rank"] = out.groupby("race_id")[key].rank(ascending=False, method="first")
    return out, [key, f"{key}_c", f"{key}_rank"]


def sets(names: list[str]) -> dict[str, list[str]]:
    """比べる組: 今のまま・1種類ずつ足す・全部足す。"""
    out = {"今の3種類": []} | {f"＋{TITLES[name]}": [name] for name in names}
    return out | ({"＋全部": list(names)} if len(names) > 1 else {})


def winner_log(part: pd.DataFrame, raw: np.ndarray) -> pd.Series:
    """レースごとの、勝ち馬に付けた確率の対数。``part`` はレースの順に並んでいること。"""
    p = a21_softmax.group_softmax(raw + part["m_log_prob"].to_numpy(dtype=float), a21_softmax.race_starts(part["race_id"]))
    won = part["won"].to_numpy() == 1
    return pd.Series(np.log(np.clip(p[won], 1e-6, None)), index=part.loc[won, "race_id"].to_numpy())


def gain(new: pd.Series, base: pd.Series) -> tuple[float, float]:
    """レースごとの対数尤度の差の平均と、平均 ÷ 標準誤差。"""
    diff = (new - base).dropna()
    return float(diff.mean()), float(diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)))) if len(diff) > 1 and diff.std(ddof=1) > 0 else 0.0


def scores(table: pd.DataFrame, features: list[str], groups: dict[str, list[str]], columns: dict[str, list[str]], year: int) -> pd.DataFrame:
    """``year`` のレースの、組ごとの「市場からのずれ」（種の平均）。"""
    started = time.perf_counter()
    train, part = table[table["year"] < year], table[table["year"] == year]
    base_rows = int((table["year"] <= variants.BASE_YEAR).sum())
    trees = max(30, int(round(variants.BEST_TREES * (len(train) / base_rows) ** 0.5)))
    out = part[["race_id", "horse_no"]].copy()
    for title, names in groups.items():
        used = features + [column for name in names for column in columns[name]]
        out[title] = np.mean([variants.fit(train, used, trees, {"seed": seed}, 0.0).predict(part[used], raw_score=True) for seed in SEEDS], axis=0)
        print(f"{year} {title}: 木 {trees} 本（{time.perf_counter() - started:.0f} 秒）", flush=True)
    return out


def main() -> None:
    common.lower_priority()
    years = [int(arg) for arg in sys.argv[1:] if arg.isdigit()] or list(YEARS)
    if set(years) - set(YEARS):
        raise SystemExit("2022・2023 年だけを受け付けます（あとの年の成績では選ばない）")
    names = available()
    table, features = teacher.load(f"{max(years) + 1}-01-01")
    columns = {}
    for name in names:
        table, columns[name] = attach(table, name)
    table = table.sort_values(["race_date", "race_id", "horse_no"]).reset_index(drop=True)
    groups = sets(names)
    logs: dict[str, dict[int, pd.Series]] = {title: {} for title in groups}
    for year in years:
        raws = scores(table, features, groups, columns, year)
        raws.to_parquet(common.DATA / f"teacher-abilities-{year}.parquet", index=False)
        part = table[table["year"] == year]
        for title in groups:
            logs[title][year] = winner_log(part, raws[title].to_numpy(dtype=float))
    base = "今の3種類"
    rows = []
    for title in groups:
        joined = pd.concat(logs[title].values())
        mean, ratio = gain(joined, pd.concat(logs[base].values()))
        each = [f"{gain(logs[title][year], logs[base][year])[0]:+.4f}" for year in years]
        rows.append([title, f"{joined.mean():.4f}", "－" if title == base else f"{mean:+.4f}", "－" if title == base else f"{ratio:+.1f}", *(["－"] * len(years) if title == base else each)])
    head = ["能力の予想の組", "勝ち馬の対数尤度", "今との差", "差 ÷ 標準誤差", *[f"{year} 年の差" for year in years]]
    out = ["# 能力の予想の種類を増やす（単勝の上限・2022〜2023 年）", "",
           "確定の市場を出発点に材料を全部足す予想（a30）に、別の種類の能力の予想を足した。乱数の種 1・2 の平均どうしの比べ。",
           "採るのは、差 ÷ 標準誤差 が 2 を超え、年ごとにも両方良いものだけ（見る前に決めた）。", "", common.table(head, rows), ""]
    (common.REPORTS / "39-能力の予想の種類を増やす.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
