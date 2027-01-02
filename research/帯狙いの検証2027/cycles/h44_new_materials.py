"""入口 H44 の下ごしらえ: 新しい材料の5系統（強さと対戦・馬場傾向・展開とコース・調教の比べ・時計）を作って、学習用の表の行にそろえる。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h44_new_materials.py          # 作ってとっておく（約 20分）
    uv run python research/帯狙いの検証2027/cycles/h44_new_materials.py --audit  # 未来を消す試験（無作為の6レース・5系統。約 30分）

- 元になる表は、元DB の写しから取り出した ``cache/研究用の元データ/``（研究の最後の日まで。取り出しは通知の止まっている時間に1回だけ）。
- どの材料も、そのレースの発走の 25分前までに結果の出ているレースだけから作る（同じ日の先のレースは馬場傾向だけが使う）。
- スピード指数は、当てる年ごとに、前の年の終わりまでのレースで基準を当てはめ直した版を使う。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/cache/H44-新しい材料.parquet``（部品ごとの途中の表も同じ場所）
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))

from 共通.ability.ability_builder import AbilityBuilder  # noqa: E402
from 共通.ability.ability_settings import AbilitySettings  # noqa: E402
from 共通.ability.speed_figure import FIGURE  # noqa: E402

from 帯狙いの検証2027.analysis.paths import CACHE, OUT  # noqa: E402
from 帯狙いの検証2027.cycles import bias_materials, pace_course_materials, rating_materials, speed_materials, training_materials  # noqa: E402
from 帯狙いの検証2027.cycles.common_table import common_table  # noqa: E402
from 帯狙いの検証2027.cycles.full_speed import full_speed  # noqa: E402
from 帯狙いの検証2027.cycles.material_runs import SOURCE, blinded, prepared, research_runs  # noqa: E402
from 帯狙いの検証2027.cycles.research_period import check_research_dates  # noqa: E402

FILE = "H44-新しい材料.parquet"
#: 系統の名前 → その系統だけの列。
NEW_FAMILIES = {"強さ": list(rating_materials.COLUMNS), "馬場": list(bias_materials.COLUMNS), "展開コース": list(pace_course_materials.COLUMNS),
                "調教比べ": list(training_materials.COLUMNS), "時計": list(speed_materials.COLUMNS)}
#: スピード指数を当てはめ直す年（その年の走の材料は、前の年の終わりまでで当てはめた版から作る）。
FIGURE_YEARS = tuple(range(2017, 2027))
_KEYS = ["race_id", "horse_no"]
_BUILDERS = {"強さ": rating_materials.rating_materials, "馬場": bias_materials.bias_materials, "展開コース": pace_course_materials.pace_course_materials}
_AUDIT_RACES, _AUDIT_SEED = 6, 20270102


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    full_speed()
    if "--audit" in sys.argv[1:]:
        audit()
        return
    runs = research_runs()
    parts = [runs[_KEYS]]
    for name, builder in _BUILDERS.items():
        parts.append(_kept(name, lambda builder=builder: builder(runs)))
    parts.append(_kept("時計", lambda: walk_forward_speed(runs, figure_source())))
    table = pd.concat(parts, axis=1)
    horses, features, _ = common_table()
    rows = horses[["race_id", "no"]].rename(columns={"no": "horse_no"}).merge(table, on=_KEYS, how="left")
    rows = pd.concat([rows, training_rows(horses, features, runs)], axis=1)
    rows.rename(columns={"horse_no": "no"}).to_parquet(CACHE / FILE, index=False)
    print({"行": len(rows), "列": len(rows.columns) - 2, "材料の見つからない行": int(rows["強さ"].isna().sum())})


def new_materials() -> pd.DataFrame:
    """学習用の表（``common_table``）と同じ行の並びの、新しい材料の表（列: race_id・no と ``NEW_FAMILIES`` の列）。"""
    return pd.read_parquet(CACHE / FILE)


def figure_source() -> pd.DataFrame:
    """スピード指数の元になる出走の表（本体の ``RunSource`` が読んだ形。研究の最後の日まで）。"""
    source = pd.read_parquet(SOURCE / "指数の元の出走.parquet")
    check_research_dates(source["race_date"], "指数の元の出走の表")
    return source


def walk_forward_speed(runs: pd.DataFrame, source: pd.DataFrame) -> pd.DataFrame:
    """当てる年ごとに、前の年の終わりまでで当てはめ直したスピード指数から、その年の走の時計の材料を作る（最初の年より前の走は、最初の版で作る）。"""
    years = runs["date"].dt.year.to_numpy()
    out = pd.DataFrame(np.nan, index=runs.index, columns=list(speed_materials.COLUMNS))
    for year in FIGURE_YEARS:
        figures = figures_until(source, pd.Timestamp(year=year - 1, month=12, day=31))
        used = runs[years <= year]
        figure = used[_KEYS].merge(figures, on=_KEYS, how="left")[FIGURE].to_numpy(dtype=float)
        part = speed_materials.speed_materials(used, figure)
        keep = (used["date"].dt.year.to_numpy() == year) | ((year == FIGURE_YEARS[0]) & (used["date"].dt.year.to_numpy() < year))
        out.loc[part.index[keep]] = part[keep].to_numpy()
        print({"スピード指数を当てはめた最後の日": f"{year - 1}-12-31", "その年の走": int((used["date"].dt.year.to_numpy() == year).sum())}, flush=True)
    return out


def figures_until(source: pd.DataFrame, until: pd.Timestamp) -> pd.DataFrame:
    """``until`` までのレースで基準を当てはめたスピード指数（列: race_id・horse_no・スピード指数。全部の走に付く）。"""
    result = AbilityBuilder(AbilitySettings(pedigree=()), until).build(source.assign(race_date=pd.to_datetime(source["race_date"])))
    return result.runs[["race_id", "horse_no", FIGURE]]


def training_rows(horses: pd.DataFrame, features: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    """学習用の表の行の並びの、調教の比べの材料（同じ馬の、その走より前の走の調教と着順から作る）。"""
    keys = horses[["race_id", "no", "date"]].rename(columns={"no": "horse_no"}).reset_index(drop=True)
    table = keys.merge(runs[[*_KEYS, "horse_id", "when", "finish"]], on=_KEYS, how="left")
    table = pd.concat([table, features[list(training_materials.METRICS)].reset_index(drop=True)], axis=1)
    ordered = table.sort_values(["when", "race_id", "horse_no"], kind="stable")
    ordered = ordered[ordered["horse_id"].notna()]
    return training_materials.training_materials(ordered).reindex(table.index)


def audit() -> None:
    """未来を消す試験: 無作為のレースごとに、その時点で見えていた表から5系統の材料を作り直して、全部の表から作った値と完全に同じか（1ビットも違わないか）を見る。

    小さい差も許さない。前の走の合計を「累計 − 今回の値」で出すと、丸めの誤差に今回の結果が残る（差は 1e-14 ほど）。木のモデルはそれを読める。
    """
    raw = pd.read_parquet(SOURCE / "出走.parquet")
    races = pd.read_parquet(SOURCE / "レース.parquet")
    races["race_id"] = races["y"] + races["md"] + races["venue_code"] + races["kai"] + races["nichi"] + races["race_no"].str.zfill(2)
    raw["post"] = raw["race_id"].map(races.drop_duplicates("race_id").set_index("race_id")["post"])
    runs, source = prepared(raw), figure_source()
    horses, features, _ = common_table()
    full = {name: builder(runs) for name, builder in _BUILDERS.items()}
    full["時計"] = walk_forward_speed(runs, source)
    full_training = training_rows(horses, features, runs)
    candidates = runs.loc[(runs["date"] >= "2018-01-01") & (runs["race_no"] >= 3) & runs["race_id"].isin(set(horses["race_id"])), "race_id"].unique()
    rows = []
    for race_id in np.random.default_rng(_AUDIT_SEED).choice(candidates, size=_AUDIT_RACES, replace=False):
        cut = prepared(blinded(raw, race_id))
        seen, blind = (runs["race_id"] == race_id).to_numpy(), (cut["race_id"] == race_id).to_numpy()
        parts = {name: (builder(cut)[blind], full[name][seen]) for name, builder in _BUILDERS.items()}
        figures = figures_until(source, pd.Timestamp(year=int(race_id[:4]) - 1, month=12, day=31))
        figure = cut[_KEYS].merge(figures, on=_KEYS, how="left")[FIGURE].where(cut["finish"].notna().to_numpy()).to_numpy(dtype=float)
        parts["時計"] = (speed_materials.speed_materials(cut, figure)[blind], full["時計"][seen])
        in_table = (horses["race_id"] == race_id).to_numpy()
        parts["調教比べ"] = (training_rows(horses, features, cut)[in_table], full_training[in_table])
        for name, (again, before) in parts.items():
            changed = [column for column in before.columns
                       if not np.array_equal(again[column].to_numpy(dtype=float), before[column].to_numpy(dtype=float), equal_nan=True)]
            rows.append({"開催日": race_id[:8], "系統": name, "馬": len(before), "列": len(before.columns), "値の変わった列": "、".join(changed) or "なし"})
            print(rows[-1], flush=True)
    table = pd.DataFrame(rows)
    text = ["# 新しい材料の、未来を消す試験", "",
            "そのレースの発走の 25分前より後のレースの結果の列を消し、その日より後のレースを消した表から5系統の材料を作り直して、全部の表から作った値と比べた。",
            "比べ方は「完全に同じ」（小さい差も許さない）。", "",
            f"試したレース {_AUDIT_RACES}・値の変わった組み合わせ **{int((table['値の変わった列'] != 'なし').sum())}**", "", table.to_markdown(index=False), ""]
    (OUT / "研究" / "H44-新しい材料の未来を消す試験.md").write_text("\n".join(text), encoding="utf-8")
    raise SystemExit(1 if (table["値の変わった列"] != "なし").any() else 0)


def _kept(name: str, build) -> pd.DataFrame:
    """途中の表をとっておく（作り直すときは、とっておいた表を消す）。"""
    path = CACHE / f"H44-材料_{name}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    table = build()
    table.to_parquet(path, index=False)
    print({"作った系統": name, "列": len(table.columns)}, flush=True)
    return table


if __name__ == "__main__":
    main()
