"""隣どうしの馬番が続けて来やすい分を、2016〜2023 年だけで決める（data/near.json）。水分・当日の内外の傾向・年で変わるかも見る。

2着の段: 1着の馬との馬番の差 1・2・3。3着の段: 1着の馬との差と、2着の馬との差（同じ重みを足す）。土台は確定の単勝の割合（対数）で、その重みも一緒に決める。
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

import runs
import ability
import common
import linear
import stage2

DISTANCES = (1, 2, 3)


def rows_of(table: pd.DataFrame, place: int) -> pd.DataFrame:
    return stage2.with_distance(ability.stages(table[table["share"].notna()], (place,)), table, place)


def fit(rows: pd.DataFrame, names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    x, label, starts = rows[names].to_numpy(dtype=float), rows["y"].to_numpy(), ability.starts_of(rows["race_id"].to_numpy())
    weight = linear.fit_choice(x, label, starts, np.zeros(len(names)), 1.0)
    p = ability.softmax(x @ weight, starts)
    group = np.repeat(np.arange(len(starts)), np.diff(np.append(starts, len(p))))
    mean = np.stack([np.bincount(group, p * x[:, at]) for at in range(x.shape[1])], axis=1)
    error = np.sqrt(np.diag(np.linalg.inv(((x - mean[group]) * p[:, None]).T @ (x - mean[group]))))
    return weight, error


def main() -> None:
    common.lower_priority()
    table = pd.read_parquet(runs.DATA / "features.parquet", columns=["race_id", "horse_no", "date", "place", "abnormal", "share", "water", "day_bias", "heads", "month", "level"])
    table = table[(table["date"] < "2024-01-01")]
    table["ls"] = np.log(table["share"].clip(lower=1e-3))
    base_names, saved, lines = ["ls", *[f"near{at}" for at in DISTANCES]], {}, []
    for place in (2, 3):
        rows = rows_of(table, place)
        weight, error = fit(rows, base_names)
        dry = rows["water"] < stage2.DRY
        saved[str(place)] = {name: [round(float(value), 4) for value in fit(rows[mask], base_names)[0][1:]] for name, mask in (("乾いた馬場", dry), ("ふつう", ~dry))}
        lines.append((f"{place}着", "全部", weight.round(3).tolist(), error.round(3).tolist()))
        wet, bias, year = rows["water"], rows["day_bias"].abs(), rows["date"].dt.year
        for label, mask in (("水分 1.5 未満", dry), ("1.5〜2.5", (wet >= 1.5) & (wet < 2.5)), ("2.5〜4", (wet >= 2.5) & (wet < 4)), ("4 以上", wet >= 4), ("内外の傾向が小さい日", bias < 0.5), ("内外の傾向が大きい日", bias >= 1.2),
                            ("7頭以下", rows["heads"] <= 8), ("9頭以上", rows["heads"] >= 9), ("冬（12〜3月）", rows["month"].isin([12, 1, 2, 3])), ("夏（6〜9月）", rows["month"].isin([6, 7, 8, 9])), ("下のクラス", rows["level"] <= 3), ("上のクラス", rows["level"] >= 7),
                            ("2016〜2019", year < 2020), ("2020〜2023", year >= 2020)):
            some, spread = fit(rows[mask], base_names)
            lines.append((f"{place}着", label, some.round(3).tolist(), spread.round(3).tolist()))
    (runs.DATA / "near.json").write_text(json.dumps(saved), encoding="utf-8")
    text = common.table(["段", "区分", "重み（市場・差1・差2・差3）", "誤差"], [list(line) for line in lines])
    (runs.FOLDER / "07-隣どうし.md").write_text("# 隣どうしの馬番が続けて来やすい分（2016〜2023 年）\n\n" + text + "\n", encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
