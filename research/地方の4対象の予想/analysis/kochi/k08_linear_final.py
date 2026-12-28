"""足し算の予想を、ファイナルのレースに合わせて学ぶ形で比べる（k05 で、ファイナルだけで学ぶ形がいちばん当たっていたので、その続き）。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/kochi/k08_linear_final.py"

- 「ファイナルだけ」: 縮め方を変える。
- 「移して直す」: 高知の全レースで学んだ係数を出発点に、ファイナルのレースだけで少し直す（学びを移す）。
- 確かめ方は k05 と同じ（年 Y は Y より前だけで学ぶ。物差しは市場だけとの対数尤度の差）。
出力は data/scores-足し算F-<名前>-K<K>.parquet と kochi/08-予想の比べ-ファイナルに合わせる.md。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import here  # noqa: E402
import common  # noqa: E402
import k04_models as shared  # noqa: E402
import k05_linear as linear  # noqa: E402
import linear_model  # noqa: E402
import market  # noqa: E402
import pandas as pd  # noqa: E402
import stage_model  # noqa: E402

PRIOR_RIDGE = 300.0
RIDGES = (300.0, 1000.0, 2000.0, 4000.0, 8000.0)


def fitted(learn: pd.DataFrame, end: str, names: list[str], ridge: float, prior: linear_model.LinearModel | None) -> linear_model.LinearModel:
    finals = learn[(learn["race_date"] < end) & learn["is_target"]]
    return linear_model.LinearModel.fit(finals, names, ridge, start=prior)


def main() -> None:
    common.lower_priority()
    names = linear_model.columns(linear.ALL)
    learn = linear_model.prepared(shared.learn_table(linear_model.needed()))
    table = pd.read_parquet(here.table_file(), columns=linear_model.needed())
    applied = {k: linear_model.prepared(market.finals(table, k)) for k in shared.MINUTES}
    rows = applied[10]
    base = stage_model.log_likelihood(rows, pd.DataFrame({"race_id": rows["race_id"], "horse_no": rows["horse_no"], **{f"s{stage}": rows["lm"] for stage in (1, 2, 3)}}))
    priors = {year: linear_model.LinearModel.fit(learn[learn["race_date"] < f"{year}-01-01"], names, PRIOR_RIDGE) for year in range(2019, 2027)}
    valid = learn[learn["is_target"] & (learn["race_date"].str[:4] == "2019")]
    out = []
    for title, use in (("ファイナルだけ", False), ("移して直す", True)):
        for ridge in RIDGES:
            pilot = linear.rate(valid, fitted(learn, "2019-01-01", names, ridge, priors[2019] if use else None).scores(valid)).sum()
            models = {year: fitted(learn, f"{year}-01-01", names, ridge, priors[year] if use else None) for year in shared.YEARS}
            for k, part in applied.items():
                scores = pd.concat([models[year].scores(part[part["race_date"].str[:4] == str(year)]) for year in shared.YEARS], ignore_index=True)
                scores.to_parquet(here.DATA / f"scores-足し算F-{title}{ridge:.0f}-K{k}.parquet", index=False)
                if k == 10:
                    out.append([f"{title}・縮め {ridge:g}", f"{pilot:.4f}", *linear.compared(rows, scores, base)])
            print(" | ".join(out[-1]), flush=True)
            linear.show(models[2024]) if ridge == 2000.0 else None
    text = ["# 予想の比べ: ファイナルに合わせて学ぶ形（発走 10 分前。市場だけとの対数尤度の差）", "", common.table(["予想", "2019 年の確かめ", *linear.HEAD[1:]], out), ""]
    (here.OUT / "08-予想の比べ-ファイナルに合わせる.md").write_text("\n".join(text), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
