"""買う時刻の馬の表に、オッズの動きの予想と、先生（確定オッズの市場からのずれを学んだモデル）の勝つ確率を付ける。

    PYTHONUTF8=1 .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/single/s03_teacher.py" 南関東 14 < /dev/null
    PYTHONUTF8=1 .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/single/s03_teacher.py" 高知ファイナル 14 通知の形 < /dev/null

- 先生のモデルは学び直さない。決めた方式が保存したもの（south/data/models/<形>-<年>-s<種>.txt）を読み、無い年は s04_teach_all.py が置いたものを読む。
  年 Y のレースには、Y より前の年だけで学んだモデルを使う。
- 締め切りの見立てのオッズ = 買う時刻のオッズ × exp(動きの予想)。動きの予想は、半年ごとに、それより前の、その対象の行だけで学ぶ。
  表のはじめの1年分だけは、学ぶ行が足りないので、すぐ後ろの1年で学ぶ（そこは時間の順が逆。報告に書く）。
- 「通知の形」を付けると、発走前の通知では作れない列（drift_features.NOT_LIVE）を空にして作る。通知に入れる選び方（高知ファイナル）は、こちらで確かめる。
出力は 単勝の探索/<対象>/teacher-K<分>.parquet（race_id・horse_no・drift・lm_close・shift_<形>・p_<形>）。通知の形は teacher-notice-K<分>.parquet。
"""

from __future__ import annotations

import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

import places

import a32_transfer  # noqa: E402
import common  # noqa: E402
import drift_features  # noqa: E402
import drift_model  # noqa: E402

KEYS = ["race_id", "horse_no"]
#: 通知の形を作る合図（3つめの引数）と、表の名前（ふつうの形・通知の形）。
NOTICE_FORM, PLAIN, NOTICE = "通知の形", "teacher", "teacher-notice"
#: 先生の形（南関東だけで学んだもの・全場で学んだもの）。p_both は、決めた方式と同じ、2つの形のずれの平均。
FORMS = ("south", "all")
BOTH = "both"
#: 半年の区切り（初日, 次の半年の初日）。
HALVES = [(f"{year}-{month}-01", f"{year + (month == '07')}-{'01' if month == '07' else '07'}-01") for year in range(2020, 2027) for month in ("01", "07")]


def year_later(date: str) -> str:
    return f"{int(date[:4]) + 1}{date[4:]}"


def drifts(table: pd.DataFrame) -> pd.Series:
    """締め切りまでの単勝オッズの動き（log(確定 ÷ 買う時刻)）の予想。``table`` は材料の列を足した馬の表。"""
    out, start = pd.Series(np.nan, index=table.index), table["date"].min()
    for first, end in HALVES:
        part = (table["date"] >= first) & (table["date"] < end)
        if not part.any():
            continue
        early = first < year_later(start)
        past = (table["date"] >= end) & (table["date"] < year_later(end)) if early else (table["date"] < first)
        out[part] = drift_model.fit(table[past]).predict(table.loc[part, drift_features.FEATURES])
    return out


def chances(score: pd.Series, races: pd.Series) -> pd.Series:
    """対数の強さを、レースの中で足して 1 になる確率にする。"""
    strength = np.exp(score - score.groupby(races).transform("max"))
    return strength / strength.groupby(races).transform("sum")


def teacher_rows(table: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """先生に渡す行（決めた方式の south/forecast.py と同じ列。市場の列は、締め切りの見立てのオッズから作る）。"""
    cats = pd.read_parquet(common.FEATURES, columns=["race_id", "venue_cat"], filters=[("year", ">=", int(table["date"].min()[:4]))]).drop_duplicates("race_id")
    deck = table.merge(cats, on="race_id", how="left").rename(columns={"date": "race_date", "win_pay": "win_payout", "drift": "drift_full"})
    deck = deck.assign(year=deck["race_date"].str[:4].astype(int), ran=~deck["refund"], won=(deck["finish"] == 1).astype(float), won_full=np.nan)
    return a32_transfer.with_market(a32_transfer.with_materials(deck, [name for name in names if name.startswith("f_")]), "close")


def shifts(rows: pd.DataFrame, names: list[str], form: str) -> np.ndarray:
    """その形の先生の「市場からのずれ」（種の平均）。モデルの無い年の行は空。"""
    out = np.full(len(rows), np.nan)
    for year in sorted(rows["year"].unique()):
        paths = sorted(places.SOUTH_MODELS.glob(f"{form}-{year}-s*.txt")) or sorted(places.MODELS.glob(f"{form}-{year}-s*.txt"))
        if not paths:
            continue
        mask = (rows["year"] == year).to_numpy()
        part = rows.loc[mask, names]
        out[mask] = np.mean([lgb.Booster(model_str=path.read_text(encoding="utf-8")).predict(part, raw_score=True, num_threads=6) for path in paths], axis=0)
        print(f"{form} {year}: モデル {len(paths)} 本・{int(mask.sum()):,} 頭", flush=True)
    return out


def build(target: str, minutes: int, blank: tuple[str, ...] = ()) -> pd.DataFrame:
    """``blank`` の列は、空にしてから作る（発走前の通知で作れる形にする）。"""
    table = drift_features.prepared(pd.read_parquet(places.folder(target) / f"table-K{minutes}.parquet").assign(**{name: np.nan for name in blank}))
    table["drift"] = drifts(table)
    names = (places.SOUTH_MODELS / "features.txt").read_text(encoding="utf-8").split("\n")
    rows = teacher_rows(table, names)
    out = rows[KEYS].assign(drift=rows["drift_full"], lm_close=rows["m_log_prob"])
    for form in FORMS:
        out[f"shift_{form}"] = shifts(rows, names, form)
        out[f"p_{form}"] = chances(out["lm_close"] + out[f"shift_{form}"], out["race_id"])
    out[f"p_{BOTH}"] = chances(out["lm_close"] + out[[f"shift_{form}" for form in FORMS]].mean(axis=1), out["race_id"])
    return out


def check(target: str, minutes: int, out: pd.DataFrame) -> pd.DataFrame:
    """年ごとの、勝ち馬の対数の確率（買う時刻の市場・締め切りの見立て・先生）。大きいほど当たっている。"""
    table = pd.read_parquet(places.folder(target) / f"table-K{minutes}.parquet", columns=[*KEYS, "date", "finish", "m"]).merge(out, on=KEYS, how="left")
    won = table[table["finish"] == 1]
    year = won["date"].str[:4]
    columns = {"市場": np.log(won["m"]), "締め切りの見立て": won["lm_close"], **{f"先生 {form}": np.log(won[f"p_{form}"]) for form in (*FORMS, BOTH)}}
    return pd.DataFrame({name: values.groupby(year).mean() for name, values in columns.items()})


def main() -> None:
    target, minutes = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else places.MINUTES
    notice = len(sys.argv) > 3 and sys.argv[3] == NOTICE_FORM
    out = build(target, minutes, drift_features.NOT_LIVE if notice else ())
    out.to_parquet(places.folder(target) / f"{NOTICE if notice else PLAIN}-K{minutes}.parquet", index=False)
    print(check(target, minutes, out).round(4).to_string())


if __name__ == "__main__":
    main()
