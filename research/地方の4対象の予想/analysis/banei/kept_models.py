"""学んだモデルを残す・読む部品。1段目（区切り5＋3 × 種4 × 点数5種類の木）と、2段目（月ごとの重み）。学び方は、決めた方式のコードをそのまま呼ぶ。

決めた方式の計算では、1段目のモデルは予想を出したあとに捨てていた。残したモデルがあれば、学び直さずに同じ予想を出せる。
"""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import pandas as pd

import ability as first_stage
import kept
import n04_ability
import n06_stage2
import stage2

KEYS = ["race_id", "horse_no"]
SOURCES = ("作る＋選ぶ", "最後")
#: 学ぶ部品は、そのときの計算機の混み具合で、数え方（列ごと・行ごと）を自分で選ぶ。どちらになるかで、葉の値の最後の桁だけが変わる。残したモデルは、ほとんどが列ごとで、行ごとのものもある。
COLUMNS, ROWS = "force_col_wise", "force_row_wise"


def file_of(first: str, seed: int, kind: str) -> Path:
    """``first`` = その区切りの初日（この日より前だけで学んだモデル）。"""
    return kept.MODELS / f"{first}-s{seed}-{kind}.txt"


def learn(table: pd.DataFrame, names: list[str], first: str, seed: int, way: str = COLUMNS) -> dict[str, str]:
    """学び直したモデルの中身（文字）。学び方は決めた方式のまま、数え方だけを ``way`` に決める（混み具合で変わらないように）。"""
    held = first_stage.PARAMS
    first_stage.PARAMS = {**held, way: True}
    try:
        models = n04_ability.fit_all(table[table["date"] < first], names, seed, n04_ability.TREES)
    finally:
        first_stage.PARAMS = held
    return {kind: model.model_to_string().replace(f"[{way}: 1]", f"[{way}: 0]") for kind, model in models.items()}          # 数え方を決めた印を、残したモデルと同じ書き方にそろえる


def really_changed(changed: list[str], table: pd.DataFrame, names: list[str], first: str, seed: int) -> list[str]:
    """列ごとに学んだとき中身が違ったもののうち、行ごとに学んでも残したモデルと違うもの（数え方の違いだけなら、入らない）。"""
    return sorted(set(changed) & set(keep(learn(table, names, first, seed, ROWS), first, seed))) if changed else []


def keep(models: dict[str, str], first: str, seed: int) -> list[str]:
    """まだ無いモデルを残す。もうあって、中身が違うものの名前を返す。"""
    kept.MODELS.mkdir(parents=True, exist_ok=True)
    changed = []
    for kind, text in models.items():
        path = file_of(first, seed, kind)
        if not path.exists():
            path.write_text(text, encoding="utf-8", newline="\n")
        elif path.read_text(encoding="utf-8") != text:
            changed.append(path.name)
    return changed


def read(first: str, seed: int) -> dict[str, str]:
    """残したモデルの中身（文字）。"""
    return {kind: file_of(first, seed, kind).read_text(encoding="utf-8") for kind in n04_ability.TREES}


def scores(table: pd.DataFrame, names: list[str], first: str, end: str, models: dict[str, str]) -> pd.DataFrame:
    """モデル（中身の文字）から出した、その区切りの1段目の予想。"""
    rows = table[(table["date"] >= first) & (table["date"] < end)]
    return rows[KEYS].assign(**{kind: lgb.Booster(model_str=text).predict(rows[names]) for kind, text in models.items()})


def ability(table: pd.DataFrame, names: list[str], source: str, seed: int) -> pd.DataFrame:
    """残したモデルから出した、1つの種の、期間の全部の予想（ability-<種>.parquet と同じ形）。"""
    return pd.concat([scores(table, names, first, end, read(first, seed)) for first, end in n04_ability.folds(source)], ignore_index=True)


def complete(source: str, seed: int) -> bool:
    return all(file_of(first, seed, kind).exists() for first, _ in n04_ability.folds(source) for kind in n04_ability.TREES)


def weights(source: str, minutes: int, seeds: list[int], first_month: str) -> pd.DataFrame:
    """2段目の、月ごとの重み（月・形・段・入力の名前・重み）。学び方は n06_stage2.walk と同じで、当てる代わりに重みを書き出す。"""
    table = n06_stage2.deck(minutes, seeds, source)
    forms = {"使う": (table, False), "使わない": (table.assign(now=0.0, place_gap=0.0, move=0.0), True)}
    months, rows = table["date"].dt.strftime("%Y-%m"), []
    for month in sorted(name for name in months.unique() if name >= first_month):
        for form, (some, blind) in forms.items():
            model = stage2.Stage2(blind).fit(some[months < month])
            rows += [(month, form, "締め切りの見込み", name, value) for name, value in zip(stage2.DRIFT, model.drift)]
            rows += [(month, form, f"{place}着", name, value) for place in (1, 2, 3) for name, value in zip(model.first if place == 1 else model.second, model.weights[place])]
    return pd.DataFrame(rows, columns=["月", "形", "段", "入力", "重み"])
