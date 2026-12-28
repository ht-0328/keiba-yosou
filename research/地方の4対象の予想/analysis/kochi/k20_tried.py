"""試した買い方を全部、1つの表にまとめる（良くないものも全部）。出力は kochi/試した方式.csv。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/kochi/k20_tried.py"
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import here  # noqa: E402
import pandas as pd  # noqa: E402

FAMILIES = {"forms": "基本の形（流し・固定・マルチ・フォーメーション・軸2頭・上位）", "portfolio": "期待値の高い組を並べる", "pair": "1番人気と割安な馬の2頭軸", "mix": "2頭軸の券種の混ぜ方と予算", "grade": "選んだ形を、買う時刻の値で3つに分けた内わけ", "stability": "選んだ形の線・学び方を動かしたもの"}
OLD = "比べ始めのころの断面（2020〜2022年は確定オッズの参考）。いまの断面では数え直していない"
FIRST = "はじめの断面（2023年より前は、ほとんどが確定オッズの参考）。いまの断面での数え直しは別の行"


def note(rate: float, without5: float, races: int) -> str:
    if races < 30:
        return "レースが少なく、判断できない"
    if rate < 0.9:
        return "負ける"
    if rate < 1.0:
        return "100%に届かない"
    return "100%を超え、上位5件を除いても100%以上" if without5 >= 1.0 else "100%を超えるが、上位5件を除くと100%未満"


def read(path: Path, stage: str) -> pd.DataFrame:
    family = path.name.split("-")[0]
    table = pd.read_csv(path)
    if family == "stability":
        table = table[table["期間"] != "全部"].assign(予想="本命", 券種="混ぜる", 形=lambda d: d["種類"] + "|" + d["名前"] + "|" + d["予算"].map(lambda yen: f"{yen}円" if yen else "推奨度ごとの予算"))
    minutes = path.stem.rsplit("-K", 1)[1] if "-K" in path.stem else "10"
    out = pd.DataFrame({"種類": FAMILIES[family], "予想": table["予想"], "分前": int(minutes), "券種": table["券種"], "形": table["形"], "期間": table["期間"], "レース": table["レース"], "点数": table["点数"].round(2), "円": table["円"].round(0),
                        "的中率": table["的中率"].round(4), "回収率": table["回収率"].round(4), "幅の下": table["下"].round(4), "幅の上": table["上"].round(4), "上位1件を除く": table["上位1除く"].round(4), "上位5件を除く": table["上位5除く"].round(4)})
    words = [note(rate, without, races) for rate, without, races in zip(out["回収率"], out["上位5件を除く"], out["レース"])]
    return out.assign(ひとこと=words, 断面=stage)


def main() -> None:
    parts = []
    for path in sorted(here.DATA.glob("*.csv")):
        if path.name.split("-")[0] in FAMILIES:
            parts.append(read(path, OLD if "-K" not in path.stem else "いまの断面"))
    parts += [read(path, FIRST) for path in sorted((here.DATA / "最初の断面").glob("*.csv"))]
    parts += [read(path, "いまの断面・材料に「相手」の組も入れた予想（あとで外した）") for path in sorted((here.DATA / "相手入り").glob("*.csv"))]
    whole = pd.concat(parts, ignore_index=True)
    whole.to_csv(here.OUT / "試した方式.csv", index=False, encoding="utf-8-sig")
    unique = whole.drop_duplicates(["種類", "予想", "分前", "券種", "形", "断面"])
    print(f"{len(whole):,} 行・形 {len(unique):,}（時刻と予想の違いも別の形として数える）")
    print(unique.groupby(["種類", "予想", "分前"]).size().to_string())


if __name__ == "__main__":
    main()
