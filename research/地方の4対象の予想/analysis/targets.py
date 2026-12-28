"""レースを4対象（交流重賞・高知ファイナル・ばんえい・南関東）のどれか1つに分ける。

- **交流重賞**: 地方の平地の競馬場で行う、中央地方交流の重賞。競馬場では決めない。次のどちらか。
  1. 競走格の符号が A・B・C（JpnI・II・III と、国際格の GI など。ダートグレード競走）。出走馬の顔ぶれは見ない（中央の馬が取り消していなくなっても、競走の区分は変わらない）。
  2. 競走格の符号が D・P・Q・R・S（格の無い重賞と、主催者が格を付けた重賞）で、**出馬表に中央所属の馬がいる**もの（佐賀の霧島賞・たんぽぽ賞など）。
     競走記号（末尾 1 = 中央の馬が出られる）では決めない。記号は、中央の馬が出たのに「地方だけの交流」になっている年と、その逆の年がある。
  次は入らない: 準重賞（T）、特別競走（E）、クラスで出走馬を決める「条件交流」、地方の馬だけの重賞（地方どうしの全国交流も含む）。
- **高知ファイナル**: 高知の、レース名（本題か副題）に「ファイナルレース」を含むレース。その日の最終レースという理由だけでは入れない。
- **ばんえい**: 競馬場コード 83。
- **南関東**: 浦和・船橋・大井・川崎で行う、交流重賞でないレース。
前から順に当てはめるので、南関東の交流重賞は交流重賞にだけ入る。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import base
from 共通 import local_codes

KOCHI, BANEI_VENUE = "54", "83"
SOUTH_VENUES = {"42": "浦和", "43": "船橋", "44": "大井", "45": "川崎"}
#: ダートグレード競走の符号（どれも中央の馬が出られる）。
EXCHANGE_GRADES = ("A", "B", "C")
#: 格の無い重賞・主催者が格を付けた重賞の符号。中央の馬が出馬表にいるときだけ、交流重賞に入れる。準重賞（T）は入らない。
STAKES_GRADES = tuple(code for code, name in local_codes.LOCAL_GRADE_CLASSES.items() if name == "重賞")
FINAL_NAME = "ファイナルレース"


def ungraded_exchange(races: pd.DataFrame) -> pd.Series:
    """ダートグレードの格の無い、中央地方交流の重賞か（``venue``・``grade``・``jra_horses`` = 出馬表の中央所属の馬の頭数）。"""
    return races["venue"].astype(str).between("30", "61") & races["grade"].isin(STAKES_GRADES) & (races["jra_horses"] > 0)


def classify(races: pd.DataFrame) -> np.ndarray:
    """``venue``・``grade``・``name``・``subtitle``・``jra_horses`` の列から、対象の名前（当てはまらなければ「対象外」）を返す。"""
    flat = races["venue"].astype(str).between("30", "61")
    names = races["name"].fillna("") + "\n" + races["subtitle"].fillna("")
    return np.select([(flat & races["grade"].isin(EXCHANGE_GRADES)) | ungraded_exchange(races), (races["venue"] == KOCHI) & names.str.contains(FINAL_NAME, regex=False),
                      races["venue"] == BANEI_VENUE, races["venue"].isin(list(SOUTH_VENUES))],
                     list(base.TARGETS), base.OTHER)
