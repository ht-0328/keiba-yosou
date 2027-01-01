"""入口: 封をした期間（2027年1月3日〜6月30日）の最終の確かめ（H40・H41・H42）を、期間が終わってから1回だけ数える。

    uv run python research/帯狙いの検証2027/cycles/sealed_evaluation.py <元DB の写し>               # 2027年7月1日から。1回だけ
    uv run python research/帯狙いの検証2027/cycles/sealed_evaluation.py <元DB の写し> --rehearsal   # もう結果を見た期間（2026年10月1日〜12月13日）での練習

数え方を結果を見てから選べないように、値を固定した日（2027-01-02）のうちに書いて、練習まで済ませた。期間が始まったあとは、数え方を変えない。
- 当たり外れと突き合わせる前に、次を確かめる。1つでも欠けたら止まる（1回しか数えないので、そろわないまま数えない）。
  期間が終わっている／結果がまだ無い／固定した値が指紋と同じ／写しに期間の終わりのレースまで入っている／どの開催日にも点数がある／単勝の見立ての記録がある。
- 判定は、主な指標の3行だけでする。線は 0.05 ÷ 4（H59 を入れて4つの案）。ほかの表は並べるだけ。
- H59（確定オッズの見立て）は、時系列オッズを取り直してから、別の入口で数える。
- 組の重みは、固定した値（``固定した値.json``）のうち、レースの年のもの。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/封をした期間の最終の確かめ.md``（練習は ``封をした期間の数え方の練習.md``）
"""

from __future__ import annotations

import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))

from 共通.db import open_db  # noqa: E402
from 帯狙い.virtual_store import VirtualStore  # noqa: E402
from 帯狙い.virtual_win_picks import ALL_HORSES, PLAIN, VirtualWinPicks  # noqa: E402
from 帯狙い.virtual_win_report import WIN_PICKS  # noqa: E402
from yosou.shared.betting import TicketType  # noqa: E402
from yosou.shared.repository import PayoutRepository, RaceDayRange  # noqa: E402

from 帯狙いの検証2027.analysis.paths import CACHE, FORECASTS, OUT  # noqa: E402
from 帯狙いの検証2027.cycles.final_boards import FinalBoards  # noqa: E402
from 帯狙いの検証2027.cycles.forward_fingerprint import FINGERPRINT, changed_files  # noqa: E402
from 帯狙いの検証2027.cycles.forward_freeze import FOLDER  # noqa: E402
from 帯狙いの検証2027.cycles.full_speed import full_speed  # noqa: E402
from 帯狙いの検証2027.cycles.h23_narrowing_races import tier_summary  # noqa: E402
from 帯狙いの検証2027.cycles.h37_stage_scores_trifecta import FILE as STAGE_FILE, STAGE_COLUMNS, form_row  # noqa: E402
from 帯狙いの検証2027.cycles.research_period import FIX_DAY, RESEARCH_LAST_DAY, SEALED_FIRST_DAY, SEALED_LAST_DAY, check_research_dates  # noqa: E402
from 帯狙いの検証2027.cycles.sealed_measures import TRIFECTA, TRIO, combo_races, main_rows, win_bet_rows, win_rows  # noqa: E402

RESULT, REHEARSAL = OUT / "研究" / "封をした期間の最終の確かめ.md", OUT / "研究" / "封をした期間の数え方の練習.md"
#: 練習に使う、もう結果を見た期間の最初の日（最後の日は ``RESEARCH_LAST_DAY``）。
REHEARSAL_FIRST = date(2026, 10, 1)
#: 期間の最後の日から数えて、この日数のうちに開催日が無ければ、写しが古いと見る（中央は毎週ある）。
_LAST_WEEK = 7
#: 固定した値の、組の重みの名前。
_WEIGHTS = {TRIFECTA: "3連単の組の重み", TRIO: "3連複の組の重み"}
_FILE_NOTE = "JV-Data 由来の値を含むため Git の対象外。"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    full_speed()
    copy, rehearsal = sys.argv[1], "--rehearsal" in sys.argv[2:]
    if not rehearsal and RESULT.exists():
        print(f"最終の確かめはもう済んでいる（数え直さない）: {RESULT}")
        return
    if not rehearsal:
        check_period_over(date.today())
    broken = changed_files(FOLDER, json.loads(FINGERPRINT.read_text(encoding="utf-8"))["ファイル"])
    if broken:
        raise SystemExit(f"固定した値が指紋と違う（数えない）: {broken}")
    text = _rehearsal_text(copy) if rehearsal else _final_text(copy)
    target = REHEARSAL if rehearsal else RESULT
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(text), encoding="utf-8", newline="\n")
    print("\n".join(text))


def check_period_over(today: date) -> None:
    """封をした期間がまだ終わっていなければ止める（途中の値で判定しない）。"""
    if today <= SEALED_LAST_DAY:
        raise SystemExit(f"封をした期間（{SEALED_FIRST_DAY}〜{SEALED_LAST_DAY}）が終わるまで数えない（今日は {today}）")


def check_complete(days: np.ndarray, scored: set[str], last: date) -> None:
    """``days``（払戻のある開催日）が期間の終わりまであり、どの日にも点数（``scored`` は ``YYYY-MM-DD`` の集まり）があるかを確かめる。欠けていれば止める。"""
    held = sorted({str(day) for day in days.astype("datetime64[D]")})
    if not held or date.fromisoformat(held[-1]) <= last - timedelta(days=_LAST_WEEK):
        raise SystemExit(f"元DB の写しに、期間の終わり（{last}）までのレースが無い（最後の開催日 {held[-1] if held else 'なし'}）。写し直してから数える")
    missing = [day for day in held if day not in scored]
    if missing:
        raise SystemExit(f"点数の無い開催日がある（先に tools/帯狙い/stage_scores.py で作る）: {missing}")


def _final_text(copy: str) -> list[str]:
    store = VirtualStore()
    with open_db(copy, use_lock=False) as con:
        boards = {kind: FinalBoards(con).read(kind, SEALED_FIRST_DAY, SEALED_LAST_DAY) for kind in _WEIGHTS}
        scores = _stored_scores(store, FIX_DAY - timedelta(days=30), SEALED_LAST_DAY)
        check_complete(boards[TRIFECTA].dates, set(scores["day"]), SEALED_LAST_DAY)
        picks = recorded_picks(store.records(), SEALED_FIRST_DAY, SEALED_LAST_DAY)
        if not picks:
            raise SystemExit("単勝の見立ての記録が無い（仮想運用の記録を確かめてから数える）")
        before = {kind: FinalBoards(con).read(kind, RESEARCH_LAST_DAY + timedelta(days=1), FIX_DAY) for kind in _WEIGHTS}
        wins = PayoutRepository(con, TicketType.WIN).read(RaceDayRange(SEALED_FIRST_DAY, SEALED_LAST_DAY))
    tables = {kind: combo_races(kind, boards[kind], scores, _weights(kind, SEALED_FIRST_DAY.year)) for kind in _WEIGHTS}
    early = {kind: combo_races(kind, before[kind], scores, _weights(kind, before[kind].year)) for kind in _WEIGHTS}
    return ["# 封をした期間の最終の確かめ（H40・H41・H42。1回だけ）", "", _FILE_NOTE, "",
            f"数えた日: {date.today()}。期間: {SEALED_FIRST_DAY}〜{SEALED_LAST_DAY}。固定した値は指紋と同じ（固定した日 {FIX_DAY}）。",
            f"払戻のあるレース {boards[TRIFECTA].race_count}（障害を含む）のうち、点数のそろったレース {len(tables[TRIFECTA])}。単勝の見立てのあるレース {len(picks)}。", "",
            *_tables_text(tables, picks, wins),
            "## 固定前の未使用（2026年12月14日〜。主な指標には入れない）", "", *_combo_text(early), ""]


def _rehearsal_text(copy: str) -> list[str]:
    scores = pd.read_parquet(CACHE / STAGE_FILE)
    check_research_dates(scores["date"], "練習に使う点数")
    with open_db(copy, use_lock=False) as con:
        boards = {kind: FinalBoards(con).read(kind, REHEARSAL_FIRST, RESEARCH_LAST_DAY) for kind in _WEIGHTS}
        wins = PayoutRepository(con, TicketType.WIN).read(RaceDayRange(REHEARSAL_FIRST, RESEARCH_LAST_DAY))
    check_research_dates(boards[TRIFECTA].dates, "練習に使う板")
    tables = {kind: combo_races(kind, boards[kind], scores, _weights(kind, REHEARSAL_FIRST.year)) for kind in _WEIGHTS}
    picks = forecast_picks(FORECASTS, REHEARSAL_FIRST, RESEARCH_LAST_DAY, scores)
    return ["# 封をした期間の数え方の練習（もう結果を見た期間。確かめには数えない）", "", _FILE_NOTE, "",
            f"期間: {REHEARSAL_FIRST}〜{RESEARCH_LAST_DAY}。払戻のあるレース {boards[TRIFECTA].race_count}（障害を含む）のうち、点数のそろったレース {len(tables[TRIFECTA])}。単勝の見立てのあるレース {len(picks)}。", "",
            *_tables_text(tables, picks, wins)]


def _tables_text(tables: dict[str, pd.DataFrame], picks: list[dict[str, Any]], wins: pd.DataFrame) -> list[str]:
    return ["## 主な指標（判定はこの3行だけ）", "", pd.DataFrame(main_rows(tables[TRIFECTA], tables[TRIO], win_rows(picks, wins))).to_markdown(index=False), "",
            "# 並べる表（判定に使わない）", "", "割安の組 = 合わせた確率 ÷ 市場 が 1.2 以上・100〜1,000倍。帯の買い目 = 全部のレースで、割安の順に帯に要る金額で 1万円まで。", "", *_combo_text(tables),
            *[line for kind, table in tables.items() for line in (f"## {kind}: 見込みの回収率の高い順にレースを絞った段ごと", "", pd.DataFrame(tier_summary(table)).to_markdown(index=False), "")],
            "## 単勝の見立て（100円ずつ。予想そのままと並べる）", "", pd.DataFrame(win_bet_rows(picks, wins)).to_markdown(index=False), ""]


def _combo_text(tables: dict[str, pd.DataFrame]) -> list[str]:
    rows = [{key: value for key, value in form_row(kind, table, table).items() if key != "今の形との差"} for kind, table in tables.items()]
    return [pd.DataFrame(rows).rename(columns={"形": "券種"}).to_markdown(index=False), ""]


def recorded_picks(records: list[dict[str, Any]], first: date, last: date) -> list[dict[str, Any]]:
    """仮想運用の記録のうち、期間に入り、全部の馬の確率の残っている単勝の見立て（``win_rows`` に渡す形）。"""
    return [{"rid": item["rid"], "開催日": item["開催日"], "見立て": item[WIN_PICKS]} for item in records
            if first <= date.fromisoformat(item["開催日"]) <= last and item.get(WIN_PICKS) and ALL_HORSES in item[WIN_PICKS][PLAIN]]


def forecast_picks(folder: Path, first: date, last: date, scores: pd.DataFrame) -> list[dict[str, Any]]:
    """練習用: 保存してある当日の予想（発走の前に作ったもの）と点数から、記録と同じ作りで単勝の見立てを作る。"""
    by_race = dict(tuple(scores.groupby("race_id")))
    found = []
    for path in sorted(folder.glob("20*-*-*/*.json")):
        if not first.isoformat() <= path.parent.name <= last.isoformat() or path.stem not in by_race:
            continue
        forecast = json.loads(path.read_text(encoding="utf-8"))
        post = datetime.fromisoformat(f"{forecast['header']['日付']}T{forecast['header']['発走']}")
        if forecast.get("timing") != "当日" or datetime.fromisoformat(forecast["made_at"]) >= post:
            continue
        picks = VirtualWinPicks().picks(forecast, by_race[path.stem])
        if picks:
            found.append({"rid": path.stem, "開催日": path.parent.name, "見立て": picks})
    return found


def _stored_scores(store: VirtualStore, first: date, last: date) -> pd.DataFrame:
    """仮想運用が毎晩付けた点数を、期間の分だけつないだもの（列 race_id・no・s1・s2・s3・day）。"""
    days = [first + timedelta(days=at) for at in range((last - first).days + 1)]
    parts = [(day.isoformat(), store.scores(day.isoformat())) for day in days if store.has_scores(day.isoformat())]
    return pd.concat([part.assign(day=name) for name, part in parts], ignore_index=True) if parts else pd.DataFrame(columns=["race_id", "no", *STAGE_COLUMNS, "day"])


def _weights(kind: str, year: int) -> list[float]:
    values = json.loads((FOLDER / "固定した値.json").read_text(encoding="utf-8"))
    return values[_WEIGHTS[kind]][str(year)]


if __name__ == "__main__":
    main()
