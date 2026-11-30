"""保存済みの当日の予想を、その予想を作った時刻（発走の約10分前）の締め切り前のオッズで作り直し、推奨買目と高配当の買い目を確定の払戻で精算する。

    uv run python research/推奨買目のワイド/analysis/pre_deadline_check.py

使うのは、``reports/今週の予想/<開催日>/<rid>.json`` の当日の予想のうち、発走の ``GAP_MINUTES`` の範囲に作られたもの（発走前の通知が作り直したもの）。
印と馬ごとの表は保存した予想のまま、高配当の買い目は本番の部品（``HighPayoutPicker``。学習済みモデルは ``reports/高配当の組が当たるかを予想/models``。
2025-09 までの開催で学んだので、2026-10 からの予想は学習に使っていない）で、予想を作った時刻までに発表された断面の板から作り直す。
推奨買目は本番の ``RecommendedWide`` で選ぶ。元DB は読むだけ。書く先は Git の対象外の ``reports/推奨買目のワイド/pre_deadline.md``。
"""

from __future__ import annotations

import json
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
sys.path[:0] = [str(PROJECT / "tools"), str(PROJECT / "src"), str(PROJECT / "research")]

from 共通 import db  # noqa: E402
from yosou.shared.betting import TicketType  # noqa: E402
from yosou.shared.repository import PayoutRepository, RaceDayRange  # noqa: E402

from 今週の予想.high_payout_picker import HighPayoutPicker  # noqa: E402
from 今週の予想.recommended_wide import RecommendedWide  # noqa: E402
from 今週の予想.ticket_rules import HIGH_PAYOUT_LABELS  # noqa: E402
from 推奨買目のワイド.analysis.repository.announced_board_repository import AnnouncedBoardRepository  # noqa: E402

FORECASTS = PROJECT / "reports" / "今週の予想"
MODELS = PROJECT / "reports" / "高配当の組が当たるかを予想" / "models"
OUT = PROJECT / "reports" / "推奨買目のワイド" / "pre_deadline.md"
#: 予想を作った時刻が、発走の何分前の範囲なら使うか（発走前の通知は 10分前に始めて 1〜2分で作る）。
GAP_MINUTES = (5.0, 15.0)


def race_day_forecasts() -> list[tuple[dict[str, Any], datetime]]:
    """当日の予想のうち、発走の ``GAP_MINUTES`` の範囲に作られたものと、作った時刻。"""
    found = []
    for path in sorted(FORECASTS.glob("2026-1*/*.json")):
        forecast = json.loads(path.read_text(encoding="utf-8"))
        made = _made_at(forecast)
        if made is not None:
            found.append((forecast, made))
    return found


def _made_at(forecast: dict[str, Any]) -> datetime | None:
    if forecast.get("timing") != "当日" or "made_at" not in forecast or not (forecast.get("header") or {}).get("発走"):
        return None
    made = datetime.fromisoformat(str(forecast["made_at"])).replace(tzinfo=None)
    post = datetime.fromisoformat(f"{forecast['header']['日付']}T{forecast['header']['発走']}")
    gap = (post - made).total_seconds() / 60
    return made if GAP_MINUTES[0] <= gap <= GAP_MINUTES[1] else None


def rebuilt(con: duckdb.DuckDBPyConnection, picker: HighPayoutPicker, forecast: dict[str, Any], made: datetime) -> dict[str, Any] | None:
    """高配当の買い目を、作った時刻の断面の板から作り直した予想（買い目は高配当だけ）。どれかの板が無ければ None。"""
    rid, cutoff = str(forecast["rid"]), made.strftime("%m%d%H%M")
    boards = {ticket_type: AnnouncedBoardRepository(con, ticket_type).read(rid, cutoff) for ticket_type in HIGH_PAYOUT_LABELS}
    if any(board.empty for board in boards.values()):
        return None
    place = AnnouncedBoardRepository(con, TicketType.PLACE).read(rid, cutoff)
    place = place.assign(horse_no=place["combo"].astype(int)).rename(columns={"odds": "place_odds_low", "odds_high": "place_odds_high"})
    marked = pd.DataFrame(forecast["horses"]).merge(place[["horse_no", "place_odds_low"]], on="horse_no", how="left")
    marked = marked.assign(race_id=rid, race_date=pd.Timestamp(forecast["header"]["日付"]), win_value_band=forecast.get("win_value_band"))
    picks = picker.pick(marked, {ticket_type: board[["race_id", "combo", "odds"]] for ticket_type, board in boards.items()}, place)
    tickets = [{"rule": row["rule"], "ticket_type": row["ticket_type"], "combo": row["combo"], "dropped": ""} for _, row in picks.iterrows()]
    return {**forecast, "tickets": tickets, "high_payout": picker.conditions()}


def stakes(forecast: dict[str, Any]) -> list[dict[str, Any]]:
    """作り直した予想の、高配当の買い目の全部（推奨買目に入るかの印つき）。"""
    chosen = {str(ticket["combo"]) for ticket in RecommendedWide.of(forecast).tickets}
    return [{"race_id": str(forecast["rid"]), "day": forecast["header"]["日付"], "rule": ticket["rule"], "券種": ticket["ticket_type"],
             "combo": str(ticket["combo"]), "推奨": ticket["ticket_type"] == "ワイド" and str(ticket["combo"]) in chosen}
            for ticket in forecast["tickets"]]


def settle(con: duckdb.DuckDBPyConnection, rows: pd.DataFrame) -> pd.DataFrame:
    """確定の払戻（100円あたり）を付ける。外れは 0。"""
    days = RaceDayRange(date.fromisoformat(rows["day"].min()), date.fromisoformat(rows["day"].max()))
    payouts = pd.concat([PayoutRepository(con, ticket_type).read(days).assign(券種=ticket_type.label) for ticket_type in HIGH_PAYOUT_LABELS])
    paid = rows.merge(payouts[["race_id", "券種", "combo", "yen"]], on=["race_id", "券種", "combo"], how="left")
    return paid.assign(yen=paid["yen"].fillna(0.0))


def summary(frame: pd.DataFrame) -> dict[str, Any]:
    hits = frame.loc[frame["yen"] > 0, "yen"].sort_values(ascending=False)
    points = len(frame)
    return {"点数": points, "レース": frame["race_id"].nunique(), "的中": len(hits), "回収率%": round(hits.sum() / points, 1) if points else None,
            "最高の1本を除く%": round((hits.sum() - (hits.iloc[0] if len(hits) else 0)) / points, 1) if points else None,
            "当たりの払戻（100円あたり）": "・".join(f"{int(yen):,}" for yen in hits)}


def main() -> None:
    con = duckdb.connect(str(db.resolve_db(None, db.JRA)), read_only=True)
    picker = HighPayoutPicker.load(MODELS)
    found = race_day_forecasts()
    remade = [rebuilt(con, picker, forecast, made) for forecast, made in found]
    races = [forecast for forecast in remade if forecast is not None]
    rows = settle(con, pd.DataFrame([row for forecast in races for row in stakes(forecast)]))
    table = [{"買い方": "推奨買目（ワイド ◎−印）", **summary(rows[rows["推奨"]])}]
    table += [{"買い方": f"高配当の買い目（{kind}）", **summary(part)} for kind, part in rows.groupby("券種")]
    table.append({"買い方": "高配当の買い目（合計）", **summary(rows)})
    note = (f"\n\n使った当日の予想 {len(races)} レース（発走の {GAP_MINUTES[0]:g}〜{GAP_MINUTES[1]:g} 分前に作られたもの。{len(found) - len(races)} レースは板が足りず外した）。"
            f"開催日 {rows['day'].min()}〜{rows['day'].max()}。1点 100円・確定の払戻。\n")
    text = pd.DataFrame(table).to_markdown(index=False) + note
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
