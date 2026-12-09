"""Excel summary for management: reports/summary.xlsx.

`build_summary(findings, tables, path)` only formats: the numbers on «Сводка» come from
`findings.json`, the other sheets from DataFrames prepared by `fetch_tables` (PostgreSQL marts,
same definitions as notebooks 01, 02, 03 and 05). Shares are stored as numbers with a % format.
"""

from __future__ import annotations

import json
import re
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from clinical_trials.analysis import FINDINGS
from clinical_trials.config import SNAPSHOT_DATE, project_path

SUMMARY = project_path("reports", "summary.xlsx")
SHEETS = ("Сводка", "Области", "Причины остановки", "Спонсоры", "Модель риска")
NOTE = (
    "По данным реестра ClinicalTrials.gov на {date}. Числа описывают связи, а не причины; "
    "доверительные интервалы — Уилсона, 95%."
)

RU_CAT = {
    "enrollment": "набор участников",
    "funding": "финансирование",
    "business": "решение спонсора / бизнес",
    "safety": "безопасность",
    "efficacy": "эффективность",
    "covid19": "COVID-19",
    "operational": "организация / логистика",
    "other": "прочее / неинформативно",
}
RU_SPONSOR = {
    "INDUSTRY": "индустрия",
    "NIH": "NIH",
    "FED": "федеральные (США)",
    "NETWORK": "сети",
    "OTHER_GOV": "прочие гос. структуры",
    "OTHER": "прочие (университеты, клиники)",
}
MIN_SPONSOR_N = 1000  # as in notebook 05
FIXED_DATE = datetime(2026, 1, 1)  # workbook properties and zip entries: rebuilds are identical

RU_FEATURE = {
    "phase_group": "фаза",
    "lead_sponsor_class": "тип спонсора",
    "sponsor_prior_studies": "число прежних исследований спонсора",
    "area": "область",
    "intervention_types": "типы вмешательств",
    "allocation": "распределение по группам",
    "masking": "маскирование",
    "primary_purpose": "основная цель",
    "registration_year": "год регистрации",
    "n_conditions": "число состояний",
    "n_interventions": "число вмешательств",
}
RU_BIN = {
    "(rare)": "(редкие значения)",
    "(missing)": "(пропуск)",
    "na": "без фазы (N/A)",
    "NA": "не применимо (N/A)",
    "early_phase1": "ранняя фаза 1",
    "phase1": "фаза 1",
    "phase1_2": "фаза 1/2",
    "phase2": "фаза 2",
    "phase2_3": "фаза 2/3",
    "phase3": "фаза 3",
    "phase4": "фаза 4",
    "RANDOMIZED": "рандомизированное",
    "NON_RANDOMIZED": "нерандомизированное",
    "NONE": "без маскирования",
    "SINGLE": "одинарное",
    "DOUBLE": "двойное",
    "TRIPLE": "тройное",
    "QUADRUPLE": "четверное",
    "TREATMENT": "лечение",
    "PREVENTION": "профилактика",
    "OTHER": "прочее",
    "BASIC_SCIENCE": "фундаментальная наука",
    "SUPPORTIVE_CARE": "поддерживающая терапия",
    "DIAGNOSTIC": "диагностика",
    "HEALTH_SERVICES_RESEARCH": "организация здравоохранения",
    "SCREENING": "скрининг",
    "DEVICE_FEASIBILITY": "осуществимость устройства",
    "ECT": "ЭСТ",
    "DRUG": "препарат",
    "BIOLOGICAL": "биологический препарат",
    "BEHAVIORAL": "поведенческое",
    "DEVICE": "устройство",
    "PROCEDURE": "процедура",
    "DIETARY_SUPPLEMENT": "добавка",
    "RADIATION": "облучение",
    "GENETIC": "генетическое",
    "COMBINATION_PRODUCT": "комбинированный продукт",
    "DIAGNOSTIC_TEST": "диагностический тест",
}

# Share columns get the % format and a colour scale (white → blue, single hue)
SHARE_PREFIXES = ("Доля", "ДИ ")
HEADER_FILL = PatternFill("solid", start_color="1757AC")
HEADER_FONT = Font(bold=True, color="FFFFFF")
BAR_COLOR = "257DE0"
THIN = Side(style="thin", color="E6E6E6")


def ru_bin(feature: str, label: str) -> str:
    """Russian label of a scorecard bin; unknown values and numeric ranges stay as they are."""
    if feature == "lead_sponsor_class":
        return RU_SPONSOR.get(label, RU_BIN.get(label, label))
    if feature == "intervention_types":
        return " + ".join(RU_BIN.get(p, p) for p in label.split("|"))
    out = RU_BIN.get(label, label)
    return out.replace("-inf", "−∞").replace("inf", "∞")


def _num(findings: dict, *path: str) -> float:
    node: Any = findings
    for key in path:
        node = node[key]
    return node


def _int(v: int) -> str:
    return f"{v:,}".replace(",", " ")


def _pct(v: float) -> str:
    return f"{v:.1%}".replace(".", ",")


def summary_rows(findings: dict) -> list[tuple[str, float | int, str, str]]:
    """(label, raw number, number format, comment) from the numeric findings sections."""
    land, why = findings["landscape"], findings["why_stopped"]
    res, risk = findings["results_reporting"], findings["risk_model"]
    stopped = land["share_stopped_final"]
    adj = res["adjusted_or_industry_vs_other"]
    return [
        ("Исследований в реестре", land["n_studies"], "#,##0", "все типы"),
        ("Интервенционных исследований", land["n_interventional"], "#,##0", ""),
        (
            "Итоговых интервенционных",
            land["n_final_interventional"],
            "#,##0",
            "статус завершено, остановлено или отозвано",
        ),
        ("Из них остановлено", land["n_stopped_interventional"], "#,##0", "TERMINATED и WITHDRAWN"),
        (
            "Доля остановленных",
            stopped["value"],
            "0.0%",
            (
                f"{_pct(stopped['low'])}–{_pct(stopped['high'])}, 95% ДИ; "
                "знаменатель: итоговые интервенционные"
            ),
        ),
        (
            "Главная причина остановки: набор участников",
            _num(why, "share_by_category", "enrollment", "value"),
            "0.0%",
            f"среди {why['n_with_reason']:,} остановленных с указанной причиной".replace(",", " "),
        ),
        (
            "Завершённые без результатов в реестре, 2008–2024",
            res["share_completed_without_results_2008_2024"]["value"],
            "0.0%",
            "завершены в 2008–2024; результаты положено выкладывать в течение года",
        ),
        (
            "Шансы выложить результаты: индустрия против прочих",
            res["adjusted_or_industry_vs_other"]["value"],
            "0.00",
            f"95% ДИ {adj['low']:.2f}–{adj['high']:.2f}".replace(".", ",")
            + "; поправка на фазу, область и год; связь, а не причина",
        ),
        (
            "Медианная задержка результатов, дней",
            res["median_results_delay_days"],
            "#,##0",
            "от завершения до публикации результатов",
        ),
        (
            "Gini скоринговой карты на тесте",
            risk["gini_scorecard_test"],
            "0.00",
            "обучение 2008–2014, тест 2015–2018; признаки известны при регистрации",
        ),
        ("Gini CatBoost на тесте", risk["gini_catboost_test"], "0.00", "те же признаки"),
        (
            "PSI обучение/тест",
            risk["psi_train_test"],
            "0.00",
            "0,11 — умеренный сдвиг распределения баллов (порог 0,1–0,25)",
        ),
    ]


def _style_header(ws, ncols: int) -> None:
    for c in range(1, ncols + 1):
        cell = ws.cell(1, c)
        cell.fill, cell.font = HEADER_FILL, HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 32
    ws.freeze_panes = "A2"


def _shown(cell) -> str:
    """Text as Excel displays it (number format applied), for width fitting."""
    v, fmt = cell.value, cell.number_format
    if v is None:
        return ""
    if isinstance(v, (str, bool)):
        return str(v)
    if "%" in fmt:
        return f"{v:.1%}"
    if fmt == "#,##0":
        return f"{v:,.0f}"
    if fmt.startswith("0.0"):
        return f"{v:.{len(fmt) - 2}f}"
    return str(v)


def _fit_widths(ws, last_row: int, lo: int = 10, hi: int = 60) -> None:
    for col in ws.iter_cols(min_row=1, max_row=last_row):
        head = min(len(str(col[0].value or "")), 24)  # headers wrap
        body = max((len(_shown(c)) for c in col[1:]), default=0)
        ws.column_dimensions[get_column_letter(col[0].column)].width = min(
            max(head, body) + 3 if max(head, body) > lo else lo, hi
        )


def _is_share(name: str) -> bool:
    return str(name).startswith(SHARE_PREFIXES)


def _write_table(ws, df: pd.DataFrame) -> None:
    ws.append([str(c) for c in df.columns])
    for row in df.itertuples(index=False):
        ws.append([None if pd.isna(v) else v.item() if hasattr(v, "item") else v for v in row])
    _style_header(ws, len(df.columns))
    last = len(df) + 1
    for j, name in enumerate(df.columns, start=1):
        letter = get_column_letter(j)
        kind = df[name].dtype.kind
        for r in range(2, last + 1):
            cell = ws.cell(r, j)
            cell.border = Border(bottom=THIN)
            if _is_share(name):
                cell.number_format = "0.0%"
            elif kind in "iu":
                cell.number_format = "#,##0"
            elif kind == "f":
                cell.number_format = "0.00" if "WoE" in name else "0.0"
        if _is_share(name) and not str(name).startswith("ДИ ") and last > 2:
            ws.conditional_formatting.add(
                f"{letter}2:{letter}{last}",
                ColorScaleRule(
                    start_type="min", start_color="FFFFFF", end_type="max", end_color="2370CD"
                ),
            )
    _fit_widths(ws, last)
    _write_notes(ws, df.attrs.get("notes", []), last + 2, len(df.columns))


def _write_notes(ws, notes: list[str], row: int, ncols: int) -> None:
    for text in notes:
        ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=max(ncols, 4))
        cell = ws.cell(row, 1, text)
        cell.font = Font(italic=True, color="666666")
        cell.alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[row].height = 15 * (1 + len(text) // 110)
        row += 1


def _add_bar_chart(
    ws, df: pd.DataFrame, value_col: str, title: str, x_title: str, y_title: str, anchor: str
) -> None:
    n = len(df)
    j = list(df.columns).index(value_col) + 1
    chart = BarChart()
    chart.type = "bar"  # horizontal bars: long Russian category names stay readable
    chart.title = title
    chart.style = 10
    chart.legend = None  # one series
    chart.add_data(Reference(ws, min_col=j, min_row=1, max_row=n + 1), titles_from_data=True)
    chart.set_categories(Reference(ws, min_col=1, min_row=2, max_row=n + 1))
    chart.x_axis.title, chart.y_axis.title = x_title, y_title
    chart.x_axis.delete = chart.y_axis.delete = False
    chart.y_axis.number_format = "0%"
    chart.x_axis.scaling.orientation = "maxMin"  # first row on top
    chart.series[0].graphicalProperties.solidFill = BAR_COLOR
    chart.series[0].graphicalProperties.line.solidFill = BAR_COLOR
    chart.height, chart.width = 9 + 0.5 * n, 20
    ws.add_chart(chart, anchor)


def _summary_sheet(ws, findings: dict, snapshot_date: str) -> None:
    ws.append(["Показатель", "Значение", "Комментарий"])
    _style_header(ws, 3)
    for label, value, fmt, comment in summary_rows(findings):
        ws.append([label, value, comment])
        cell = ws.cell(ws.max_row, 2)
        cell.number_format = fmt
        cell.alignment = Alignment(horizontal="right")
        for c in range(1, 4):
            ws.cell(ws.max_row, c).border = Border(bottom=THIN)
    ws.append([])
    ws.append([NOTE.format(date=snapshot_date)])
    note = ws.cell(ws.max_row, 1)
    note.font = Font(italic=True, color="666666")
    _fit_widths(ws, ws.max_row - 2, hi=70)
    ws.column_dimensions["A"].width = 52
    ws.column_dimensions["B"].width = 14
    ws.column_dimensions["C"].width = 70
    ws.merge_cells(start_row=note.row, start_column=1, end_row=note.row, end_column=3)
    note.alignment = Alignment(wrap_text=True, vertical="top")
    ws.row_dimensions[note.row].height = 32


def build_summary(
    findings: dict,
    tables: dict[str, pd.DataFrame],
    path: Path = SUMMARY,
    snapshot_date: str | None = None,
) -> Path:
    """Write the workbook: «Сводка» from `findings`, the other sheets from `tables`."""
    snapshot_date = snapshot_date or findings.get("landscape", {}).get(
        "snapshot_date", SNAPSHOT_DATE
    )
    wb = Workbook()
    wb.properties.creator = "clinical-trials-analytics"
    wb.properties.title = "Сводка по реестру ClinicalTrials.gov"
    wb.properties.created = wb.properties.modified = FIXED_DATE
    ws = wb.active
    ws.title = SHEETS[0]
    _summary_sheet(ws, findings, snapshot_date)
    for name in SHEETS[1:]:
        _write_table(wb.create_sheet(name), tables[name])
    areas = tables["Области"]
    _add_bar_chart(
        wb["Области"],
        areas,
        "Доля остановленных",
        "10 крупнейших областей: доля остановленных исследований",
        "Область",
        "Доля остановленных, % (итоговые интервенционные)",
        f"{get_column_letter(len(areas.columns) + 2)}2",
    )
    reasons = tables["Причины остановки"]
    _add_bar_chart(
        wb["Причины остановки"],
        reasons,
        "Доля, все спонсоры",
        "Причины остановки интервенционных исследований",
        "Категория причины",
        "Доля остановленных с указанной причиной, %",
        f"{get_column_letter(len(reasons.columns) + 2)}2",
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    _normalise_zip(path)
    return path


def _normalise_zip(path: Path) -> None:
    """openpyxl stamps `modified` and zip times at save: pin both so rebuilds are byte-identical."""
    stamp = FIXED_DATE.strftime("%Y-%m-%dT%H:%M:%SZ")
    with zipfile.ZipFile(path) as zin:
        items = [(i, zin.read(i.filename)) for i in zin.infolist()]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zout:
        for info, data in items:
            if info.filename == "docProps/core.xml":
                data = re.sub(rb"(<dcterms:modified[^>]*>)[^<]*", rb"\g<1>" + stamp.encode(), data)
            zi = zipfile.ZipInfo(info.filename, FIXED_DATE.timetuple()[:6])
            zi.compress_type, zi.external_attr = zipfile.ZIP_DEFLATED, info.external_attr
            zout.writestr(zi, data)


# ---- tables from the marts (same definitions as the notebooks) ----------------------------------


def _with_wilson(k: pd.Series, n: pd.Series) -> pd.DataFrame:
    from clinical_trials.analysis import wilson

    ci = [wilson(int(a), int(b)) for a, b in zip(k, n, strict=True)]
    return pd.DataFrame(
        {
            "share": [c["value"] for c in ci],
            "low": [c["low"] for c in ci],
            "high": [c["high"] for c in ci],
        }
    )


def areas_table(raw: pd.DataFrame) -> pd.DataFrame:
    """Final interventional studies by area (not «другое»), as notebook 01."""
    area = raw[raw["area"] != "другое"].nlargest(10, "n_final").reset_index(drop=True)
    w = _with_wilson(area["n_stopped"], area["n_final"])
    out = pd.DataFrame(
        {
            "Область": area["area"],
            "Итоговых исследований": area["n_final"].astype(int),
            "Остановлено": area["n_stopped"].astype(int),
            "Доля остановленных": w["share"],
            "ДИ 95%, от": w["low"],
            "ДИ 95%, до": w["high"],
        }
    ).sort_values("Доля остановленных", ascending=False, ignore_index=True)
    out.attrs["notes"] = [
        (
            "10 крупнейших областей по числу итоговых интервенционных исследований, "
            "без области «другое» (справочник MeSH→область не нашёл соответствия). "
            "Доля остановленных = остановлено / итоговых; интервал Уилсона, 95%."
        )
    ]
    return out


def reasons_table(raw: pd.DataFrame) -> pd.DataFrame:
    """Stop-reason categories overall and for INDUSTRY / OTHER sponsors, as notebook 02."""
    from clinical_trials.analysis import wilson

    cats = list(RU_CAT)
    cnt = raw["category"].value_counts().reindex(cats).fillna(0).astype(int)
    total = int(cnt.sum())
    out = {"Категория причины": [RU_CAT[c] for c in cats], "Остановлено": cnt.to_numpy()}
    w = [wilson(int(cnt[c]), total) for c in cats]
    out["Доля, все спонсоры"] = [x["value"] for x in w]
    out["ДИ 95%, от"] = [x["low"] for x in w]
    out["ДИ 95%, до"] = [x["high"] for x in w]
    for cls in ("INDUSTRY", "OTHER"):
        sub = raw.loc[raw["lead_sponsor_class"] == cls, "category"].value_counts()
        out[f"Доля, {RU_SPONSOR[cls]}"] = [int(sub.get(c, 0)) / int(sub.sum()) for c in cats]
    return pd.DataFrame(out).sort_values("Доля, все спонсоры", ascending=False, ignore_index=True)


def sponsors_table(final: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    """Stopped share (final interventional) and no-results share (completed) by sponsor class."""
    f = final.set_index("lead_sponsor_class")
    all_r = results.set_index("lead_sponsor_class")
    r = all_r[all_r["n_completed"] >= MIN_SPONSOR_N]
    rows = []
    for cls in r.index.intersection(f.index):
        w = _with_wilson(pd.Series([r.at[cls, "n_no_results_w"]]), pd.Series([r.at[cls, "n_w"]]))
        a = _with_wilson(
            pd.Series([r.at[cls, "n_no_results"]]), pd.Series([r.at[cls, "n_completed"]])
        )
        s = _with_wilson(pd.Series([f.at[cls, "n_stopped"]]), pd.Series([f.at[cls, "n_final"]]))
        rows.append(
            {
                "Тип спонсора": RU_SPONSOR.get(cls, cls),
                "Итоговых исследований": int(f.at[cls, "n_final"]),
                "Доля остановленных": s.at[0, "share"],
                "Завершённых, 2008–2024": int(r.at[cls, "n_w"]),
                "Доля без результатов, 2008–2024": w.at[0, "share"],
                "ДИ 95%, от": w.at[0, "low"],
                "ДИ 95%, до": w.at[0, "high"],
                "Завершённых, все годы": int(r.at[cls, "n_completed"]),
                "Доля без результатов, все годы (вкл. до 2008)": a.at[0, "share"],
            }
        )
    out = pd.DataFrame(rows).sort_values("Доля без результатов, 2008–2024", ignore_index=True)
    omitted = all_r[all_r["n_completed"] < MIN_SPONSOR_N]["n_completed"].sort_values(
        ascending=False
    )
    names = ", ".join(f"{c} {int(n)}" for c, n in omitted.items())
    out.attrs["notes"] = [
        (
            "Доля без результатов = завершённые (COMPLETED) без результатов в реестре / все завершённые. "
            "Основной столбец (и доверительный интервал Уилсона) — завершённые в 2008–2024: база "
            "результатов и обязанность публиковать начались в 2008 году. Столбец «все годы» включает "
            "завершённые до 2008 года, у них результатов не требовалось, поэтому как мера "
            "соблюдения правил он не годится. Это не доля нарушителей: обязанность публиковать "
            "есть не у всех исследований."
        ),
        (
            f"Типы спонсоров с числом завершённых исследований меньше {MIN_SPONSOR_N} не показаны: "
            f"{names or 'нет'} (число завершённых за все годы)."
        ),
    ]
    return out


def scorecard_table() -> pd.DataFrame:
    """Points per bin: refit exactly as notebook 03 (time split, default Scorecard)."""
    from clinical_trials.analysis import q
    from clinical_trials.risk.features import ALLOWED, model_frame, split_by_time
    from clinical_trials.risk.scorecard import Scorecard

    frame = model_frame(q("select * from marts.model_features"))
    train, _ = split_by_time(frame)
    card = Scorecard().fit(train[list(ALLOWED)], train["target"].astype(int))
    return scorecard_view(card.points_table(), len(train))


def scorecard_view(pts: pd.DataFrame, n_train: int) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "Признак": pts["feature"].map(lambda f: RU_FEATURE.get(f, f)),
            "Корзина": [ru_bin(f, str(b)) for f, b in zip(pts["feature"], pts["bin"], strict=True)],
            "Исследований": pts["n"].astype(int),
            "Доля остановленных (обучающая выборка)": pts["event_rate"],
            "WoE": pts["woe"],
            "Баллы": pts["points"],
        }
    )
    base = pts["event_rate"].mul(pts["n"]).sum() / pts["n"].sum()
    out.attrs["notes"] = [
        (
            "Как читать: больше баллов — ниже риск остановки. Шкала: 600 баллов соответствуют шансам "
            "«завершено : остановлено» = 50 : 1, каждые +20 баллов удваивают эти шансы. Итоговый "
            "балл исследования — сумма баллов его корзин по всем признакам."
        ),
        (
            "Модель обучена на исследованиях со стартом 2008–2014 (интервенционные, итоговый статус "
            "COMPLETED, TERMINATED или WITHDRAWN; событие = остановлено, то есть TERMINATED или "
            f"WITHDRAWN); в обучающей выборке {_int(n_train)} исследований, "
            f"доля остановленных {_pct(base)}: это не 14,4% с листа «Сводка», "
            "там знаменатель — все итоговые интервенционные исследования. WoE больше нуля — "
            "безопаснее среднего. Признаки известны при регистрации; связи, а не причины."
        ),
    ]
    return out


SQL_AREAS = """
select area, count(*) filter (where is_final) as n_final,
       count(*) filter (where outcome = 'stopped') as n_stopped
from marts.fct_studies where study_type = 'INTERVENTIONAL' group by 1
"""
SQL_REASONS = """
select s.lead_sponsor_class, c.category
from marts.fct_studies as s inner join marts.stop_reason_category as c using (nct_id)
where s.study_type = 'INTERVENTIONAL' and s.outcome = 'stopped'
"""
SQL_FINAL_BY_SPONSOR = """
select lead_sponsor_class, count(*) filter (where is_final) as n_final,
       count(*) filter (where outcome = 'stopped') as n_stopped
from marts.fct_studies where study_type = 'INTERVENTIONAL' group by 1
"""
SQL_RESULTS_BY_SPONSOR = """
select lead_sponsor_class, count(*) as n_completed,
       count(*) filter (where not has_results) as n_no_results,
       count(*) filter (where completion_year between 2008 and 2024) as n_w,
       count(*) filter (where completion_year between 2008 and 2024 and not has_results)
           as n_no_results_w
from marts.fct_results_reporting group by 1
"""


def fetch_tables() -> dict[str, pd.DataFrame]:
    from clinical_trials.analysis import q

    return {
        "Области": areas_table(q(SQL_AREAS)),
        "Причины остановки": reasons_table(q(SQL_REASONS)),
        "Спонсоры": sponsors_table(q(SQL_FINAL_BY_SPONSOR), q(SQL_RESULTS_BY_SPONSOR)),
        "Модель риска": scorecard_table(),
    }


def main() -> None:
    findings = json.loads(FINDINGS.read_text("utf-8"))
    path = build_summary(findings, fetch_tables(), SUMMARY)
    print(f"{path}  {path.stat().st_size / 1024:.0f} КБ")


if __name__ == "__main__":
    main()
