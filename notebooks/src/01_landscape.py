# %% [markdown]
# # 01. Ландшафт клинических исследований
#
# По данным реестра ClinicalTrials.gov на дату среза (см. ниже). Вопросы: сколько исследований
# в реестре, как они распределены по годам старта, областям и странам, какая доля
# завершённых исследований была остановлена досрочно.
#
# Год старта — из поля `start_date`; для исследований, ещё не начавшихся на дату среза, это
# плановая дата, поэтому последние столбцы включают запланированные старты.
#
# Определения (одни и те же во всём проекте): исход `completed` = COMPLETED; `stopped` =
# TERMINATED или WITHDRAWN; `active` = набор идёт или запланирован; остальное — `other`.
# **Итоговым** (`is_final`) считается исследование со статусом COMPLETED, TERMINATED или
# WITHDRAWN. Доля остановленных = `stopped / is_final` среди интервенционных исследований
# (в наблюдательных остановка устроена иначе). Интервалы — Уилсона, 95%.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown

from clinical_trials.analysis import (
    PALETTE,
    q,
    record,
    ru_int,
    ru_pct,
    save_fig,
    setup_style,
    wilson,
)
from clinical_trials.config import SNAPSHOT_DATE

setup_style()
BLUE, ORANGE, GREEN, GREY = PALETTE[0], PALETTE[1], PALETTE[2], "#9a9a9a"
print("Срез реестра:", SNAPSHOT_DATE)

# %% [markdown]
# ## 1. Масштаб и состав реестра

# %%
tot = q(
    """
    select count(*) as n_studies,
           count(*) filter (where study_type = 'INTERVENTIONAL') as n_interventional,
           count(*) filter (where study_type = 'INTERVENTIONAL' and is_final) as n_final,
           count(*) filter (where study_type = 'INTERVENTIONAL' and outcome = 'stopped') as n_stopped,
           count(*) filter (where area = 'другое') as n_area_other
    from marts.fct_studies
    """
).iloc[0]
n_studies, n_interv = int(tot.n_studies), int(tot.n_interventional)
n_final, n_stopped = int(tot.n_final), int(tot.n_stopped)
share_stopped = wilson(n_stopped, n_final)
share_area_other = int(tot.n_area_other) / n_studies
print(f"Всего исследований: {ru_int(n_studies)}; интервенционных: {ru_int(n_interv)}")
print(
    f"Итоговых интервенционных: {ru_int(n_final)}, из них остановлено {ru_int(n_stopped)} "
    f"= {ru_pct(share_stopped['value'])} (95% ДИ {ru_pct(share_stopped['low'])}–"
    f"{ru_pct(share_stopped['high'])})"
)
print(f"Область «другое» (в справочнике MeSH→область не найдено): {ru_pct(share_area_other)}")

# %%
status = q(
    """
    select overall_status, outcome, count(*) as n
    from marts.fct_studies where study_type = 'INTERVENTIONAL'
    group by 1, 2 order by n desc
    """
)
status["share"] = status["n"] / status["n"].sum()
RU_STATUS = {
    "COMPLETED": "завершено",
    "UNKNOWN": "статус неизвестен",
    "RECRUITING": "идёт набор",
    "TERMINATED": "остановлено досрочно",
    "NOT_YET_RECRUITING": "набор не начат",
    "ACTIVE_NOT_RECRUITING": "набор окончен, идёт исследование",
    "WITHDRAWN": "отозвано до начала",
    "ENROLLING_BY_INVITATION": "набор по приглашению",
    "SUSPENDED": "приостановлено",
    "WITHHELD": "данные скрыты",
    "NO_LONGER_AVAILABLE": "больше не доступно",
    "AVAILABLE": "доступно",
    "TEMPORARILY_NOT_AVAILABLE": "временно недоступно",
    "APPROVED_FOR_MARKETING": "одобрено к применению",
}
OUT_COLOR = {"completed": BLUE, "stopped": ORANGE, "active": GREEN, "other": GREY}
status["label"] = status["overall_status"].map(RU_STATUS).fillna(status["overall_status"])
status[["label", "n", "share"]].assign(share=lambda d: d.share.map(ru_pct))

# %%
fig, ax = plt.subplots(figsize=(9, 4.8))
s = status.iloc[::-1]
ax.barh(s["label"], s["share"] * 100, color=[OUT_COLOR[o] for o in s["outcome"]], height=0.65)
for y, v in enumerate(s["share"] * 100):
    ax.text(v + 0.4, y, f"{v:.1f}".replace(".", ",") + "%", va="center", color="#444", fontsize=9)
ax.set_xlabel("Доля интервенционных исследований, %")
ax.set_title("Статусы интервенционных исследований")
ax.grid(axis="y", visible=False)
handles = [plt.Rectangle((0, 0), 1, 1, color=OUT_COLOR[k]) for k in OUT_COLOR]
ax.legend(
    handles,
    ["завершено", "остановлено", "активно", "прочее"],
    title="Исход",
    loc="lower right",
)
save_fig(fig, "01_status_shares")
plt.show()

# %% [markdown]
# ## 2. Исследования по годам старта и областям
#
# Область — одна на исследование: первая подходящая по приоритету верхнеуровневая категория
# MeSH из условий. Если подходящей нет, исследование попадает в «другое».

# %%
by_year = q(
    """
    select start_year, count(*) as n
    from marts.fct_studies
    where start_year between 1999 and 2026
    group by 1 order by 1
    """
)
n_with_start = int(q("select count(*) n from marts.fct_studies where start_year is not null").n[0])
# пик ищем только по полным годам: у текущего года в реестре есть и плановые старты
full_years = by_year[by_year.start_year < int(SNAPSHOT_DATE[:4])]
peak = full_years.loc[full_years.n.idxmax()]
print(f"Пик по году старта: {int(peak.start_year)} ({ru_int(peak.n)} исследований)")

fig, ax = plt.subplots()
ax.bar(by_year["start_year"], by_year["n"], color=BLUE, width=0.75)
ax.set_xlabel("Год старта исследования")
ax.set_ylabel("Число исследований, шт.")
ax.set_title("Новые исследования по годам старта (включая запланированные)")
ax.grid(axis="x", visible=False)
save_fig(fig, "01_studies_by_year")
plt.show()

# %%
area_year = q(
    """
    select area, start_year, sum(n_studies) as n
    from marts.fct_area_year
    where start_year between 2005 and 2025
    group by 1, 2
    """
)
top_areas = area_year[area_year.area != "другое"].groupby("area").n.sum().nlargest(6).index.tolist()
AREA_COLOR = {a: PALETTE[i] for i, a in enumerate(top_areas)}
pivot = area_year[area_year.area.isin(top_areas)].pivot(
    index="start_year", columns="area", values="n"
)
fig, ax = plt.subplots()
for a in top_areas:
    ax.plot(pivot.index, pivot[a], color=AREA_COLOR[a], label=a, linewidth=1.8)
ax.set_xlabel("Год старта исследования")
ax.set_ylabel("Число исследований, шт.")
ax.set_title("Шесть крупнейших областей: исследования по годам старта")
ax.legend(ncol=2, loc="upper left")
ax.set_ylim(bottom=0)
save_fig(fig, "01_studies_by_area_year")
plt.show()

# %% [markdown]
# ## 3. Доля остановленных по областям
#
# Берём итоговые интервенционные исследования. Область «другое» исключена из рейтинга как
# неинформативная (её доля — см. выше), но учтена в общих числах.

# %%
area = q(
    """
    select area,
           count(*) as n_studies,
           count(*) filter (where is_final) as n_final,
           count(*) filter (where outcome = 'stopped') as n_stopped
    from marts.fct_studies
    where study_type = 'INTERVENTIONAL'
    group by 1
    """
)
area = area[area.area != "другое"].nlargest(10, "n_final").copy()
ci = [wilson(k, n) for k, n in zip(area.n_stopped, area.n_final, strict=True)]
area["share"] = [c["value"] for c in ci]
area["low"] = [c["low"] for c in ci]
area["high"] = [c["high"] for c in ci]
area = area.sort_values("share")
area.assign(share=area.share.map(ru_pct), low=area.low.map(ru_pct), high=area.high.map(ru_pct))[
    ["area", "n_final", "n_stopped", "share", "low", "high"]
]

# %%
fig, ax = plt.subplots(figsize=(9, 5))
x = area["share"] * 100
ax.hlines(area["area"], area["low"] * 100, area["high"] * 100, color="#555", linewidth=1.2)
ax.plot(x, area["area"], "o", color=ORANGE, markersize=7)
ax.axvline(share_stopped["value"] * 100, color=BLUE, linewidth=1.2, linestyle="--")
ax.text(
    share_stopped["value"] * 100 + 0.2,
    0.0,
    "в целом " + ru_pct(share_stopped["value"]),
    color=BLUE,
    fontsize=9,
    va="bottom",
)
ax.set_xlabel("Доля остановленных среди итоговых интервенционных исследований, % (95% ДИ)")
ax.set_title("Остановленные исследования по областям (10 крупнейших)")
ax.grid(axis="y", visible=False)
save_fig(fig, "01_stopped_share_by_area")
plt.show()

# %% [markdown]
# ## 4. Динамика доли остановленных
#
# Для последних лет старта итоговых исследований мало (многие ещё идут), и среди итоговых
# непропорционально много быстро остановленных: такие значения занижены/смещены, поэтому
# ряд ограничен 2025 годом, а интервалы показывают неопределённость.

# %%
yr = q(
    """
    select start_year,
           count(*) filter (where is_final) as n_final,
           count(*) filter (where outcome = 'stopped') as n_stopped
    from marts.fct_studies
    where study_type = 'INTERVENTIONAL' and start_year between 2000 and 2025
    group by 1 order by 1
    """
)
ci = [wilson(k, n) for k, n in zip(yr.n_stopped, yr.n_final, strict=True)]
yr["share"] = [c["value"] * 100 for c in ci]
yr["low"] = [c["low"] * 100 for c in ci]
yr["high"] = [c["high"] * 100 for c in ci]

fig, ax = plt.subplots()
ax.fill_between(yr.start_year, yr.low, yr.high, color=ORANGE, alpha=0.18, linewidth=0)
ax.plot(yr.start_year, yr.share, color=ORANGE, linewidth=1.8)
ax.set_ylim(bottom=0)
ax.set_xlabel("Год старта исследования")
ax.set_ylabel("Доля остановленных среди итоговых, %")
ax.set_title("Доля остановленных исследований по году старта (95% ДИ)")
save_fig(fig, "01_stopped_share_by_year")
plt.show()
rng = yr[yr.start_year.between(2008, 2020)]["share"]
print(
    f"В 2008–2020 годах доля колеблется от {rng.min():.1f}% до {rng.max():.1f}%".replace(".", ",")
)

# %% [markdown]
# ## 5. Страны
#
# Считаем исследования, у которых есть хотя бы одна площадка в стране (многоцентровое
# исследование учитывается в каждой своей стране). Названия стран — как в реестре.

# %%
countries = q(
    """
    select country, count(distinct nct_id) as n
    from raw.locations
    where country is not null
    group by 1 order by n desc limit 15
    """
)
with_loc = int(q("select count(distinct nct_id) n from raw.locations").n[0])
RU_COUNTRY = {
    "United States": "США", "China": "Китай", "France": "Франция", "Canada": "Канада",
    "United Kingdom": "Великобритания", "Germany": "Германия", "Turkey (Türkiye)": "Турция",
    "Italy": "Италия", "Spain": "Испания", "Egypt": "Египет", "South Korea": "Южная Корея",
    "Belgium": "Бельгия", "Netherlands": "Нидерланды", "Taiwan": "Тайвань", "Denmark": "Дания",
    "Australia": "Австралия", "Japan": "Япония", "Brazil": "Бразилия", "Israel": "Израиль",
    "India": "Индия", "Poland": "Польша", "Switzerland": "Швейцария", "Sweden": "Швеция",
    "Russian Federation": "Россия", "Mexico": "Мексика", "Austria": "Австрия",
    "Hong Kong": "Гонконг", "Thailand": "Таиланд", "Iran, Islamic Republic of": "Иран",
    "Pakistan": "Пакистан", "Norway": "Норвегия",
}  # fmt: skip
countries["label"] = countries.country.map(RU_COUNTRY).fillna(countries.country)
countries["share"] = countries.n / with_loc
fig, ax = plt.subplots(figsize=(9, 5.2))
c = countries.iloc[::-1]
ax.barh(c.label, c.n, color=BLUE, height=0.65)
for y, (n, sh) in enumerate(zip(c.n, c.share, strict=True)):
    ax.text(
        n + c.n.max() * 0.01,
        y,
        f"{ru_int(n)} ({ru_pct(sh, 0)})",
        va="center",
        fontsize=9,
        color="#444",
    )
ax.set_xlim(0, c.n.max() * 1.22)
ax.set_xlabel("Число исследований с площадкой в стране, шт.")
ax.set_title("Топ-15 стран по числу исследований")
ax.grid(axis="y", visible=False)
save_fig(fig, "01_top_countries")
plt.show()
us_share = float(countries.loc[countries.country == "United States", "share"].iloc[0])
print(f"Исследований с указанными площадками: {ru_int(with_loc)} из {ru_int(n_studies)}")

# %% [markdown]
# ## Запись результатов

# %%
by_area_top = [
    {
        "area": r.area,
        "n_final": int(r.n_final),
        "n_stopped": int(r.n_stopped),
        "share_stopped": {"value": r.share, "low": r.low, "high": r.high},
    }
    for r in area.sort_values("n_final", ascending=False).itertuples()
]
record(
    "landscape",
    snapshot_date=SNAPSHOT_DATE,
    n_studies=n_studies,
    n_interventional=n_interv,
    n_final_interventional=n_final,
    n_stopped_interventional=n_stopped,
    share_stopped_final=share_stopped,
    share_area_other={"value": share_area_other},
    by_area_top=by_area_top,
    peak_start_year=int(peak.start_year),
    share_country_us=us_share,
    n_with_locations=with_loc,
)
record(
    "headline",
    n_studies=ru_int(n_studies),
    n_interventional=ru_int(n_interv),
    stopped_share=ru_pct(share_stopped["value"]),
    stopped_share_ci=f"{ru_pct(share_stopped['low'])}–{ru_pct(share_stopped['high'])}",
    area_other_share=ru_pct(share_area_other, 0),
)

# %% [markdown]
# ## Вывод

# %%
top_hi, top_lo = area.iloc[-1], area.iloc[0]
Markdown(
    f"**Для спонсора, планирующего исследование.** Из {ru_int(n_final)} итоговых "
    f"интервенционных исследований досрочно остановлено {ru_pct(share_stopped['value'])} "
    f"(95% ДИ {ru_pct(share_stopped['low'])}–{ru_pct(share_stopped['high'])}) — это базовая "
    f"ставка риска, с которой стоит сверять собственный план. Доля сильно зависит от области: "
    f"от {ru_pct(top_lo.share)} ({top_lo.area}) до {ru_pct(top_hi.share)} ({top_hi.area}) среди "
    f"десяти крупнейших, а у соседних областей интервалы пересекаются, поэтому тонко "
    f"ранжировать их нельзя. Ограничения: область определена автоматически по MeSH и "
    f"{ru_pct(share_area_other, 0)} исследований попали в «другое»; статусы вносят сами "
    f"спонсоры, а у последних лет старта итоговых исследований мало. Это описание связей в "
    f"реестре, а не причин остановки."
)
