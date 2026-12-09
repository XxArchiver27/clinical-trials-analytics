# %% [markdown]
# # 05. Публикация результатов завершённых исследований
#
# Вопрос: какая доля завершённых интервенционных исследований не выложила результаты в
# реестр, как это связано с типом спонсора и как быстро результаты появляются.
#
# Совокупность: интервенционные исследования со статусом COMPLETED (`marts.fct_results_reporting`).
# «Результаты в реестре» — раздел результатов (`has_results`). Важная оговорка: обязанность
# выкладывать результаты есть не у всех исследований (она связана с законодательством США и
# типом вмешательства), поэтому доля «без результатов» — не доля нарушителей. Интервалы —
# Уилсона 95%.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from IPython.display import Markdown

from clinical_trials.analysis import (
    PALETTE,
    q,
    record,
    ru_int,
    ru_num,
    ru_pct,
    save_fig,
    setup_style,
    wilson,
)
from clinical_trials.config import SNAPSHOT_DATE

setup_style()
BLUE, ORANGE, GREY = PALETTE[0], PALETTE[1], "#9a9a9a"
print("Срез реестра:", SNAPSHOT_DATE)

# %%
df = q(
    """
    select nct_id, lead_sponsor_class, phase_group, area, completion_year,
           has_results, results_delay_days, has_result_publication
    from marts.fct_results_reporting
    """
)
df["has_results"] = df["has_results"].astype(bool)
n_completed = len(df)
k_no = int((~df.has_results).sum())
share_no_results = wilson(k_no, n_completed)
print(
    f"Завершённых интервенционных: {ru_int(n_completed)}; без результатов в реестре: "
    f"{ru_int(k_no)} = {ru_pct(share_no_results['value'])} "
    f"(95% ДИ {ru_pct(share_no_results['low'])}–{ru_pct(share_no_results['high'])})"
)
# Чувствительность: результаты положено выложить в течение года, поэтому смотрим на тех,
# кто завершился не позднее 2024 года.
old = df[df.completion_year.between(2008, 2024)]
share_no_results_to2024 = wilson(int((~old.has_results).sum()), len(old))
print(f"Завершены в 2008–2024: {ru_pct(share_no_results_to2024['value'])} без результатов")

# %% [markdown]
# ## 1. Доля без результатов по типу спонсора

# %%
RU_SP = {
    "INDUSTRY": "индустрия", "NIH": "NIH", "FED": "федеральные (США)", "NETWORK": "сети",
    "OTHER_GOV": "прочие гос. структуры", "OTHER": "прочие (университеты, клиники)",
}  # fmt: skip
SP_COLOR = dict(zip(RU_SP, PALETTE[:6], strict=True))
g = df.groupby("lead_sponsor_class").agg(n=("has_results", "size"), k=("has_results", "sum"))
g = g[g.n >= 1000]
by_sponsor_class = {}
for cls, r in g.iterrows():
    by_sponsor_class[cls] = {
        "n": int(r.n),
        "share_without_results": wilson(int(r.n - r.k), int(r.n)),
    }
order = sorted(
    by_sponsor_class, key=lambda c: by_sponsor_class[c]["share_without_results"]["value"]
)
pd.DataFrame(
    {
        "тип спонсора": [RU_SP.get(c, c) for c in order],
        "n": [by_sponsor_class[c]["n"] for c in order],
        "без результатов": [
            ru_pct(by_sponsor_class[c]["share_without_results"]["value"]) for c in order
        ],
    }
)

# %%
fig, ax = plt.subplots(figsize=(9, 4.6))
for i, c in enumerate(order):
    v = by_sponsor_class[c]["share_without_results"]
    ax.barh(i, v["value"] * 100, color=SP_COLOR.get(c, GREY), height=0.65)
    ax.hlines(i, v["low"] * 100, v["high"] * 100, color="#333", linewidth=1)
    ax.text(v["high"] * 100 + 0.8, i, ru_pct(v["value"]), va="center", fontsize=9, color="#444")
ax.set_yticks(range(len(order)), [RU_SP.get(c, c) for c in order])
ax.set_xlim(0, 105)
ax.set_xlabel("Доля завершённых исследований без результатов в реестре, % (95% ДИ)")
ax.set_title("Завершённые исследования без результатов — по типу спонсора")
ax.grid(axis="y", visible=False)
save_fig(fig, "05_no_results_by_sponsor")
plt.show()

# %% [markdown]
# ## 2. Скорректированное отношение шансов
#
# Логит: `has_results ~ industry + phase + area + год завершения`, где industry = ведущий
# спонсор INDUSTRY против всех остальных классов вместе. Фаза, область и год завершения —
# **категориальные** поправки (год завершения 2008–2024, чтобы у исследований было время
# на публикацию). OR > 1 — у индустрии шансы выложить результаты выше. Это связь:
# остаются неучтённые различия (тип вмешательства, наличие площадок в США, регуляторный статус).

# %%
m = df[df.completion_year.between(2008, 2024)].copy()
m["industry"] = (m.lead_sponsor_class == "INDUSTRY").astype(int)
m["y"] = m.has_results.astype(int)
m["completion_year"] = m.completion_year.astype(int)


def or_of(formula):
    fit = smf.logit(formula, data=m).fit(disp=False, maxiter=100)
    lo, hi = fit.conf_int().loc["industry"]
    return {
        "value": float(np.exp(fit.params["industry"])),
        "low": float(np.exp(lo)),
        "high": float(np.exp(hi)),
    }


or_crude = or_of("y ~ industry")
or_adj = or_of("y ~ industry + C(phase_group) + C(area) + C(completion_year)")
n_model = len(m)
print(f"Наблюдений в модели: {ru_int(n_model)}")
for name, o in (("грубый", or_crude), ("скорректированный", or_adj)):
    print(
        f"OR {name}: {ru_num(o['value'], 2)} (95% ДИ {ru_num(o['low'], 2)}–{ru_num(o['high'], 2)})"
    )

# %%
fig, ax = plt.subplots(figsize=(8, 2.8))
for i, (name, o) in enumerate(
    (("с поправкой на фазу, область, год", or_adj), ("без поправок", or_crude))
):
    ax.hlines(i, o["low"], o["high"], color="#333", linewidth=1.2)
    ax.plot(o["value"], i, "o", color=BLUE, markersize=8)
    ax.text(o["high"] + 0.1, i, ru_num(o["value"], 2), va="center", fontsize=9, color="#444")
ax.axvline(1, color=GREY, linewidth=1)
ax.set_yticks([0, 1], ["с поправкой на фазу, область, год", "без поправок"])
ax.set_xlabel("Отношение шансов выложить результаты: индустрия против остальных (95% ДИ)")
ax.set_title("Индустриальные спонсоры и публикация результатов")
ax.grid(axis="y", visible=False)
save_fig(fig, "05_odds_ratio")
plt.show()

# %% [markdown]
# ## 3. Задержка публикации результатов
#
# Задержка = дата первой публикации результатов минус дата основного завершения, в днях,
# только для исследований с результатами. Отрицательные значения (результаты раньше даты
# основного завершения) — вероятные ошибки данных: их исключаем из медианы и графика и
# считаем отдельно. Вертикальная линия — 365 дней (срок «в течение года» по правилам США).

# %%
d = df[df.has_results & df.results_delay_days.notna()].copy()
n_neg = int((d.results_delay_days < 0).sum())
d = d[d.results_delay_days >= 0]
median_delay = float(d.results_delay_days.median())
share_within_year = wilson(int((d.results_delay_days <= 365).sum()), len(d))
print(f"С результатами и датой: {ru_int(len(d) + n_neg)}; отрицательных: {n_neg}")
print(
    f"Медианная задержка: {ru_int(median_delay)} дн.; в пределах года: {ru_pct(share_within_year['value'])}"
)
med_ind = float(d[d.lead_sponsor_class == "INDUSTRY"].results_delay_days.median())
med_oth = float(d[d.lead_sponsor_class != "INDUSTRY"].results_delay_days.median())
print(f"Медиана: индустрия {ru_int(med_ind)} дн., остальные {ru_int(med_oth)} дн.")

# %%
bins = np.arange(0, 2161, 60)
fig, ax = plt.subplots()
for name, mask, col in (
    ("индустрия", d.lead_sponsor_class == "INDUSTRY", BLUE),
    ("остальные спонсоры", d.lead_sponsor_class != "INDUSTRY", ORANGE),
):
    x = d.loc[mask, "results_delay_days"].clip(upper=2160)
    ax.hist(x, bins=bins, weights=np.full(len(x), 100 / len(x)), histtype="step", color=col,
            linewidth=1.8, label=f"{name} (n={ru_int(len(x))})")  # fmt: skip
ax.axvline(365, color=GREY, linestyle="--", linewidth=1)
ax.annotate(
    "365 дней", xy=(365, ax.get_ylim()[1] * 0.55), xytext=(700, ax.get_ylim()[1] * 0.55),
    color="#555", fontsize=9, va="center", arrowprops={"arrowstyle": "->", "color": "#888"},
)  # fmt: skip
ax.set_xlabel(
    "Дней от основного завершения до публикации результатов (правее 2160 — в последнем столбце)"
)
ax.set_ylabel("Доля исследований в группе, % на 60 дней")
ax.set_title("Задержка публикации результатов в реестре")
ax.legend()
save_fig(fig, "05_results_delay")
plt.show()

# %% [markdown]
# ## 4. Публикации и цитирования
#
# Связь с публикацией — ссылки типа RESULT на статьи PubMed; цитирования — по OpenAlex
# (сумма по найденным статьям; если статью в OpenAlex найти не удалось, считается 0, поэтому
# нули частично технические). Берём завершённые исследования со связанной публикацией
# результатов.

# %%
pub = q(
    """
    select s.nct_id, s.has_results, s.lead_sponsor_class, s.result_citations
    from marts.fct_studies as s
    where s.study_type = 'INTERVENTIONAL' and s.outcome = 'completed' and s.has_result_publication
    """
)
pub["has_results"] = pub.has_results.astype(bool)
n_pub = len(pub)
median_cit = float(pub.result_citations.median())
share_pub_with = wilson(
    int(df[df.has_results].has_result_publication.sum()), int(df.has_results.sum())
)
share_pub_without = wilson(
    int(df[~df.has_results].has_result_publication.sum()), int((~df.has_results).sum())
)
print(f"Со связанной публикацией: {ru_int(n_pub)}; медиана цитирований: {ru_num(median_cit, 0)}")
print(
    f"Доля со статьёй: среди с результатами {ru_pct(share_pub_with['value'])}, "
    f"среди без результатов {ru_pct(share_pub_without['value'])}"
)

# %%
fig, ax = plt.subplots()
x = pub.result_citations.clip(upper=500)
ax.hist(x, bins=np.arange(0, 505, 10), color=BLUE, weights=np.full(len(x), 100 / len(x)))
ax.axvline(median_cit, color=ORANGE, linewidth=1.5)
ax.text(median_cit + 5, ax.get_ylim()[1] * 0.9, f"медиана {ru_num(median_cit, 0)}", color=ORANGE)
ax.set_xlabel("Цитирований статей с результатами (правее 500 — в последнем столбце)")
ax.set_ylabel("Доля исследований, % на 10 цитирований")
ax.set_title("Цитирования публикаций результатов исследований")
save_fig(fig, "05_citations")
plt.show()

# %% [markdown]
# ## Запись результатов

# %%
record(
    "results_reporting",
    n_completed=n_completed,
    share_completed_without_results=share_no_results,
    share_completed_without_results_2008_2024=share_no_results_to2024,
    by_sponsor_class=by_sponsor_class,
    adjusted_or_industry_vs_other=or_adj,
    crude_or_industry_vs_other=or_crude,
    n_model=n_model,
    median_results_delay_days=median_delay,
    median_results_delay_days_industry=med_ind,
    median_results_delay_days_other=med_oth,
    share_results_within_year=share_within_year,
    n_negative_delay=n_neg,
    median_citations_with_publication=median_cit,
    n_with_publication=n_pub,
    share_publication_given_results=share_pub_with,
    share_publication_given_no_results=share_pub_without,
)
record(
    "headline",
    no_results_share=ru_pct(share_no_results_to2024["value"]),
    no_results_share_ci=(
        f"{ru_pct(share_no_results_to2024['low'])}–{ru_pct(share_no_results_to2024['high'])}"
    ),
    adjusted_or=ru_num(or_adj["value"], 2),
    adjusted_or_text=(
        f"у индустриальных спонсоров шансы выложить результаты в {ru_num(or_adj['value'], 1)} раза "
        f"выше (95% ДИ {ru_num(or_adj['low'], 1)}–{ru_num(or_adj['high'], 1)}), "
        "с поправкой на фазу, область и год"
    ),
    median_delay_days=ru_int(median_delay),
)
# Числа, которые обязана содержать записка (ключи словаря `headline`).
record(
    "headline_memo",
    keys=[
        "n_studies", "stopped_share", "enrollment_share", "gini_scorecard",
        "no_results_share", "adjusted_or", "adjusted_or_text",
    ],
)  # fmt: skip

# %% [markdown]
# ## Вывод

# %%
ind_s = by_sponsor_class["INDUSTRY"]["share_without_results"]["value"]
oth_s = by_sponsor_class["OTHER"]["share_without_results"]["value"]
Markdown(
    f"**Для регулятора и для организаций, финансирующих исследования.** Среди "
    f"{ru_int(len(old))} завершённых в 2008–2024 годах интервенционных исследований без "
    f"результатов в реестре остаются {ru_pct(share_no_results_to2024['value'])} (95% ДИ "
    f"{ru_pct(share_no_results_to2024['low'])}–{ru_pct(share_no_results_to2024['high'])}; "
    f"за всё время — {ru_pct(share_no_results['value'])}). Это не доля нарушителей: обязанность "
    f"публиковать результаты есть не у всех исследований. По типам спонсоров (все годы) без "
    f"результатов остаются {ru_pct(ind_s)} у индустрии и {ru_pct(oth_s)} у прочих. После "
    f"поправки на фазу, область и год завершения отношение шансов выложить результаты у "
    f"индустрии {ru_num(or_adj['value'], 2)} (ДИ {ru_num(or_adj['low'], 2)}–"
    f"{ru_num(or_adj['high'], 2)}), "
    f"то есть различие сохраняется, но это связь, а не доказательство причины. Медианная "
    f"задержка публикации — {ru_int(median_delay)} дн., в пределах года укладывается "
    f"{ru_pct(share_within_year['value'])}. Ограничения: обязанность публиковать результаты "
    f"есть не у всех исследований, так что доля «без результатов» не равна доле нарушений, "
    f"а различие между спонсорами — связь, а не причина; цитирования и связь со статьями зависят от полноты ссылок и сопоставления с OpenAlex."
)
