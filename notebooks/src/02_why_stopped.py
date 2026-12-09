# %% [markdown]
# # 02. Почему исследования останавливают
#
# Поле `whyStopped` — свободный текст, который вносит спонсор. Мы сводим его к одной из
# категорий правилами из `docs/why_stopped_rules.md` (приоритет: безопасность >
# эффективность > COVID-19 > набор > финансирование > бизнес > организация > прочее).
# Разметка и правила описаны в документе; здесь — применение к полному срезу.
#
# Берём **интервенционные** исследования со статусом TERMINATED/WITHDRAWN. Категории
# взаимоисключающие: если названо несколько причин, учтена старшая по приоритету, поэтому
# доли «безопасности» и «эффективности» — это нижние оценки их упоминания. Интервалы —
# Уилсона, 95%.

# %%
import matplotlib.pyplot as plt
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
from clinical_trials.config import FIXTURES_DIR, SNAPSHOT_DATE
from clinical_trials.text.why_stopped import classify

setup_style()
print("Срез реестра:", SNAPSHOT_DATE)

CATS = [
    "enrollment",
    "funding",
    "business",
    "safety",
    "efficacy",
    "covid19",
    "operational",
    "other",
]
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
CAT_COLOR = dict(zip(CATS, [*PALETTE[:7], "#9a9a9a"], strict=True))  # цвет закреплён за категорией

# %% [markdown]
# ## 1. Насколько можно доверять классификатору
#
# Правила писались по размеченной вручную выборке (`dev`), а `holdout` (100 текстов) не
# использовался при настройке. Точность считается здесь же по файлу разметки.
# Разметку и правила сделал один и тот же человек, поэтому цифра на holdout оптимистична;
# на рабочей выборке (`dev`), по которой правила настраивались, точность ниже.
# Оговорка: выборка мала (100 текстов, из них несколько синтетических пустых строк для
# `not_stated`), разметил её один аннотатор, поэтому ДИ широкий, а на реальных текстах
# точность, вероятно, ниже.

# %%
lab = pd.read_csv(FIXTURES_DIR / "why_stopped_labelled.csv")
hold = lab[lab.split == "holdout"].copy()
hold["pred"] = hold.why_stopped.map(classify)
dev = lab[lab.split == "dev"].copy()
dev_acc = float((dev.why_stopped.map(classify) == dev.label).mean())
acc = float((hold.pred == hold.label).mean())
acc_ci = wilson(int((hold.pred == hold.label).sum()), len(hold))
print(f"Точность на dev (рабочая выборка, {len(dev)} текстов): {ru_pct(dev_acc)}")
print(
    f"Точность на holdout: {ru_pct(acc)} ({len(hold)} текстов; 95% ДИ "
    f"{ru_pct(acc_ci['low'])}–{ru_pct(acc_ci['high'])})"
)
recall = (
    hold.assign(ok=hold.pred == hold.label)
    .groupby("label")
    .agg(n=("ok", "size"), верно=("ok", "sum"))
    .assign(recall=lambda d: (d["верно"] / d.n).map(ru_pct))
)
recall

# %% [markdown]
# ## 2. Причины остановки в целом

# %%
df = q(
    """
    select s.nct_id, s.phase_group, s.lead_sponsor_class, s.start_year,
           extract(year from s.completion_date)::int as stop_year,
           c.category
    from marts.fct_studies as s
    inner join marts.stop_reason_category as c using (nct_id)
    where s.study_type = 'INTERVENTIONAL' and s.outcome = 'stopped'
    """
)
n_stopped_all = int(
    q(
        "select count(*) n from marts.fct_studies "
        "where study_type = 'INTERVENTIONAL' and outcome = 'stopped'"
    ).n[0]
)
n_with_reason = len(df)
share_with_reason = n_with_reason / n_stopped_all
print(
    f"Остановлено интервенционных: {ru_int(n_stopped_all)}; с указанной причиной: "
    f"{ru_int(n_with_reason)} ({ru_pct(share_with_reason)})"
)

cnt = df.category.value_counts().reindex(CATS).fillna(0).astype(int)
share_by_category = {c: wilson(int(cnt[c]), n_with_reason) for c in CATS}
tbl = pd.DataFrame(
    {
        "категория": [RU_CAT[c] for c in CATS],
        "n": cnt.to_numpy(),
        "доля": [ru_pct(share_by_category[c]["value"]) for c in CATS],
        "95% ДИ": [
            f"{ru_pct(share_by_category[c]['low'])}–{ru_pct(share_by_category[c]['high'])}"
            for c in CATS
        ],
    }
)
tbl

# %%
order = sorted(CATS, key=lambda c: share_by_category[c]["value"])
fig, ax = plt.subplots(figsize=(9, 4.8))
for i, c in enumerate(order):
    v = share_by_category[c]
    ax.barh(i, v["value"] * 100, color=CAT_COLOR[c], height=0.65)
    ax.hlines(i, v["low"] * 100, v["high"] * 100, color="#333", linewidth=1)
    ax.text(v["high"] * 100 + 0.4, i, ru_pct(v["value"]), va="center", fontsize=9, color="#444")
ax.set_yticks(range(len(order)), [RU_CAT[c] for c in order])
ax.set_xlabel("Доля остановленных исследований с указанной причиной, % (95% ДИ)")
ax.set_title("Причины остановки интервенционных исследований")
ax.grid(axis="y", visible=False)
save_fig(fig, "02_reasons_overall")
plt.show()

# %% [markdown]
# ## 3. По фазам и типу спонсора
#
# Доли внутри группы суммируются до 100%; группы меньше 300 исследований не показываем.

# %%
RU_PHASE = {
    "early_phase1": "ранняя фаза 1", "phase1": "фаза 1", "phase1_2": "фаза 1/2",
    "phase2": "фаза 2", "phase2_3": "фаза 2/3", "phase3": "фаза 3", "phase4": "фаза 4",
    "na": "без фазы (N/A)",
}  # fmt: skip
RU_SPONSOR = {
    "INDUSTRY": "индустрия", "OTHER": "прочие (университеты, клиники)", "NIH": "NIH",
    "OTHER_GOV": "прочие гос. структуры", "FED": "федеральные (США)", "NETWORK": "сети",
}  # fmt: skip


def stacked(col, names, fname, title):
    sub = df[df[col].isin(names)]
    ct = pd.crosstab(sub[col], sub.category).reindex(columns=CATS, fill_value=0)
    ct = ct[ct.sum(axis=1) >= 300]
    sh = ct.div(ct.sum(axis=1), axis=0) * 100
    sh = sh.loc[[k for k in names if k in sh.index]]
    labels = [f"{names[k]} (n={ru_int(ct.loc[k].sum())})" for k in sh.index]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    left = pd.Series(0.0, index=sh.index)
    for c in CATS:
        ax.barh(labels, sh[c], left=left, color=CAT_COLOR[c], label=RU_CAT[c], height=0.7)
        left += sh[c]
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Доля среди остановленных с указанной причиной, %")
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8.5)
    save_fig(fig, fname)
    plt.show()
    return ct


ct_phase = stacked("phase_group", RU_PHASE, "02_reasons_by_phase", "Причины остановки по фазам")
ct_sponsor = stacked(
    "lead_sponsor_class", RU_SPONSOR, "02_reasons_by_sponsor", "Причины остановки по типу спонсора"
)


# %%
def share_of(ct, key, cat):
    return ct.loc[key, cat] / ct.loc[key].sum()


ind, oth = "INDUSTRY", "OTHER"
share_by_sponsor = {
    k: {c: wilson(int(ct_sponsor.loc[k, c]), int(ct_sponsor.loc[k].sum())) for c in CATS}
    for k in (ind, oth)
}
print(
    "Набор участников:",
    f"индустрия {ru_pct(share_by_sponsor[ind]['enrollment']['value'])},",
    f"прочие спонсоры {ru_pct(share_by_sponsor[oth]['enrollment']['value'])}",
)
print(
    "Решение спонсора/бизнес:",
    f"индустрия {ru_pct(share_by_sponsor[ind]['business']['value'])},",
    f"прочие спонсоры {ru_pct(share_by_sponsor[oth]['business']['value'])}",
)

# %% [markdown]
# ## 4. Доля COVID-19 по годам
#
# Год — по полю `completion_date` (для остановленных исследований это дата остановки,
# фактическая или внесённая спонсором). Берём годы с не менее чем 300 остановленными
# исследованиями с указанной причиной.

# %%
cv = df.dropna(subset=["stop_year"]).copy()
cv = cv[cv.stop_year.between(2015, 2026)]
g = cv.groupby("stop_year").agg(
    n=("category", "size"), k=("category", lambda s: (s == "covid19").sum())
)
g = g[g.n >= 300]
covid_by_year = {int(y): wilson(int(r.k), int(r.n)) for y, r in g.iterrows()}
fig, ax = plt.subplots()
ys = list(covid_by_year)
ax.fill_between(
    ys,
    [covid_by_year[y]["low"] * 100 for y in ys],
    [covid_by_year[y]["high"] * 100 for y in ys],
    color=CAT_COLOR["covid19"],
    alpha=0.2,
    linewidth=0,
)
ax.plot(ys, [covid_by_year[y]["value"] * 100 for y in ys], color=CAT_COLOR["covid19"], marker="o")
ax.set_ylim(bottom=0)
ax.set_xlabel("Год остановки (по дате завершения в реестре)")
ax.set_ylabel("Доля причины COVID-19, %")
ax.set_title("Доля остановок с причиной COVID-19 (95% ДИ)")
save_fig(fig, "02_covid_share_by_year")
plt.show()
peak_y = max(covid_by_year, key=lambda y: covid_by_year[y]["value"])
print(f"Максимум доли COVID-19: {peak_y} год, {ru_pct(covid_by_year[peak_y]['value'])}")

# %% [markdown]
# ## Запись результатов

# %%
acc_dict = {"classifier_holdout_accuracy": acc, "classifier_holdout_n": len(hold)}
record(
    "why_stopped",
    share_by_category=share_by_category,
    n_stopped_interventional=n_stopped_all,
    n_with_reason=n_with_reason,
    share_with_reason=share_with_reason,
    share_by_sponsor_industry=share_by_sponsor[ind],
    share_by_sponsor_other=share_by_sponsor[oth],
    covid_share_by_year=covid_by_year,
    covid_peak_year=peak_y,
    classifier_holdout_accuracy_ci=acc_ci,
    classifier_dev_accuracy=dev_acc,
    **acc_dict,
)
top = max(CATS, key=lambda c: share_by_category[c]["value"])
sorted_named = sorted(
    (c for c in CATS if c != "other"), key=lambda c: -share_by_category[c]["value"]
)
record(
    "headline",
    top_stop_reason=RU_CAT[sorted_named[0]],
    top_stop_reason_share=ru_pct(share_by_category[sorted_named[0]]["value"]),
    enrollment_share=ru_pct(share_by_category["enrollment"]["value"]),
    safety_share=ru_pct(share_by_category["safety"]["value"]),
    efficacy_share=ru_pct(share_by_category["efficacy"]["value"]),
    other_reason_share=ru_pct(share_by_category["other"]["value"]),
    classifier_accuracy=(
        f"{ru_pct(acc, 0)} на {len(hold)} отложенных текстах "
        f"(на рабочей выборке {ru_pct(dev_acc, 0)})"
    ),
)

# %% [markdown]
# ## Вывод

# %%
sn = sorted_named
Markdown(
    f"**Для регулятора и для спонсора, планирующего набор.** Среди {ru_int(n_with_reason)} "
    f"остановленных интервенционных исследований с указанной причиной чаще всего названа "
    f"«{RU_CAT[sn[0]]}» ({ru_pct(share_by_category[sn[0]]['value'])}), далее «{RU_CAT[sn[1]]}» "
    f"({ru_pct(share_by_category[sn[1]]['value'])}); безопасность и эффективность вместе — "
    f"{ru_pct(share_by_category['safety']['value'] + share_by_category['efficacy']['value'])}, "
    f"то есть научные причины встречаются заметно реже организационных и коммерческих. "
    f"У индустрии чаще, чем у прочих спонсоров, причина — решение спонсора "
    f"({ru_pct(share_by_sponsor[ind]['business']['value'])} против "
    f"{ru_pct(share_by_sponsor[oth]['business']['value'])}). Ограничения: текст пишет сам "
    f"спонсор, причина указана лишь у {ru_pct(share_with_reason)} остановленных; "
    f"классификатор даёт {ru_pct(acc, 0)} точности на {len(hold)} отложенных текстах "
    f"({ru_pct(dev_acc, 0)} на рабочей выборке; разметку и правила делал один человек, так что "
    f"цифра на holdout оптимистична), а {ru_pct(share_by_category['other']['value'])} "
    f"текстов остаются в «прочем», так что доли — оценка, а не точный подсчёт."
)
