# %% [markdown]
# # 04. Сколько длятся исследования и чем они заканчиваются
#
# Вопрос: за какое время исследование доходит до конца (завершение или остановка), как
# быстро накапливаются остановки у разных типов спонсоров и какие признаки связаны с
# более высоким риском остановки.
#
# **Совокупность:** интервенционные исследования с датой старта, известной до месяца или
# дня, старт в 2008–2021 годах (`marts.fct_studies`).
#
# **Время и события.** Начало отсчёта — дата старта. Конец — **фактическая** дата
# завершения (`completion_date`; если её нет, дата первичного завершения) у исследований
# со статусами COMPLETED, TERMINATED, WITHDRAWN. Два конкурирующих события: *завершено*
# (COMPLETED) и *остановлено* (TERMINATED, WITHDRAWN). Исследования с другим статусом
# (идут, приостановлены, UNKNOWN) **цензурируются на дату среза**. Их плановые даты окончания
# не используются: у действующих исследований это прогноз спонсора, а не факт.
#
# Почему именно так. В выгрузку не попал признак «фактическая/плановая» для дат
# (`ACTUAL`/`ESTIMATED`), поэтому мы опираемся на правило реестра: у финальных статусов
# дата завершения должна быть фактической. Это допущение, а не проверенный факт.
# Для WITHDRAWN исследование, как правило, не начиналось, и «длительность» — разница между
# плановым стартом и датой снятия; такие случаи входят в «остановлено», а чувствительность
# к ним проверена отдельно.

# %%
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import proportional_hazard_test
from lifelines.utils import median_survival_times

from clinical_trials.analysis import (
    PALETTE,
    q,
    record,
    ru_int,
    ru_num,
    ru_pct,
    save_fig,
    setup_style,
)
from clinical_trials.config import SNAPSHOT_DATE

setup_style()
T0 = time.time()
SNAP = pd.Timestamp(SNAPSHOT_DATE)
GREY = "#9a9a9a"
H5 = 1826  # 5 лет в днях
print("Срез реестра:", SNAPSHOT_DATE)

# %%
raw = q(
    """
    select nct_id, overall_status, phase_group, lead_sponsor_class, area, start_date,
           completion_date, primary_completion_date, last_update_post_date
    from marts.fct_studies
    where study_type = 'INTERVENTIONAL'
      and start_date_precision in ('day', 'month')
      and start_year between 2008 and 2021
    """
)
for c in ("start_date", "completion_date", "primary_completion_date", "last_update_post_date"):
    raw[c] = pd.to_datetime(raw[c])
n_cohort = len(raw)

FINAL = {"COMPLETED": 2, "TERMINATED": 1, "WITHDRAWN": 1}  # 1 = остановлено, 2 = завершено
raw["final"] = raw.overall_status.isin(FINAL)
raw["end"] = raw.completion_date
raw["end_source"] = np.where(raw.end.notna(), "completion", None)
fb = raw.final & raw.end.isna() & raw.primary_completion_date.notna()
raw.loc[fb, "end"] = raw.loc[fb, "primary_completion_date"]
raw.loc[fb, "end_source"] = "primary_completion"
n_fallback = int(fb.sum())

# Качество данных: финальный статус без даты конца, дата конца после среза, конец раньше старта.
no_end = raw.final & raw.end.isna()
future_end = raw.final & (raw.end > SNAP)
neg = raw.final & (raw.end < raw.start_date)
n_no_end, n_future_end, n_neg = int(no_end.sum()), int(future_end.sum()), int(neg.sum())
d = raw[~(no_end | future_end | neg)].copy()
n_dropped = n_cohort - len(d)

d["event"] = d.overall_status.map(FINAL).fillna(0).astype(int)  # 0 = цензура
d["stop_date"] = np.where(d.event > 0, d.end, SNAP)
d["stop_date"] = pd.to_datetime(d["stop_date"])
d["days"] = (d.stop_date - d.start_date).dt.days
# Исследования, у которых старт позже даты среза (плановый старт в будущем), нельзя наблюдать.
future_start = d.days < 0
n_future_start = int(future_start.sum())
d = d[~future_start].copy()
d["any_end"] = (d.event > 0).astype(int)
d["start_year"] = d.start_date.dt.year

n = len(d)
n_comp, n_stop, n_cens = (int((d.event == k).sum()) for k in (2, 1, 0))
print(
    f"Совокупность: {ru_int(n_cohort)}; исключено {ru_int(n_cohort - n)} "
    f"(финальный статус без даты конца: {n_no_end}; дата конца после среза: {n_future_end}; "
    f"конец раньше старта: {n_neg}; старт после среза: {n_future_start}). "
    f"Дата первичного завершения вместо завершения: {n_fallback}."
)
print(
    f"В анализе {ru_int(n)}: завершено {ru_int(n_comp)}, остановлено {ru_int(n_stop)}, "
    f"цензурировано {ru_int(n_cens)} ({ru_pct(n_cens / n)})"
)
print(d[d.event == 0].overall_status.value_counts().to_dict())

# %% [markdown]
# Заметная часть исследований — цензурированные: у них нет фактической даты конца, и
# значительную долю составляют записи со статусом UNKNOWN (реестр давно не обновлялся).
# Цензурирование на дату среза предполагает, что они всё ещё идут, а это занижает частоту
# событий. Чувствительность к этому допущению — в разделе 3.

# %% [markdown]
# ## 1. Время до окончания исследования (Каплан–Майер)
#
# Событие — любое окончание (завершение или остановка). Медиана — время, к которому
# закончилась половина исследований; 95% ДИ — из лайфлайнс (формула Гринвуда, лог-лог).

# %%
RU_PH = {
    "early_phase1": "ранняя фаза 1", "phase1": "фаза 1", "phase1_2": "фаза 1/2",
    "phase2": "фаза 2", "phase2_3": "фаза 2/3", "phase3": "фаза 3", "phase4": "фаза 4",
    "na": "без фазы (N/A)",
}  # fmt: skip
PH_COLOR = dict(zip(RU_PH, PALETTE + ["#4d4d4d"], strict=False))
ph_counts = d.phase_group.value_counts()
phases = [p for p in RU_PH if ph_counts.get(p, 0) >= 500]

median_by_phase, km_curves = {}, {}
for p in phases:
    s = d[d.phase_group == p]
    kmf = KaplanMeierFitter().fit(s.days, s.any_end, label=RU_PH[p])
    ci = median_survival_times(kmf.confidence_interval_)
    med, lo, hi = kmf.median_survival_time_, ci.iloc[0, 0], ci.iloc[0, 1]
    median_by_phase[p] = {"value": med, "low": lo, "high": hi, "n": len(s)}
    km_curves[p] = kmf
pd.DataFrame(
    {
        "фаза": [RU_PH[p] for p in phases],
        "n": [ru_int(median_by_phase[p]["n"]) for p in phases],
        "медиана, дн.": [ru_int(median_by_phase[p]["value"]) for p in phases],
        "95% ДИ": [
            f"{ru_int(median_by_phase[p]['low'])}–{ru_int(median_by_phase[p]['high'])}"
            for p in phases
        ],
    }
)

# %%
fig, ax = plt.subplots(figsize=(10, 5))
for p in phases:
    km = km_curves[p]
    ax.step(km.timeline / 365.25, km.survival_function_.iloc[:, 0], where="post",
            color=PH_COLOR[p], label=RU_PH[p])  # fmt: skip
ax.axhline(0.5, color=GREY, linewidth=1, linestyle=":")
ax.set_xlim(0, 12)
ax.set_ylim(0, 1.02)
ax.set_xlabel("Лет с начала исследования")
ax.set_ylabel("Доля ещё не закончившихся исследований")
ax.set_title("Время до окончания исследования по фазам (Каплан–Майер)")
ax.legend(ncol=2)
save_fig(fig, "04_km_by_phase")
plt.show()

# %% [markdown]
# ## 2. Кумулятивная частота остановки за 5 лет (конкурирующие риски)
#
# Завершение и остановка исключают друг друга, поэтому «1 − Каплан–Майер» по остановке
# завысил бы долю остановленных (он считает, что завершившиеся ещё могли бы остановиться).
# Используем оценку Аалена–Йохансена: доля исследований, остановленных к 5 годам, при том что
# часть к этому моменту уже завершилась. Оценка написана на numpy (по дням, векторно);
# 95% ДИ — перцентильный бутстреп, 200 повторов внутри класса спонсора, seed 42.
# (Реализация `AalenJohansenFitter` из lifelines требует разрыва связей добавлением шума,
# а у нас много совпадающих дат, поэтому для точечной оценки мы сверяем с ней результат.)


# %%
def cif_stop(days: np.ndarray, event: np.ndarray, horizon: int) -> float:
    """Aalen–Johansen CIF of event 1 at `horizon` days (event: 0 censored, 1 stop, 2 complete)."""
    t = np.clip(days, 0, None).astype(np.int64)
    m = int(t.max()) + 2
    d1 = np.bincount(t[event == 1], minlength=m).astype(float)
    d2 = np.bincount(t[event == 2], minlength=m).astype(float)
    tot = np.bincount(t, minlength=m).astype(float)
    at_risk = len(t) - np.concatenate([[0.0], np.cumsum(tot)[:-1]])
    with np.errstate(divide="ignore", invalid="ignore"):
        h_all = np.where(at_risk > 0, (d1 + d2) / at_risk, 0.0)
        h1 = np.where(at_risk > 0, d1 / at_risk, 0.0)
    surv_prev = np.concatenate([[1.0], np.cumprod(1 - h_all)[:-1]])
    return float(np.sum((surv_prev * h1)[: horizon + 1]))


def cif_with_ci(days, event, horizon, reps=200, seed=42):
    rng = np.random.default_rng(seed)
    point = cif_stop(days, event, horizon)
    n_ = len(days)
    boots = [
        cif_stop(days[idx], event[idx], horizon)
        for idx in (rng.integers(0, n_, n_) for _ in range(reps))
    ]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"value": point, "low": float(lo), "high": float(hi)}


RU_SP = {
    "INDUSTRY": "индустрия", "NIH": "NIH", "FED": "федеральные (США)", "NETWORK": "сети",
    "OTHER_GOV": "прочие гос. структуры", "OTHER": "прочие (университеты, клиники)",
}  # fmt: skip
SP_COLOR = dict(zip(RU_SP, PALETTE[:6], strict=True))
sp_counts = d.lead_sponsor_class.value_counts()
sponsors = [c for c in RU_SP if sp_counts.get(c, 0) >= 1000]

cif5 = {}
for c in sponsors:
    s = d[d.lead_sponsor_class == c]
    cif5[c] = cif_with_ci(s.days.to_numpy(), s.event.to_numpy(), H5)
    cif5[c]["n"] = len(s)

# Проверка по lifelines: он разрывает связи случайным шумом, поэтому разница до ~0,01.
from lifelines import AalenJohansenFitter  # noqa: E402

chk = d[d.lead_sponsor_class == "INDUSTRY"].sample(30000, random_state=42)
ajf = AalenJohansenFitter(calculate_variance=False, seed=42).fit(
    chk.days, chk.event, event_of_interest=1
)
ll = float(ajf.cumulative_density_.loc[:H5].iloc[-1, 0])
ours = cif_stop(chk.days.to_numpy(), chk.event.to_numpy(), H5)
print(f"Сверка на 30 000 индустриальных: наша {ours:.4f}, lifelines {ll:.4f}")
assert abs(ours - ll) < 0.01

pd.DataFrame(
    {
        "тип спонсора": [RU_SP[c] for c in sponsors],
        "n": [ru_int(cif5[c]["n"]) for c in sponsors],
        "остановлено к 5 годам": [ru_pct(cif5[c]["value"]) for c in sponsors],
        "95% ДИ": [f"{ru_pct(cif5[c]['low'])}–{ru_pct(cif5[c]['high'])}" for c in sponsors],
    }
)

# %%
# Кривые CIF по годам — для рисунка (точечные оценки без бутстрепа).
grid = np.arange(0, 3653, 30)
fig, ax = plt.subplots(figsize=(10, 5))
for c in sponsors:
    s = d[d.lead_sponsor_class == c]
    dd, ee = s.days.to_numpy(), s.event.to_numpy()
    ax.plot(grid / 365.25, [cif_stop(dd, ee, int(h)) * 100 for h in grid],
            color=SP_COLOR[c], label=RU_SP[c])  # fmt: skip
ax.axvline(H5 / 365.25, color=GREY, linewidth=1, linestyle=":")
ax.set_xlabel("Лет с начала исследования")
ax.set_ylabel("Кумулятивная доля остановленных, %")
ax.set_title("Накопленная частота остановки по типам спонсоров (Аален–Йохансен)")
ax.legend(ncol=2)
save_fig(fig, "04_cif_stop_by_sponsor")
plt.show()

# %% [markdown]
# ## 3. Чувствительность допущений
#
# Три проверки для CIF остановки за 5 лет у индустрии и «прочих»:
# (а) без WITHDRAWN (исследования, которые могли не начаться); (б) исследования UNKNOWN
# цензурируются не на дату среза, а на дату последнего обновления записи (реестр
# «видел» их живыми только до этого момента); (в) без исследований, у которых вместо
# даты завершения взята дата первичного завершения.

# %%
sens = {}
for c in ("INDUSTRY", "OTHER"):
    s = d[d.lead_sponsor_class == c]
    a = s[s.overall_status != "WITHDRAWN"]
    sens[f"{c}_without_withdrawn"] = cif_stop(a.days.to_numpy(), a.event.to_numpy(), H5)
    u = s.copy()
    m_unk = u.overall_status == "UNKNOWN"
    cens_date = u.last_update_post_date.where(u.last_update_post_date.notna(), SNAP).clip(upper=SNAP)
    u.loc[m_unk, "days"] = (cens_date[m_unk] - u.loc[m_unk, "start_date"]).dt.days
    u = u[u.days >= 0]
    sens[f"{c}_unknown_at_last_update"] = cif_stop(u.days.to_numpy(), u.event.to_numpy(), H5)
    fb_ids = set(raw.loc[fb, "nct_id"])
    b = s[~s.nct_id.isin(fb_ids)]
    sens[f"{c}_without_fallback"] = cif_stop(b.days.to_numpy(), b.event.to_numpy(), H5)
sens_df = pd.DataFrame(
    {
        "вариант": ["основной", "без WITHDRAWN", "UNKNOWN — на дату обновления",
                    "без замены на первичное завершение"],
        "индустрия": [ru_pct(cif5["INDUSTRY"]["value"])]
        + [ru_pct(sens[f"INDUSTRY_{k}"]) for k in
           ("without_withdrawn", "unknown_at_last_update", "without_fallback")],
        "прочие": [ru_pct(cif5["OTHER"]["value"])]
        + [ru_pct(sens[f"OTHER_{k}"]) for k in
           ("without_withdrawn", "unknown_at_last_update", "without_fallback")],
    }
)  # fmt: skip
sens_df

# %% [markdown]
# ## 4. Причинно-специфичная модель Кокса для остановки
#
# Событие — остановка; завершение **цензурирует** наблюдение (модель описывает интенсивность
# остановки среди ещё идущих исследований, а не накопленную долю). Ковариаты: фаза
# (референс — самая частая), класс спонсора (референс — самый частый), область (8 самых частых +
# «другое», референс — самая частая). **Год старта — страта**: у каждого года своя базовая
# интенсивность, поэтому поправка на год не требует пропорциональности и не даёт HR.
#
# Допущение пропорциональных интенсивностей проверяется тестом Шёнфельда
# (`proportional_hazard_test`); при нарушении HR — усреднённая по времени оценка, а не
# постоянное отношение. HR — связь, а не причина.

# %%
top_areas = d.area.value_counts().head(8).index.tolist()
d["area_c"] = d.area.where(d.area.isin(top_areas), "другое")
ref = {
    "phase": d.phase_group.value_counts().index[0],
    "sponsor_class": d.lead_sponsor_class.value_counts().index[0],
    "area": d.area_c.value_counts().index[0],
}
cox_df = d[d.phase_group.isin(phases) & d.lead_sponsor_class.isin(sponsors)].copy()
SAMPLE = 400_000  # при необходимости ускорения: случайная выборка (seed 42)
cox_sampled = len(cox_df) > SAMPLE
if cox_sampled:
    cox_df = cox_df.sample(SAMPLE, random_state=42)  # ускорение; HR устойчивы при такой выборке
cox_df["T"] = cox_df.days.clip(lower=0) + 0.5
cox_df["E"] = (cox_df.event == 1).astype(int)


def dummies(col, prefix, ref_level):
    x = pd.get_dummies(cox_df[col], prefix=prefix, prefix_sep="=", dtype=float)
    return x.drop(columns=f"{prefix}={ref_level}")


X = pd.concat(
    [
        dummies("phase_group", "phase", ref["phase"]),
        dummies("lead_sponsor_class", "sponsor", ref["sponsor_class"]),
        dummies("area_c", "area", ref["area"]),
    ],
    axis=1,
)
X["T"], X["E"], X["start_year"] = cox_df["T"], cox_df["E"], cox_df["start_year"]
cph = CoxPHFitter()
cph.fit(X, duration_col="T", event_col="E", strata=["start_year"])
s_ = cph.summary
cox_hr = {"reference": ref, "phase": {}, "sponsor_class": {}, "area": {}}
KEY = {"phase": "phase", "sponsor": "sponsor_class", "area": "area"}
for name, r in s_.iterrows():
    pre, lvl = name.split("=", 1)
    cox_hr[KEY[pre]][lvl] = {
        "hr": r["exp(coef)"],
        "ci_low": r["exp(coef) lower 95%"],
        "ci_high": r["exp(coef) upper 95%"],
        "p": r["p"],
    }
print(
    f"Cox: n = {ru_int(len(cox_df))} (выборка: {cox_sampled}), "
    f"остановок {ru_int(int(cox_df.E.sum()))}; {time.time() - T0:.0f} с с начала"
)
print("Референсы:", ref)

# %%
rows = [(f"{pre}: {lvl}", v) for pre in ("phase", "sponsor_class", "area")
        for lvl, v in cox_hr[pre].items()]  # fmt: skip
rows.sort(key=lambda kv: kv[1]["hr"])
fig, ax = plt.subplots(figsize=(10, 0.28 * len(rows) + 1.5))
col = {"phase": PALETTE[0], "sponsor_class": PALETTE[1], "area": PALETTE[2]}
for i, (lab, v) in enumerate(rows):
    c = col[lab.split(":")[0]]
    ax.plot([v["ci_low"], v["ci_high"]], [i, i], color=c, linewidth=1.5)
    ax.plot(v["hr"], i, "o", color=c)
ax.axvline(1, color=GREY, linewidth=1, linestyle=":")
ax.set_xscale("log")
ax.set_yticks(range(len(rows)), [r[0].replace("sponsor_class", "спонсор") for r in rows],
              fontsize=8)  # fmt: skip
ax.set_xlabel("Отношение интенсивностей остановки (HR, лог. шкала, 95% ДИ); страта — год старта")
ax.set_title("Модель Кокса: что связано с остановкой")
ax.grid(axis="y", visible=False)
for k, lab in (("phase", "фаза"), ("sponsor_class", "спонсор"), ("area", "область")):
    ax.plot([], [], "o", color=col[k], label=lab)
ax.legend(loc="lower right")
save_fig(fig, "04_cox_hr")
plt.show()

# %%
# Тест пропорциональных интенсивностей на подвыборке (тест Шёнфельда дорог по памяти).
PH_N = 100_000
ph_idx = X.sample(min(PH_N, len(X)), random_state=42).index
cph_ph = CoxPHFitter().fit(
    X.loc[ph_idx], duration_col="T", event_col="E", strata=["start_year"]
)
ph = proportional_hazard_test(cph_ph, X.loc[ph_idx], time_transform="rank")
ph_p = ph.summary["p"]
ph_violations = sorted(ph_p[ph_p < 0.01].index.tolist())
print(f"Нарушают пропорциональность (p < 0,01), {len(ph_violations)} из {len(ph_p)}:")
print(ph_violations)

# %% [markdown]
# Что значит нарушение. Если у признака отношение интенсивностей меняется со временем
# (например, у фазы 3 остановки сосредоточены в первые годы, а у другой группы — позже),
# то единственное число HR описывает усреднённый по времени эффект, который зависит от
# распределения времени наблюдения. Направление связи обычно сохраняется, но величину нельзя
# читать как постоянный множитель. При n в десятки тысяч тест выявляет и малые отклонения,
# поэтому нарушения по p-значению ещё не означают практически важного отличия.

# %%
record(
    "survival",
    cohort_n=n_cohort,
    analysed_n=n,
    n_completed=n_comp,
    n_stopped=n_stop,
    n_censored=n_cens,
    n_dropped_no_end=n_no_end,
    n_dropped_future_end=n_future_end,
    n_dropped_negative=n_neg,
    n_dropped_future_start=n_future_start,
    n_end_from_primary_completion=n_fallback,
    median_duration_days_by_phase=median_by_phase,
    cif_stop_5y_by_sponsor_class=cif5,
    cif_sensitivity=sens,
    cox_hr=cox_hr,
    cox_n=len(cox_df),
    cox_sampled=cox_sampled,
    ph_assumption_violations=ph_violations,
    ph_test_n=len(ph_idx),
)
ind, oth = cif5["INDUSTRY"], cif5["OTHER"]
ph3 = median_by_phase.get("phase3")
record(
    "headline",
    survival_cif_text=(
        f"к 5 годам остановлено {ru_pct(ind['value'])} исследований индустрии "
        f"(95% ДИ {ru_pct(ind['low'])}–{ru_pct(ind['high'])}) и {ru_pct(oth['value'])} прочих "
        f"спонсоров (95% ДИ {ru_pct(oth['low'])}–{ru_pct(oth['high'])})"
    ),
    survival_median_phase3_days=ru_int(ph3["value"]),
)
print(f"Время выполнения ноутбука: {time.time() - T0:.0f} с")

# %% [markdown]
# ## Вывод

# %%
hr_ind = cox_hr["sponsor_class"]["INDUSTRY"]
top_hr = max(
    ((f"{k}: {l}", v) for k in ("phase", "area") for l, v in cox_hr[k].items()),
    key=lambda kv: kv[1]["hr"],
)
Markdown(
    f"**Для планирующих исследования и для организаций, которые их финансируют.** Из "
    f"{ru_int(n)} интервенционных исследований, начатых в 2008–2021 годах, к срезу "
    f"{ru_int(n_comp)} завершены, {ru_int(n_stop)} остановлены, {ru_int(n_cens)} "
    f"({ru_pct(n_cens / n)}) цензурированы (нет фактической даты конца). Медиана времени до "
    f"окончания у фазы 3 — {ru_int(median_by_phase['phase3']['value'])} дн. (95% ДИ "
    f"{ru_int(median_by_phase['phase3']['low'])}–{ru_int(median_by_phase['phase3']['high'])}), "
    f"у фазы 1 — {ru_int(median_by_phase['phase1']['value'])} дн. К 5 годам остановлено "
    f"{ru_pct(ind['value'])} исследований индустрии (95% ДИ {ru_pct(ind['low'])}–"
    f"{ru_pct(ind['high'])}) и {ru_pct(oth['value'])} прочих спонсоров "
    f"({ru_pct(oth['low'])}–{ru_pct(oth['high'])}). В модели Кокса с поправкой на фазу, "
    f"область и год старта (страта) HR остановки у индустрии относительно "
    f"{RU_SP[ref['sponsor_class']]} — {ru_num(hr_ind['hr'], 2)} (ДИ "
    f"{ru_num(hr_ind['ci_low'], 2)}–{ru_num(hr_ind['ci_high'], 2)}); наибольший HR среди фаз и "
    f"областей — {top_hr[0]}: {ru_num(top_hr[1]['hr'], 2)}. Пропорциональность нарушена у "
    f"{len(ph_violations)} из {len(ph_p)} признаков, поэтому HR — усреднённые по времени. "
    f"**Ограничения.** Дата завершения считается фактической по статусу, а не по "
    f"признаку реестра; у WITHDRAWN «длительность» — до снятия, а не работа исследования; "
    f"UNKNOWN цензурируются на дату среза, что при иных допущениях меняет оценки (раздел 3); "
    f"даты с точностью до месяца дают погрешность до ~15 дней. Без WITHDRAWN остановка к 5 "
    f"годам — {ru_pct(sens['INDUSTRY_without_withdrawn'])} у индустрии и "
    f"{ru_pct(sens['OTHER_without_withdrawn'])} у прочих; если UNKNOWN цензурировать на дату "
    f"последнего обновления — {ru_pct(sens['INDUSTRY_unknown_at_last_update'])} и "
    f"{ru_pct(sens['OTHER_unknown_at_last_update'])}: уровень зависит от допущений, "
    f"порядок (индустрия выше прочих) сохраняется. Модель Кокса оценена на "
    f"{ru_int(len(cox_df))} исследованиях"
    f"{' (случайная выборка, seed 42)' if cox_sampled else ' (без выборки)'}, тест "
    f"пропорциональности — на {ru_int(len(ph_idx))}. Всё это связи, а не причины."
)
