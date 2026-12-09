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
# со статусами COMPLETED и TERMINATED. Два конкурирующих события: *завершено* (COMPLETED) и
# *прекращено* (TERMINATED). Исследования с другим статусом (идут, приостановлены, UNKNOWN)
# **цензурируются на дату среза**, так же как исследования, у которых дата конца позже среза.
# Плановые даты окончания не используются: у действующих исследований это прогноз спонсора.
#
# **WITHDRAWN исключены из анализа времени до события.** Отозванные исследования, как правило,
# не набрали ни одного участника, а их даты в записи в основном плановые: у заметной части
# дата завершения стоит позже даты последнего обновления записи, а у части — позже даты среза
# (число и доли — ниже). «Длительность» такого исследования не измеряет работу исследования.
# Поэтому здесь «прекращено» означает именно TERMINATED. В ноутбуках 01 и 02 «остановлено» —
# это TERMINATED и WITHDRAWN вместе; доли там и здесь поэтому не сопоставимы напрямую.
# Результат с WITHDRAWN приведён в разделе 3 как чувствительность.
#
# В выгрузку не попал признак «фактическая/плановая» для дат (`ACTUAL`/`ESTIMATED`), поэтому
# мы опираемся на правило реестра: у COMPLETED и TERMINATED дата завершения должна быть
# фактической. Это допущение, а не проверенный факт.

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

FINAL = {"COMPLETED": 2, "TERMINATED": 1, "WITHDRAWN": 1}  # 1 = прекращено (отозвано), 2 = завершено
raw["final"] = raw.overall_status.isin(FINAL)
raw["end"] = raw.completion_date
fb = raw.final & raw.end.isna() & raw.primary_completion_date.notna()
raw.loc[fb, "end"] = raw.loc[fb, "primary_completion_date"]

# Отозванные: описательно. Насколько их даты завершения «плановые» (позже последнего обновления).
wd = raw[raw.overall_status == "WITHDRAWN"]
n_withdrawn = len(wd)
wd_end = wd.dropna(subset=["end", "last_update_post_date"])
n_wd_planned = int((wd_end.end > wd_end.last_update_post_date + pd.Timedelta(days=31)).sum())
n_wd_future = int((wd.end > SNAP).sum())
print(
    f"WITHDRAWN: {ru_int(n_withdrawn)} ({ru_pct(n_withdrawn / len(raw))} совокупности); дата "
    f"завершения более чем на 31 день позже последнего обновления у {ru_int(n_wd_planned)} "
    f"({ru_pct(n_wd_planned / len(wd_end))} из {ru_int(len(wd_end))} с датами); "
    f"после среза: {n_wd_future}"
)

# Качество данных: финальный статус без даты конца (исключены); конец раньше старта (исключены);
# конец после среза (цензурируются на дату среза).
no_end = raw.final & raw.end.isna()
future_end = raw.final & (raw.end > SNAP)
neg = raw.final & (raw.end < raw.start_date)
d_all = raw[~(no_end | neg)].copy()  # с WITHDRAWN — только для чувствительности
d_all["event"] = d_all.overall_status.map(FINAL).fillna(0).astype(int)  # 0 = цензура
d_all.loc[d_all.end > SNAP, "event"] = 0
d_all["stop_date"] = pd.to_datetime(np.where(d_all.event > 0, d_all.end, SNAP))
d_all["days"] = (d_all.stop_date - d_all.start_date).dt.days
d_all = d_all[d_all.days >= 0].copy()  # старт позже среза нельзя наблюдать
d_all["any_end"] = (d_all.event > 0).astype(int)
d_all["start_year"] = d_all.start_date.dt.year
d = d_all[d_all.overall_status != "WITHDRAWN"].copy()

n_no_end, n_neg = int((no_end & raw.overall_status.ne("WITHDRAWN")).sum()), int(
    (neg & raw.overall_status.ne("WITHDRAWN")).sum()
)
n_future_end = int((future_end & raw.overall_status.ne("WITHDRAWN")).sum())
n_future_start = len(raw) - n_withdrawn - n_no_end - n_neg - len(d)
n_fallback = int((fb & raw.overall_status.ne("WITHDRAWN")).sum())
n_cohort = len(raw) - n_withdrawn
n = len(d)
n_comp, n_stop, n_cens = (int((d.event == k).sum()) for k in (2, 1, 0))
print(
    f"Совокупность без WITHDRAWN: {ru_int(n_cohort)}; исключено {ru_int(n_cohort - n)} "
    f"(финальный статус без даты конца: {n_no_end}; конец раньше старта: {n_neg}; "
    f"старт после среза: {n_future_start}). Цензурировано из-за даты конца после среза: "
    f"{n_future_end}. Дата первичного завершения вместо завершения: {n_fallback}."
)
print(
    f"В анализе {ru_int(n)}: завершено {ru_int(n_comp)}, прекращено {ru_int(n_stop)}, "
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
# ## 2. Кумулятивная частота прекращения за 5 лет (конкурирующие риски)
#
# Завершение и прекращение исключают друг друга, поэтому «1 − Каплан–Майер» по прекращению
# завысил бы долю прекращённых (он считает, что завершившиеся ещё могли бы быть прекращены).
# Используем оценку Аалена–Йохансена: доля исследований, прекращённых к 5 годам, при том что
# часть к этому моменту уже завершилась. Оценка написана на numpy (по дням, векторно);
# 95% ДИ — перцентильный бутстреп, 200 повторов внутри класса спонсора, seed 42.
# (Реализация `AalenJohansenFitter` из lifelines требует разрыва связей добавлением шума,
# а у нас много совпадающих дат, поэтому для точечной оценки мы сверяем с ней результат.)


# %%
def cif_stop(days: np.ndarray, event: np.ndarray, horizon: int) -> float:
    """Aalen–Johansen CIF of event 1 at `horizon` days (0 censored, 1 terminated, 2 completed)."""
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
        "прекращено к 5 годам": [ru_pct(cif5[c]["value"]) for c in sponsors],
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
ax.set_ylabel("Кумулятивная доля прекращённых (terminated), %")
ax.set_title("Накопленная частота прекращения по типам спонсоров (Аален–Йохансен)")
ax.legend(ncol=2)
save_fig(fig, "04_cif_stop_by_sponsor")
plt.show()

# %% [markdown]
# ## 3. Чувствительность допущений
#
# Для CIF прекращения за 5 лет у индустрии и «прочих»: (а) **с WITHDRAWN** (отозванные
# входят в «остановленные», как в ноутбуках 01 и 02); (б) исследования UNKNOWN цензурируются
# не на дату среза, а на дату последнего обновления записи (реестр «видел» их живыми только
# до этого момента); (в) без исследований, у которых вместо даты завершения взята дата
# первичного завершения. Для (а) также HR индустрии из модели Кокса (раздел 4).

# %%
sens = {}
cif_incl_wd = {}
for c in ("INDUSTRY", "OTHER"):
    s = d[d.lead_sponsor_class == c]
    a = d_all[d_all.lead_sponsor_class == c]
    cif_incl_wd[c] = cif_with_ci(a.days.to_numpy(), a.event.to_numpy(), H5)
    cif_incl_wd[c]["n"] = len(a)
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
        "вариант": ["основной (только TERMINATED)", "с WITHDRAWN", "UNKNOWN — на дату обновления",
                    "без замены на первичное завершение"],
        "индустрия": [ru_pct(cif5["INDUSTRY"]["value"]), ru_pct(cif_incl_wd["INDUSTRY"]["value"])]
        + [ru_pct(sens[f"INDUSTRY_{k}"]) for k in ("unknown_at_last_update", "without_fallback")],
        "прочие": [ru_pct(cif5["OTHER"]["value"]), ru_pct(cif_incl_wd["OTHER"]["value"])]
        + [ru_pct(sens[f"OTHER_{k}"]) for k in ("unknown_at_last_update", "without_fallback")],
    }
)  # fmt: skip
sens_df

# %% [markdown]
# ## 4. Причинно-специфичная модель Кокса для прекращения
#
# Событие — прекращение (TERMINATED); завершение **цензурирует** наблюдение (модель описывает
# интенсивность прекращения среди ещё идущих исследований, а не накопленную долю). Ковариаты:
# фаза, класс спонсора и область (8 самых частых + «другое»); **референс каждой группы —
# самая частая категория**, он назван в таблице и на рисунке. **Год старта — страта**: у
# каждого года своя базовая интенсивность, поэтому поправка на год не требует
# пропорциональности и не даёт HR.
#
# Допущение пропорциональных интенсивностей проверяется тестом Шёнфельда
# (`proportional_hazard_test`); при нарушении HR — усреднённая по времени оценка, а не
# постоянное отношение. HR — связь, а не причина.

# %%
top_areas = d.area.value_counts().head(8).index.tolist()
for fr in (d, d_all):
    fr["area_c"] = fr.area.where(fr.area.isin(top_areas), "другое")
ref = {
    "phase": d.phase_group.value_counts().index[0],
    "sponsor_class": d.lead_sponsor_class.value_counts().index[0],
    "area": d.area_c.value_counts().index[0],
}
KEY = {"phase": "phase", "sponsor": "sponsor_class", "area": "area"}


def design(frame):
    """Design matrix for the cause-specific Cox model (event: terminated/withdrawn)."""
    fr = frame[frame.phase_group.isin(phases) & frame.lead_sponsor_class.isin(sponsors)].copy()
    SAMPLE = 400_000  # при необходимости ускорения: случайная выборка (seed 42)
    sampled = len(fr) > SAMPLE
    if sampled:
        fr = fr.sample(SAMPLE, random_state=42)

    def dm(col, prefix, ref_level):
        x = pd.get_dummies(fr[col], prefix=prefix, prefix_sep="=", dtype=float)
        return x.drop(columns=f"{prefix}={ref_level}")

    X_ = pd.concat(
        [
            dm("phase_group", "phase", ref["phase"]),
            dm("lead_sponsor_class", "sponsor", ref["sponsor_class"]),
            dm("area_c", "area", ref["area"]),
        ],
        axis=1,
    )
    X_["T"], X_["E"], X_["start_year"] = fr.days.clip(lower=0) + 0.5, (fr.event == 1).astype(int), fr.start_year
    return X_, sampled


def hr_table(summary):
    return {
        name: {
            "hr": r["exp(coef)"], "ci_low": r["exp(coef) lower 95%"],
            "ci_high": r["exp(coef) upper 95%"], "p": r["p"],
        }
        for name, r in summary.iterrows()
    }  # fmt: skip


X, cox_sampled = design(d)
cph = CoxPHFitter().fit(X, duration_col="T", event_col="E", strata=["start_year"])
cox_hr = {"reference": ref, "phase": {}, "sponsor_class": {}, "area": {}}
for name, v in hr_table(cph.summary).items():
    pre, lvl = name.split("=", 1)
    cox_hr[KEY[pre]][lvl] = v
cox_n = len(X)
# Чувствительность: те же ковариаты, но с отозванными (событие — TERMINATED или WITHDRAWN).
X_w, _ = design(d_all)
cph_w = CoxPHFitter().fit(X_w, duration_col="T", event_col="E", strata=["start_year"])
cox_hr_industry_incl_withdrawn = hr_table(cph_w.summary)["sponsor=INDUSTRY"]
print(
    f"Cox: n = {ru_int(cox_n)} (выборка: {cox_sampled}), прекращений {ru_int(int(X.E.sum()))}; "
    f"с отозванными n = {ru_int(len(X_w))}, HR индустрии "
    f"{ru_num(cox_hr_industry_incl_withdrawn['hr'], 2)}; {time.time() - T0:.0f} с с начала"
)
print("Референсы:", ref)

# %%
RU_AREA_NOTE = ref["area"]
rows = [(pre, lvl, v) for pre in ("phase", "sponsor_class", "area")
        for lvl, v in cox_hr[pre].items()]  # fmt: skip
rows.sort(key=lambda r: r[2]["hr"])
LAB = {"phase": lambda x: RU_PH.get(x, x), "sponsor_class": lambda x: RU_SP.get(x, x),
       "area": lambda x: x}  # fmt: skip
fig, ax = plt.subplots(figsize=(10, 0.28 * len(rows) + 1.8))
col = {"phase": PALETTE[0], "sponsor_class": PALETTE[1], "area": PALETTE[2]}
for i, (pre, lvl, v) in enumerate(rows):
    ax.plot([v["ci_low"], v["ci_high"]], [i, i], color=col[pre], linewidth=1.5)
    ax.plot(v["hr"], i, "o", color=col[pre])
ax.axvline(1, color=GREY, linewidth=1, linestyle=":")
ax.set_xscale("log")
ax.set_yticks(range(len(rows)), [LAB[pre](lvl) for pre, lvl, _ in rows], fontsize=8)
ax.set_xlabel("Отношение интенсивностей прекращения (HR, лог. шкала, 95% ДИ); страта — год старта")
ax.set_title("Модель Кокса: что связано с прекращением исследования")
ax.grid(axis="y", visible=False)
for k, lab in (("phase", f"фаза (референс: {RU_PH[ref['phase']]})"),
               ("sponsor_class", f"спонсор (референс: {RU_SP[ref['sponsor_class']]})"),
               ("area", f"область (референс: {ref['area']})")):  # fmt: skip
    ax.plot([], [], "o", color=col[k], label=lab)
ax.legend(loc="lower right")
save_fig(fig, "04_cox_hr")
plt.show()

# %%
# Тест пропорциональных интенсивностей на подвыборке (тест Шёнфельда дорог по памяти).
PH_N = 100_000
ph_idx = X.sample(min(PH_N, len(X)), random_state=42).index
cph_ph = CoxPHFitter().fit(X.loc[ph_idx], duration_col="T", event_col="E", strata=["start_year"])
ph = proportional_hazard_test(cph_ph, X.loc[ph_idx], time_transform="rank")
ph_p = ph.summary["p"]
ph_violations = sorted(ph_p[ph_p < 0.01].index.tolist())
print(f"Нарушают пропорциональность (p < 0,01), {len(ph_violations)} из {len(ph_p)}:")
print(ph_violations)

# %% [markdown]
# Что значит нарушение. Если у признака отношение интенсивностей меняется со временем
# (например, у фазы 3 прекращения сосредоточены в первые годы, а у другой группы — позже),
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
    n_terminated=n_stop,
    n_censored=n_cens,
    n_withdrawn_excluded=n_withdrawn,
    withdrawn_share_of_cohort=n_withdrawn / len(raw),
    withdrawn_end_over_31d_after_last_update=n_wd_planned,
    withdrawn_end_after_snapshot=n_wd_future,
    n_dropped_no_end=n_no_end,
    n_censored_future_end=n_future_end,
    n_dropped_negative=n_neg,
    n_dropped_future_start=n_future_start,
    n_end_from_primary_completion=n_fallback,
    median_duration_days_by_phase=median_by_phase,
    cif_stop_5y_by_sponsor_class=cif5,
    cif_stop_5y_incl_withdrawn=cif_incl_wd,
    cif_sensitivity=sens,
    cox_hr=cox_hr,
    cox_hr_industry_incl_withdrawn=cox_hr_industry_incl_withdrawn,
    cox_n=cox_n,
    cox_sampled=cox_sampled,
    ph_assumption_violations=ph_violations,
    ph_tests_n=len(ph_p),
    ph_test_n=len(ph_idx),
)
ind, oth = cif5["INDUSTRY"], cif5["OTHER"]
ph3 = median_by_phase.get("phase3")
record(
    "headline",
    survival_cif_text=(
        f"к 5 годам прекращено (terminated) {ru_pct(ind['value'])} исследований индустрии "
        f"(95% ДИ {ru_pct(ind['low'])}–{ru_pct(ind['high'])}) и {ru_pct(oth['value'])} прочих "
        f"спонсоров (95% ДИ {ru_pct(oth['low'])}–{ru_pct(oth['high'])}); отозванные не учтены"
    ),
    survival_median_phase3_days=ru_int(ph3["value"]),
)
print(f"Время выполнения ноутбука: {time.time() - T0:.0f} с")

# %% [markdown]
# ## Вывод

# %%
hr_ind = cox_hr["sponsor_class"]["INDUSTRY"]
top_hr = max(
    ((k, l, v) for k in ("phase", "area") for l, v in cox_hr[k].items()),
    key=lambda r: r[2]["hr"],
)
top_lab = LAB[top_hr[0]](top_hr[1])
iw, ow = cif_incl_wd["INDUSTRY"], cif_incl_wd["OTHER"]
hr_w = cox_hr_industry_incl_withdrawn
ph_names = ", ".join(v.split("=", 1)[1] for v in ph_violations) or "нет"
Markdown(
    f"**Для планирующих исследования и для организаций, которые их финансируют.** Из "
    f"{ru_int(n)} интервенционных исследований, начатых в 2008–2021 годах (без "
    f"{ru_int(n_withdrawn)} отозванных), к срезу {ru_int(n_comp)} завершены, {ru_int(n_stop)} "
    f"прекращены (terminated), {ru_int(n_cens)} ({ru_pct(n_cens / n)}) цензурированы. "
    f"Медиана времени до окончания у фазы 3 — {ru_int(median_by_phase['phase3']['value'])} дн. "
    f"(95% ДИ {ru_int(median_by_phase['phase3']['low'])}–"
    f"{ru_int(median_by_phase['phase3']['high'])}), у фазы 1 — "
    f"{ru_int(median_by_phase['phase1']['value'])} дн. К 5 годам прекращено "
    f"{ru_pct(ind['value'])} исследований индустрии (95% ДИ {ru_pct(ind['low'])}–"
    f"{ru_pct(ind['high'])}) и {ru_pct(oth['value'])} прочих спонсоров "
    f"({ru_pct(oth['low'])}–{ru_pct(oth['high'])}). В модели Кокса с поправкой на фазу, "
    f"область и год старта (страта) HR прекращения у индустрии относительно "
    f"«{RU_SP[ref['sponsor_class']]}» — {ru_num(hr_ind['hr'], 2)} (ДИ "
    f"{ru_num(hr_ind['ci_low'], 2)}–{ru_num(hr_ind['ci_high'], 2)}); HR фаз даны относительно "
    f"«{RU_PH[ref['phase']]}», наибольший HR среди фаз и областей — {top_lab}: "
    f"{ru_num(top_hr[2]['hr'], 2)}. Тест Шёнфельда (подвыборка {ru_int(len(ph_idx))}, "
    f"{len(ph_p)} признаков): пропорциональность нарушена у {len(ph_violations)} ({ph_names}), "
    f"для него HR усреднён по времени. **Ограничения.** Дата завершения считается фактической "
    f"по статусу, а не по признаку реестра. Отозванные исключены: у "
    f"{ru_pct(n_wd_planned / len(wd_end))} из них дата завершения стоит более чем на 31 день "
    f"позже последнего обновления записи, у {n_wd_future} — после даты среза. Если их "
    f"включить как остановленные, 5-летняя частота — {ru_pct(iw['value'])} у индустрии и "
    f"{ru_pct(ow['value'])} у прочих, HR индустрии {ru_num(hr_w['hr'], 2)} (ДИ "
    f"{ru_num(hr_w['ci_low'], 2)}–{ru_num(hr_w['ci_high'], 2)}); если UNKNOWN цензурировать на "
    f"дату последнего обновления — {ru_pct(sens['INDUSTRY_unknown_at_last_update'])} и "
    f"{ru_pct(sens['OTHER_unknown_at_last_update'])}. Уровень зависит от допущений, порядок "
    f"(индустрия выше прочих) сохраняется. Даты с точностью до месяца дают погрешность до "
    f"~15 дней. Модель Кокса оценена на {ru_int(cox_n)} исследованиях"
    f"{' (случайная выборка, seed 42)' if cox_sampled else ' (без выборки)'}. Всё это связи, а "
    f"не причины."
)
