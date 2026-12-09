# %% [markdown]
# # 06. Регистрации исследований по месяцам: эффект COVID-19 и прогноз
#
# Вопрос: изменился ли поток новых регистраций после начала пандемии (март 2020) и насколько
# хорошо его можно прогнозировать на год вперёд.
#
# Ряд: число исследований по месяцу первой подачи записи (`study_first_submit_date`,
# `marts.fct_registrations_monthly`, все области вместе), январь 2008 — ноябрь 2026. Более
# ранние годы не берём: до 2005 года регистрация не была обязательной, а резкий рост 2005–2007
# связан с требованием журналов (ICMJE) и законом США. **Текущий неполный месяц
# (декабрь 2026) отброшен**: срез сделан 9 декабря, в нём лишь несколько дней.
#
# Модель разрыва (ITS, interrupted time series): сегментированная регрессия
# `n_t = b0 + b1·t + b2·post_t + b3·(t − t0)·post_t + месяц года + e_t`, где `post` — с
# марта 2020, `b2` — скачок уровня, `b3` — изменение наклона (в регистрациях в месяц на
# каждый следующий месяц). Стандартные ошибки Ньюи–Уэста (HAC, 12 лагов) учитывают
# автокорреляцию остатков. Прогноз: SARIMAX/ETS на всём, кроме последних 12 месяцев, и
# сравнение MAPE с наивным сезонным прогнозом.

# %%
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from IPython.display import Markdown
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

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
warnings.filterwarnings("ignore")
BLUE, ORANGE, GREY = PALETTE[0], PALETTE[1], "#9a9a9a"
SNAP = pd.Timestamp(SNAPSHOT_DATE)
BREAK = pd.Timestamp("2020-03-01")
print("Срез реестра:", SNAPSHOT_DATE)

# %%
raw = q(
    "select month, sum(n_registered) as n from marts.fct_registrations_monthly "
    "group by month order by month"
)
raw["month"] = pd.to_datetime(raw["month"])
last_partial = SNAP.to_period("M").to_timestamp()
dropped_partial = raw[raw.month >= last_partial]
y = (
    raw[(raw.month >= "2008-01-01") & (raw.month < last_partial)]
    .set_index("month")["n"]
    .astype(float)
    .asfreq("MS")
)
assert y.notna().all(), "в ряду есть пропущенные месяцы"
print(
    f"Ряд: {y.index.min():%Y-%m} — {y.index.max():%Y-%m}, {len(y)} месяцев; отброшен неполный "
    f"месяц {last_partial:%Y-%m} ({ru_int(dropped_partial.n.sum())} регистраций)"
)
pre = y[y.index < BREAK]
n_pre, n_post = len(pre), int((y.index >= BREAK).sum())
mean_pre_2019 = y["2019-01":"2019-12"].mean()
print(f"До разрыва {n_pre} мес., после {n_post} мес.; среднее в 2019: {ru_int(mean_pre_2019)}/мес.")

# %% [markdown]
# ## 1. Ряд
#
# В обучающей части ряда есть аномальный провал: октябрь 2025 года резко ниже соседних
# месяцев (ноябрь уже нормальный, потерянные в октябре записи не «наверстаны»). Вероятно, это
# событие на стороне реестра: так же проваливаются число записей по дате первой публикации и по
# дате последнего обновления. Причина не проверена. Аномалия ищется правилом, а не вручную:
# месяц, значение которого меньше половины скользящей медианы соседних 13 месяцев. Поиск и
# очистка (линейная интерполяция между соседними месяцами) делаются **только на обучающей
# части** — без последних 12 месяцев, так что ни одно значение отложенного периода не
# используется. Исходный ряд остаётся основным для ITS; очищенный — для обучения прогноза и как
# проверка устойчивости ITS. В отложенном периоде (дек. 2025 — нояб. 2026) аномалий нет, он не
# очищался.

# %%
H = 12
y_tr = y.iloc[:-H]
roll_med = y_tr.rolling(13, center=True, min_periods=7).median()
anom = y_tr[y_tr < 0.5 * roll_med]
bad = list(anom.index)
y_clean = y.copy()
y_clean[bad] = np.nan
y_clean.iloc[:-H] = y_clean.iloc[:-H].interpolate()  # только внутри обучающей части
hold = y.iloc[-H:]
hold_ratio = float((hold / y.rolling(13, center=True, min_periods=7).median().iloc[-H:]).min())
print("Аномальные месяцы:", [f"{m:%Y-%m}: {ru_int(y[m])}" for m in bad])
print("Медиана соседних 13 мес. для провала:", [ru_int(roll_med[m]) for m in anom.index])
print(
    f"Отложенный период: {hold.index.min():%Y-%m}…{hold.index.max():%Y-%m}, от {ru_int(hold.min())} "
    f"до {ru_int(hold.max())}, наименьшее отношение к скользящей медиане {hold_ratio:.2f}"
)
assert len(bad) >= 1 and hold_ratio >= 0.5

# %%
fig, ax = plt.subplots(figsize=(10, 4.6))
ax.plot(y.index, y.values, color=BLUE, label="регистраций в месяц")
ax.axvline(BREAK, color=GREY, linestyle=":", linewidth=1.2)
ax.text(BREAK, y.max() * 0.99, "  март 2020", color="#666", fontsize=9, va="top")
for m in bad:
    ax.annotate(f"{m:%m.%Y}: {ru_int(y[m])}\n(аномалия, вероятно на стороне реестра)",
                (m, y[m]), xytext=(-190, 6), textcoords="offset points", fontsize=8,
                color="#666", arrowprops={"arrowstyle": "-", "color": GREY})  # fmt: skip
ax.set_ylim(0)
ax.set_ylabel("Новых записей в реестре за месяц")
ax.set_title("Регистрации исследований по месяцам первой подачи")
ax.legend(loc="lower right")
save_fig(fig, "06_registrations_series")
plt.show()

# %% [markdown]
# ## 2. Сегментированная регрессия (ITS)

# %%
t = np.arange(len(y))
t0 = int(np.where(y.index == BREAK)[0][0])
post = (t >= t0).astype(float)
X = pd.DataFrame(
    {"t": t, "post": post, "t_after": np.where(t >= t0, t - t0, 0)}, index=y.index
)
season = pd.get_dummies(y.index.month, prefix="m", drop_first=True, dtype=float)
season.index = y.index
X = sm.add_constant(pd.concat([X, season], axis=1))
its = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 12})


def coef(name):
    ci = its.conf_int().loc[name]
    return {
        "value": float(its.params[name]),
        "low": float(ci[0]),
        "high": float(ci[1]),
        "p": float(its.pvalues[name]),
    }


level, slope, trend = coef("post"), coef("t_after"), coef("t")
print(f"R² = {its.rsquared:.3f}; наблюдений {int(its.nobs)}")
pd.DataFrame(
    {
        "параметр": ["тренд до 2020, регистр./мес. за месяц", "скачок уровня в марте 2020",
                     "изменение наклона после, регистр./мес. за месяц"],
        "оценка": [ru_num(c["value"], 1) for c in (trend, level, slope)],
        "95% ДИ": [f"{ru_num(c['low'], 1)}…{ru_num(c['high'], 1)}" for c in (trend, level, slope)],
        "p": [f"{c['p']:.3f}".replace(".", ",") for c in (trend, level, slope)],
    }
)  # fmt: skip

# %%
# Контрфактическая линия: что дал бы тренд до 2020 года без разрыва (post = 0, t_after = 0).
X_cf = X.copy()
X_cf["post"], X_cf["t_after"] = 0.0, 0.0
fitted, cf = its.predict(X), its.predict(X_cf)
fig, ax = plt.subplots(figsize=(10, 4.6))
ax.plot(y.index, y.values, color=GREY, linewidth=1.2, label="факт")
ax.plot(y.index, fitted, color=BLUE, label="модель ITS")
ax.plot(y.index[t >= t0], cf[t >= t0], color=ORANGE, linestyle="--",
        label="без разрыва (тренд до 2020)")  # fmt: skip
ax.axvline(BREAK, color=GREY, linestyle=":", linewidth=1.2)
ax.set_ylim(0)
ax.set_ylabel("Новых записей в реестре за месяц")
ax.set_title("Сегментированная регрессия: уровень и наклон после марта 2020")
ax.legend(loc="lower right")
save_fig(fig, "06_its_fit")
plt.show()
gap_end = float(fitted.iloc[-1] - cf.iloc[-1])
# Устойчивость: тот же ITS на очищенном ряду (провал октября 2025 заменён интерполяцией).
its_clean = sm.OLS(y_clean, X).fit(cov_type="HAC", cov_kwds={"maxlags": 12})


def coef_of(res, name):
    ci = res.conf_int().loc[name]
    return {"value": float(res.params[name]), "low": float(ci[0]), "high": float(ci[1]),
            "p": float(res.pvalues[name])}  # fmt: skip


level_c, slope_c = coef_of(its_clean, "post"), coef_of(its_clean, "t_after")
print(
    f"Очищенный ряд: скачок {ru_num(level_c['value'], 0)} (p = {ru_num(level_c['p'], 3)}), "
    f"наклон {ru_num(slope_c['value'], 1)} (p = {ru_num(slope_c['p'], 3)})"
)
print(f"Разница модели и контрфакта в последнем месяце: {ru_num(gap_end, 0)} регистраций/мес.")

# %% [markdown]
# Что показывает ITS и чего не показывает. Линейный тренд до 2020 года экстраполируется
# дальше разрыва; если ряд и без пандемии менял характер (смена правил, рост числа
# университетских и азиатских регистраций), скачок и наклон припишут пандемии то, что ей не
# принадлежит. Месячная сезонность моделируется фиксированными эффектами; нелинейность тренда
# не моделируется. Поэтому ДИ отражают только случайную изменчивость при выбранной
# спецификации, а не неопределённость выбора модели.

# %% [markdown]
# ## 3. Прогноз и проверка на отложенных 12 месяцах
#
# Обучение — всё, кроме последних 12 месяцев; прогноз на эти 12 месяцев сравнивается с фактом.
# Метрика — MAPE (средняя абсолютная процентная ошибка). Эталон — наивный сезонный
# прогноз: каждый месяц равен тому же месяцу годом ранее. Модель имеет смысл, только если
# она его превосходит.

# %%
test = y.iloc[-H:]
train_raw, train = y.iloc[:-H], y_clean.iloc[:-H]  # основное обучение — очищенное


def mape(actual, pred):
    return float(np.mean(np.abs((actual.values - np.asarray(pred)) / actual.values)))


naive = y_clean.shift(12).iloc[-H:]  # эталон берёт «тот же месяц года назад» из очищенного ряда
naive_raw = y.shift(12).iloc[-H:]
mape_naive = mape(test, naive)
mape_naive_raw = mape(test, naive_raw)

sarimax = SARIMAX(
    np.log(train), order=(1, 1, 1), seasonal_order=(0, 1, 1, 12),
    enforce_stationarity=False, enforce_invertibility=False,
).fit(disp=False)  # fmt: skip
fc_sx = sarimax.get_forecast(H)
pred_sx = np.exp(fc_sx.predicted_mean)
ci_sx = np.exp(fc_sx.conf_int(alpha=0.05))
mape_sx = mape(test, pred_sx)

ets = ExponentialSmoothing(
    train, trend="add", damped_trend=True, seasonal="mul", seasonal_periods=12
).fit()
pred_ets = ets.forecast(H)
mape_ets = mape(test, pred_ets)
ets_raw = ExponentialSmoothing(
    train_raw, trend="add", damped_trend=True, seasonal="mul", seasonal_periods=12
).fit()
mape_ets_raw = mape(test, ets_raw.forecast(H))
sx_raw = SARIMAX(
    np.log(train_raw), order=(1, 1, 1), seasonal_order=(0, 1, 1, 12),
    enforce_stationarity=False, enforce_invertibility=False,
).fit(disp=False)  # fmt: skip
mape_sx_raw = mape(test, np.exp(sx_raw.get_forecast(H).predicted_mean))
cands = {"SARIMAX(1,1,1)(0,1,1)12 на логарифме": (mape_sx, pred_sx), "ETS (демпф. тренд, мульт. сезон)": (mape_ets, pred_ets)}  # fmt: skip
best_name = min(cands, key=lambda k: cands[k][0])
mape_holdout, pred_best = cands[best_name]
pd.DataFrame(
    {
        "модель": list(cands) + ["наивный сезонный"],
        "MAPE, очищенное обучение": [ru_pct(v[0]) for v in cands.values()] + [ru_pct(mape_naive)],
        "MAPE, исходное обучение": [ru_pct(mape_sx_raw), ru_pct(mape_ets_raw),
                                    ru_pct(mape_naive_raw)],
    }
)

# %%
fig, ax = plt.subplots(figsize=(10, 4.6))
tail = y.iloc[-48:]
ax.plot(tail.index, tail.values, color=GREY, linewidth=1.6, label="факт")
ax.plot(test.index, pred_best.values, color=BLUE, label="прогноз модели")
if "SARIMAX" in best_name:
    ax.fill_between(test.index, ci_sx.iloc[:, 0], ci_sx.iloc[:, 1], color=BLUE, alpha=0.15,
                    label="95% интервал прогноза")  # fmt: skip
ax.plot(test.index, naive.values, color=ORANGE, linestyle="--", label="наивный сезонный")
ax.axvline(test.index[0], color=GREY, linestyle=":", linewidth=1.2)
ax.set_ylim(0)
ax.set_ylabel("Новых записей в реестре за месяц")
ax.set_title("Проверка прогноза на последних 12 месяцах")
ax.legend(loc="lower left", ncol=2)
save_fig(fig, "06_forecast_holdout")
plt.show()

# %%
# Прогноз на следующие 12 месяцев — для справки; модель переобучена на всём ряду.
final = SARIMAX(
    np.log(y_clean), order=(1, 1, 1), seasonal_order=(0, 1, 1, 12),
    enforce_stationarity=False, enforce_invertibility=False,
).fit(disp=False)  # fmt: skip
nxt = np.exp(final.get_forecast(H).predicted_mean)
print(f"Прогноз на 12 мес. вперёд (SARIMAX): в среднем {ru_int(nxt.mean())} регистраций/мес.")
print(f"Факт последних 12 мес.: в среднем {ru_int(test.mean())}/мес.")

# %%
record(
    "registrations",
    n_months=len(y),
    first_month=y.index.min(),
    last_month=y.index.max(),
    dropped_partial_month=last_partial,
    anomalous_months=[f"{m:%Y-%m}" for m in bad],
    holdout_min=hold.min(),
    holdout_max=hold.max(),
    holdout_min_ratio_to_rolling_median=hold_ratio,
    covid_level_change=level,
    covid_slope_change=slope,
    pre_trend_per_month=trend,
    covid_level_change_clean=level_c,
    covid_slope_change_clean=slope_c,
    its_r2=its.rsquared,
    forecast_mape_holdout=mape_holdout,
    forecast_mape_sarimax=mape_sx,
    forecast_mape_ets=mape_ets,
    forecast_mape_naive=mape_naive,
    forecast_mape_sarimax_raw_train=mape_sx_raw,
    forecast_mape_ets_raw_train=mape_ets_raw,
    forecast_mape_naive_raw=mape_naive_raw,
    forecast_best_model=best_name,
    forecast_next12_mean=nxt.mean(),
)
beats = mape_holdout < mape_naive
record(
    "headline",
    covid_level_text=(
        f"скачок числа регистраций в марте 2020: {ru_num(level['value'], 0)} в месяц "
        f"(95% ДИ {ru_num(level['low'], 0)}…{ru_num(level['high'], 0)}), "
        f"изменение наклона {ru_num(slope['value'], 1)} в месяц за месяц"
    ),
    forecast_mape=ru_pct(mape_holdout),
    forecast_mape_naive_text=ru_pct(mape_naive),
)
# Числа, которые обязана содержать записка (ключи словаря `headline`).
record(
    "headline_memo",
    keys=[
        "n_studies", "stopped_share", "enrollment_share", "gini_scorecard",
        "no_results_share", "adjusted_or", "adjusted_or_text",
        "survival_cif_text", "covid_level_text",
    ],
)  # fmt: skip

# %% [markdown]
# ## Вывод

# %%
sig = "статистически значим" if level["p"] < 0.05 else "не отличим от нуля"
sig_s = "значим" if slope["p"] < 0.05 else "не отличим от нуля"
Markdown(
    f"**Для тех, кто планирует нагрузку на реестр и оценивает динамику исследовательской "
    f"активности.** В 2019 году в среднем регистрировалось {ru_int(mean_pre_2019)} записей в "
    f"месяц. Сегментированная регрессия с поправкой на сезонность (HAC, 12 лагов): скачок "
    f"уровня в марте 2020 — {ru_num(level['value'], 0)} в месяц (95% ДИ "
    f"{ru_num(level['low'], 0)}…{ru_num(level['high'], 0)}, p = {ru_num(level['p'], 3)}; "
    f"{sig}), изменение наклона — {ru_num(slope['value'], 1)} в месяц за месяц "
    f"({ru_num(slope['low'], 1)}…{ru_num(slope['high'], 1)}, p = {ru_num(slope['p'], 3)}; "
    f"{sig_s}). Доверительные интервалы широки и не исключают практически значимых "
    f"эффектов: наклон на очищенном ряду {ru_num(slope_c['value'], 1)} в месяц за месяц "
    f"(p = {ru_num(slope_c['p'], 3)}), так что «нет разрыва» — не доказанное отсутствие "
    f"эффекта, а отсутствие уверенной оценки. Провал {', '.join(f'{m:%m.%Y}' for m in anom.index)} "
    f"({ru_int(anom.iloc[0])} против {ru_int(roll_med[anom.index[0]])} в соседних месяцах) "
    f"искажает обучение и наивный эталон, поэтому прогноз обучен на ряду с интерполяцией "
    f"только обучающей части; на очищенном ряду ITS даёт скачок {ru_num(level_c['value'], 0)} "
    f"(p = {ru_num(level_c['p'], 3)}). В отложенном периоде аномалий нет "
    f"({ru_int(hold.min())}–{ru_int(hold.max())} в месяц), он не очищался. Прогноз на "
    f"отложенных 12 "
    f"месяцах: MAPE лучшей модели "
    f"({best_name}) — {ru_pct(mape_holdout)}, наивного сезонного — {ru_pct(mape_naive)}; "
    f"модель {'лучше' if beats else 'не лучше'} эталона (без очистки провала "
    f"{ru_pct(min(mape_sx_raw, mape_ets_raw))} против {ru_pct(mape_naive_raw)})"
    f"{'' if beats else ', то есть сложная модель здесь ничего не добавляет'}. "
    f"**Ограничения.** ITS предполагает, что без пандемии тренд 2008–февраль 2020 продолжился бы "
    f"линейно, и не отделяет COVID-19 от других перемен (политика журналов, рост регистраций "
    f"из новых стран); год наблюдений после разрыва и последующий период смешаны в один "
    f"сегмент; лучшая из двух моделей выбрана по тем же 12 месяцам, поэтому её MAPE слегка оптимистична; последние 12 месяцев — один отложенный год, MAPE по нему — грубая оценка "
    f"точности. Это связь во времени, а не доказательство причины."
)
