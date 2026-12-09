# %% [markdown]
# # 03. Модель риска остановки: скоринговая карта и CatBoost
#
# Задача: по сведениям, известным **при регистрации**, оценить вероятность того, что
# интервенционное исследование будет остановлено (TERMINATED/WITHDRAWN), а не завершено.
# Совокупность: интервенционные, итоговый статус COMPLETED/TERMINATED/WITHDRAWN,
# регистрация не позже месяца старта. Признаки — только из `features.ALLOWED`.
#
# Валидация **по времени**: обучение — старты 2008–2014, тест — 2015–2018. Тестовый период
# не использовался для подбора чего-либо. Модель описывает связи, а не причины остановки.

# %%
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from IPython.display import Markdown
from sklearn.metrics import roc_auc_score, roc_curve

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
from clinical_trials.risk.features import ALLOWED, model_frame, split_by_time
from clinical_trials.risk.scorecard import Scorecard, gini, psi

setup_style()
BLUE, ORANGE, RED = PALETTE[0], PALETTE[1], PALETTE[7]
print("Срез реестра:", SNAPSHOT_DATE)

# %%
raw = q("select * from marts.model_features")
frame = model_frame(raw)  # бросит ValueError, если в данных окажется запрещённый признак
train, test = split_by_time(frame)
n_train, n_test = len(train), len(test)
Xtr, ytr = train[list(ALLOWED)], train["target"].astype(int)
Xte, yte = test[list(ALLOWED)], test["target"].astype(int)
print(f"train 2008–2014: {ru_int(n_train)} (доля остановленных {ru_pct(ytr.mean())})")
print(f"test  2015–2018: {ru_int(n_test)} (доля остановленных {ru_pct(yte.mean())})")
print("Признаки:", ", ".join(ALLOWED))

# %% [markdown]
# ## 1. Информационная ценность (IV) признаков
#
# IV — сила связи признака с исходом: примерно < 0,02 слабая, 0,02–0,1 небольшая,
# 0,1–0,3 средняя, > 0,3 сильная. WoE = ln(доля завершённых / доля остановленных) по корзине;
# больше нуля — безопаснее среднего.

# %%
with warnings.catch_warnings(record=True) as w_full:
    warnings.simplefilter("always")
    card = Scorecard().fit(Xtr, ytr)
iv = card.iv_table()
top_iv = iv.head(5).index.tolist()
iv.to_frame().assign(iv=lambda d: d.iv.map(lambda v: ru_num(v, 3)))

# %%
fig, ax = plt.subplots(figsize=(9, 4.6))
s = iv.iloc[::-1]
ax.barh(s.index, s.values, color=BLUE, height=0.65)
ax.set_xlabel("Information Value, ед.")
ax.set_title("Информационная ценность признаков (обучающая выборка)")
ax.grid(axis="y", visible=False)
save_fig(fig, "03_iv")
plt.show()

# %% [markdown]
# ## 2. Скоринговая карта
#
# Логистическая регрессия на WoE-признаках; баллы по шкале: **больше баллов = ниже риск
# остановки**. 600 баллов соответствуют шансам «завершено : остановлено» = 50 : 1, каждые
# +20 баллов удваивают эти шансы. Метки «(rare)» и «(missing)» — служебные корзины для редких
# категорий и пропусков.

# %%
coefs = pd.Series(card.model_.coef_[0], index=card.features_)
all_negative = bool((coefs < 0).all())
print("Коэффициенты при WoE (ожидаемо все < 0):")
print(coefs.round(3).to_string())
print("Предупреждения при обучении:", [str(w.message) for w in w_full] or "нет")
print("Все коэффициенты отрицательные:", "да" if all_negative else "НЕТ — см. предупреждение")

# %%
pts = card.points_table()
pts_show = pts.assign(
    event_rate=pts.event_rate.map(ru_pct),
    woe=pts.woe.map(lambda v: ru_num(v, 2)),
    points=pts.points.map(lambda v: ru_num(v, 1)),
)[["feature", "bin", "n", "event_rate", "woe", "points"]]
pd.set_option("display.max_rows", 200)
pts_show

# %% [markdown]
# ## 3. Качество на тесте: скоринговая карта, CatBoost и контроль утечки
#
# Gini = 2·AUC − 1. 95% ДИ — бутстреп по тестовым строкам (200 повторов, seed 42).

# %%
rng = np.random.default_rng(42)


def boot_ci(y, p, n=200):
    y, p = np.asarray(y), np.asarray(p)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        out.append(2 * roc_auc_score(y[i], p[i]) - 1)
    return [float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))]


p_card = card.predict_proba(Xte)
gini_card = gini(yte, p_card)
gini_card_ci = boot_ci(yte, p_card)
print(
    f"Скоринговая карта, test Gini = {ru_num(gini_card, 3)} (ДИ {gini_card_ci[0]:.3f}–{gini_card_ci[1]:.3f})"
)

# %% [markdown]
# ### registration_year — контроль «винтажа», а не причина
#
# Год регистрации при временном сплите работает как прокси «из какого поколения реестра
# исследование»: тестовые строки целиком попадают в верхнюю корзину обучения. Это
# контрольная переменная, а не причинный фактор. Поэтому ниже метрики приведены и с ней, и без.

# %%
no_year = [c for c in ALLOWED if c != "registration_year"]
with warnings.catch_warnings(record=True) as w_ny:
    warnings.simplefilter("always")
    card_ny = Scorecard().fit(Xtr[no_year], ytr)
p_card_ny = card_ny.predict_proba(Xte[no_year])
gini_card_ny = gini(yte, p_card_ny)
psi_ny = psi(card_ny.score(Xtr[no_year]), card_ny.score(Xte[no_year]))
psi_full = psi(card.score(Xtr), card.score(Xte))
print(f"С registration_year:    Gini {gini_card:.3f}, PSI {psi_full:.3f}")
print(f"Без registration_year:  Gini {gini_card_ny:.3f}, PSI {psi_ny:.3f}")
print("Все коэффициенты без года отрицательные:", bool((card_ny.model_.coef_[0] < 0).all()))

# %% [markdown]
# ### CatBoost на тех же признаках
#
# Категориальные признаки — как есть (`cat_features`), `random_seed=42`. Число деревьев
# выбирается по валидационному срезу внутри обучающих лет (обучение 2008–2013, валидация
# 2014), затем модель переобучается на всех 2008–2014 с найденным числом деревьев.
# Тестовый период в подборе не участвует.

# %%
CAT = [c for c in ALLOWED if Xtr[c].dtype == object or str(Xtr[c].dtype) in ("string", "category")]


def prep(X):
    X = X.copy()
    for c in CAT:
        X[c] = X[c].fillna("(missing)").astype(str)
    return X


def fit_cb(X, y, years, cat):
    base = dict(
        loss_function="Logloss", learning_rate=0.08, depth=6, random_seed=42, verbose=False,
        thread_count=-1, allow_writing_files=False,
    )  # fmt: skip
    m = years < 2014
    es = CatBoostClassifier(iterations=1500, od_type="Iter", od_wait=60, **base)
    es.fit(
        Pool(X[m], y[m], cat_features=cat),
        eval_set=Pool(X[~m], y[~m], cat_features=cat),
        use_best_model=True,
    )
    n_it = es.get_best_iteration() + 1
    final = CatBoostClassifier(iterations=n_it, **base)
    final.fit(Pool(X, y, cat_features=cat))
    return final, n_it


Xtr_cb, Xte_cb = prep(Xtr), prep(Xte)
cb, n_it = fit_cb(Xtr_cb, ytr, train["start_year"].to_numpy(), CAT)
p_cb = cb.predict_proba(Pool(Xte_cb, cat_features=CAT))[:, 1]
gini_cb = gini(yte, p_cb)
gini_cb_ci = boot_ci(yte, p_cb)
print(
    f"CatBoost ({n_it} деревьев), test Gini = {gini_cb:.3f} (ДИ {gini_cb_ci[0]:.3f}–{gini_cb_ci[1]:.3f})"
)

cat_ny = [c for c in CAT if c != "registration_year"]
cb_ny, _ = fit_cb(Xtr_cb[no_year], ytr, train["start_year"].to_numpy(), cat_ny)
gini_cb_ny = gini(yte, cb_ny.predict_proba(Pool(Xte_cb[no_year], cat_features=cat_ny))[:, 1])
print(f"CatBoost без registration_year: Gini {gini_cb_ny:.3f}")

# %% [markdown]
# ### Демонстрация утечки
#
# Отдельный прогон: к тем же признакам добавлены `n_sites` и `enrollment_count` — они
# появляются только по ходу исследования (остановленное исследование успевает набрать
# меньше участников и открыть меньше площадок). **Эта модель в проекте не используется**:
# она нужна, чтобы показать, как выглядит утечка — метрика растёт, а прикладного смысла нет,
# ведь при регистрации этих чисел ещё нет.

# %%
extra = q(
    """
    select m.nct_id, s.n_sites, s.enrollment_count
    from marts.model_features as m inner join marts.fct_studies as s using (nct_id)
    """
)
leak = raw[["nct_id"]].merge(extra, on="nct_id", how="left").set_index(raw.index)
Xtr_l = Xtr_cb.join(leak.loc[train.index, ["n_sites", "enrollment_count"]])
Xte_l = Xte_cb.join(leak.loc[test.index, ["n_sites", "enrollment_count"]])
cb_l, n_it_l = fit_cb(Xtr_l, ytr, train["start_year"].to_numpy(), CAT)
p_leak = cb_l.predict_proba(Pool(Xte_l, cat_features=CAT))[:, 1]
gini_leak = gini(yte, p_leak)
print(f"С n_sites и enrollment_count: test Gini = {gini_leak:.3f} (против {gini_cb:.3f} без них)")

# %% [markdown]
# ## 4. ROC и калибровка

# %%
fig, ax = plt.subplots(figsize=(6.4, 6))
for p, name, col, ls in [
    (p_card, f"скоринговая карта (Gini {ru_num(gini_card, 2)})", BLUE, "-"),
    (p_cb, f"CatBoost (Gini {ru_num(gini_cb, 2)})", ORANGE, "-"),
    (p_leak, f"с утечкой n_sites, enrollment (Gini {ru_num(gini_leak, 2)})", RED, "--"),
]:
    fpr, tpr, _ = roc_curve(yte, p)
    ax.plot(fpr, tpr, color=col, linestyle=ls, label=name, linewidth=1.6)
ax.plot([0, 1], [0, 1], color="#999", linewidth=1)
ax.set_xlabel("Доля ложных срабатываний (FPR)")
ax.set_ylabel("Доля найденных остановок (TPR)")
ax.set_title("ROC на тестовом периоде 2015–2018")
ax.legend(loc="lower right", fontsize=8.5)
ax.set_aspect("equal")
save_fig(fig, "03_roc")
plt.show()


# %%
def calib(y, p, bins=10):
    d = pd.DataFrame({"y": np.asarray(y), "p": p})
    d["b"] = pd.qcut(d.p.rank(method="first"), bins, labels=False)
    g = d.groupby("b").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    ece = float((g.n / g.n.sum() * (g.p - g.y).abs()).sum())
    return g, ece


cal_card, ece_card = calib(yte, p_card)
cal_cb, ece_cb = calib(yte, p_cb)
print(f"ECE (10 корзин равной численности): карта {ece_card:.4f}, CatBoost {ece_cb:.4f}")
print(f"Средний прогноз карты {p_card.mean():.3f} против фактической доли {yte.mean():.3f}")

fig, ax = plt.subplots(figsize=(6.4, 6))
ax.plot([0, 0.6], [0, 0.6], color="#999", linewidth=1)
ax.plot(cal_card.p, cal_card.y, "o-", color=BLUE, label="скоринговая карта", linewidth=1.5)
ax.plot(cal_cb.p, cal_cb.y, "s-", color=ORANGE, label="CatBoost", linewidth=1.5)
ax.set_xlabel("Средняя предсказанная вероятность остановки")
ax.set_ylabel("Фактическая доля остановленных")
ax.set_title("Калибровка на тесте (10 корзин равной численности)")
lim = max(cal_card.p.max(), cal_card.y.max(), cal_cb.p.max(), cal_cb.y.max()) * 1.05
lo = min(cal_card.p.min(), cal_card.y.min(), cal_cb.p.min(), cal_cb.y.min()) * 0.9
ax.set_xlim(lo, lim)
ax.set_ylim(lo, lim)
ax.set_aspect("equal")
ax.legend(loc="upper left")
save_fig(fig, "03_calibration")
plt.show()

# %% [markdown]
# ## 5. Что даёт вклад: SHAP для CatBoost
#
# Значения SHAP (вклад признака в логит прогноза) считаем на случайной выборке до 5 000
# тестовых строк; показан средний модуль вклада.

# %%
samp = Xte_cb.sample(min(5000, len(Xte_cb)), random_state=42)
sv = cb.get_feature_importance(Pool(samp, cat_features=CAT), type="ShapValues")[:, :-1]
mean_abs = pd.Series(np.abs(sv).mean(axis=0), index=samp.columns).sort_values()
fig, ax = plt.subplots(figsize=(9, 4.8))
ax.barh(mean_abs.index, mean_abs.values, color=BLUE, height=0.65)
ax.set_xlabel("Средний модуль вклада SHAP в логит риска остановки")
ax.set_title("Вклад признаков в прогноз CatBoost (выборка 5 000 тестовых строк)")
ax.grid(axis="y", visible=False)
save_fig(fig, "03_shap_summary")
plt.show()

# %% [markdown]
# ## 6. Стабильность: PSI между train и test
#
# PSI считается по итоговому баллу карты. Ориентиры: < 0,1 — стабильно, 0,1–0,25 —
# умеренный сдвиг, > 0,25 — существенный.

# %%
print(f"PSI train→test: с registration_year {psi_full:.3f}; без него {psi_ny:.3f}")
sh = pd.DataFrame(
    {
        "доля остановленных": [ytr.mean(), yte.mean()],
        "доля индустрии": [
            (Xtr.lead_sponsor_class == "INDUSTRY").mean(),
            (Xte.lead_sponsor_class == "INDUSTRY").mean(),
        ],
    },
    index=["train 2008–2014", "test 2015–2018"],
).map(ru_pct)
sh

# %% [markdown]
# ## Запись результатов

# %%
record(
    "risk_model",
    n_train=n_train,
    n_test=n_test,
    gini_scorecard_test=gini_card,
    gini_scorecard_test_ci=gini_card_ci,
    gini_catboost_test=gini_cb,
    gini_catboost_test_ci=gini_cb_ci,
    gini_catboost_test_no_year=gini_cb_ny,
    gini_with_leaky_test=gini_leak,
    gini_scorecard_test_no_year=gini_card_ny,
    psi_train_test=psi_full,
    psi_train_test_no_year=psi_ny,
    calibration_ece=ece_card,
    calibration_ece_catboost=ece_cb,
    top_iv_features=top_iv,
    iv_values={k: float(v) for k, v in iv.items()},
    all_coefficients_negative=all_negative,
    catboost_iterations=int(n_it),
    base_rate_train=float(ytr.mean()),
    base_rate_test=float(yte.mean()),
)
record(
    "headline",
    gini_scorecard=ru_num(gini_card, 2),
    gini_catboost=ru_num(gini_cb, 2),
    gini_leaky=ru_num(gini_leak, 2),
    psi=ru_num(psi_full, 2),
)

# %% [markdown]
# ## Вывод

# %%
Markdown(
    f"**Для аналитика, который будет использовать модель при планировании портфеля.** "
    f"По признакам, известным при регистрации, скоринговая карта даёт на тесте 2015–2018 "
    f"Gini {ru_num(gini_card, 2)} (ДИ {ru_num(gini_card_ci[0], 2)}–{ru_num(gini_card_ci[1], 2)}), "
    f"CatBoost — {ru_num(gini_cb, 2)}: сложная модель почти ничего не добавляет, поэтому "
    f"прозрачная карта предпочтительнее. Это умеренная ранжирующая способность: "
    f"по заявке можно отличить более рискованные исследования от менее рискованных, но не "
    f"предсказать судьбу конкретного. Значения n_sites и enrollment_count поднимают Gini до "
    f"{ru_num(gini_leak, 2)} — это утечка из будущего, а не качество. Без registration_year "
    f"(контроль «винтажа», а не причина) Gini карты {ru_num(gini_card_ny, 2)}, PSI "
    f"{ru_num(psi_ny, 2)} против {ru_num(psi_full, 2)} с ним. Все коэффициенты карты "
    f"{'отрицательные, баллы идут против риска как задумано' if all_negative else 'не все отрицательные — см. предупреждение'}. "
    f"Ограничения: калибровка сдвинута (ECE {ru_num(ece_card, 3)}, доля остановленных в тесте "
    f"{ru_pct(yte.mean())} против {ru_pct(ytr.mean())} в обучении), модель описывает связи "
    f"в реестре, а не причины, и данные вносят сами спонсоры."
)
