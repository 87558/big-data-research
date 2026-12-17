"""ИДЗ «Факторы восприятия ценности ИИ-инструментов пользователями».
"""
import sys
import time
from math import exp, lgamma, sqrt
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, r2_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ======================================================================
# Разделы 1-2: постановка задачи и первичный анализ
# ======================================================================
def step_primary(data_path):
    DATA = data_path
    FIG = Path("fig")
    TARGET = "value_for_money"
    USER_NUM = ["rating", "sentiment_score", "ease_of_use", "feature_quality",
                "value_for_money", "monthly_usage_hours", "churn_risk"]
    CATEGORIES = ["subscription_plan", "pricing_model", "growth_stage", "sentiment_label",
                  "recommend_to_others", "primary_use_case", "user_role", "industry",
                  "country", "review_text"]


    def save(name):
        plt.tight_layout()
        plt.savefig(FIG / name, dpi=130)
        plt.close()


    # ---------- 1. Постановка задачи: выборка ----------
    def sample_info(df):
        n = len(df)
        z = stats.norm.ppf(0.975)
        # размер выборки для обнаружения r = 0,25 (alpha = 0,05, мощность 0,8)
        n_corr = ((z + stats.norm.ppf(0.8)) / np.arctanh(0.25)) ** 2 + 3
        return pd.Series({
            "Объём выборки": n,
            "Число признаков": df.shape[1],
            "Первая дата": df["review_date"].min().date(),
            "Последняя дата": df["review_date"].max().date(),
            "Ошибка среднего value_for_money (95%)": z * df[TARGET].std() / np.sqrt(n),
            "Предельная ошибка доли (95%), п.п.": z * np.sqrt(0.25 / n) * 100,
            "Нужно наблюдений для r=0,25": int(np.ceil(n_corr)),
        }, name="значение")


    # ---------- 2.2 Частотный анализ ----------
    def frequencies(df):
        parts = []
        for col in CATEGORIES:
            counts = df[col].value_counts()
            parts.append(pd.DataFrame({
                "признак": col, "категория": counts.index, "частота": counts.values,
                "доля, %": (counts.values / len(df) * 100).round(1)}))
        return pd.concat(parts, ignore_index=True)


    # ---------- 2.3 Очистка данных ----------
    def cleaning(df, num):
        q1, q3 = df[num].quantile(0.25), df[num].quantile(0.75)
        iqr = q3 - q1
        outliers = ((df[num] < q1 - 1.5 * iqr) | (df[num] > q3 + 1.5 * iqr)).sum()
        print("Пропуски:", int(df.isna().sum().sum()))
        print("Полные дубликаты:", int(df.duplicated().sum()))
        print("Индекс тональности по меткам:")
        print(df.groupby("sentiment_label")["sentiment_score"].agg(["min", "max"]))
        return pd.DataFrame({"min": df[num].min(), "max": df[num].max(),
                             "выбросы 1,5·IQR": outliers})


    # ---------- 2.4-2.9 Числовые характеристики ----------
    def descriptive(df, num):
        tables = {k: {} for k in ["structural", "five", "variation", "shape", "normality", "robust"]}
        for col in num:
            x = df[col]
            q = x.quantile([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
            iqr = q[0.75] - q[0.25]
            mad = (x - x.median()).abs().median()
            d_stat, p = stats.kstest((x - x.mean()) / x.std(), "norm")
            tables["structural"][col] = {"среднее": x.mean(), "мода": x.mode().iloc[0],
                                         "D1": q[0.1], "D9": q[0.9]}
            tables["five"][col] = {"min": x.min(), "Q1": q[0.25], "медиана": q[0.5],
                                   "Q3": q[0.75], "max": x.max()}
            tables["variation"][col] = {"размах": x.max() - x.min(),
                                        "ср. лин. откл.": (x - x.mean()).abs().mean(),
                                        "дисперсия": x.var(), "ст. откл.": x.std(),
                                        "IQR": iqr, "CV, %": x.std() / x.mean() * 100}
            tables["shape"][col] = {"асимметрия": x.skew(), "эксцесс": x.kurt()}
            tables["normality"][col] = {"D": d_stat, "p": p,
                                        "нормальное": "да" if p > 0.05 else "нет"}
            tables["robust"][col] = {"P5": q[0.05], "P95": q[0.95],
                                     "MAD": mad, "NMAD": 1.4826 * mad}
        return {k: pd.DataFrame.from_dict(v, orient="index") for k, v in tables.items()}


    # ---------- Диаграммы ----------
    def bar_counts(ax, series, title):
        counts = series.value_counts()
        ax.barh(counts.index.astype(str), counts.values)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=9)
        ax.tick_params(labelsize=7)


    def grid(df, cols, name, kind):
        rows = int(np.ceil(len(cols) / 3))
        fig, axes = plt.subplots(rows, 3, figsize=(9, 2.3 * rows), squeeze=False)
        for ax, col in zip(axes.flat, cols):
            x = df[col]
            if kind == "hist":
                ax.hist(x, bins=9, edgecolor="white")
                ax.axvline(x.mean(), color="red", label="среднее")
                ax.axvline(x.median(), color="black", ls="--", label="медиана")
            elif kind == "box":
                ax.boxplot(x, orientation="horizontal")
                ax.set_yticks([])
            else:
                (theor, ordered), (slope, inter, _) = stats.probplot(x)
                ax.plot(theor, ordered, ".")
                ax.plot(theor, slope * theor + inter, "r")
            ax.set_title(col, fontsize=8)
            ax.tick_params(labelsize=7)
        for ax in axes.flat[len(cols):]:
            ax.axis("off")
        if kind == "hist":
            axes[0, 0].legend(fontsize=7)
        save(name)


    def charts(df, num, tables):
        FIG.mkdir(exist_ok=True)

        types = {"Номинальные": 10, "Порядковые": 2, "Бинарные": 1, "Дискретные (год)": 1,
                 "Количественные (пользователь)": 7, "Количественные (продукт)": 11,
                 "Идентификатор": 1, "Текст": 1, "Дата": 1}
        plt.figure(figsize=(7, 3))
        plt.barh(list(types), list(types.values()))
        plt.gca().invert_yaxis()
        plt.title("Признаки по типам")
        save("01_types.png")

        for name, cols, shape, size in [
                ("02_freq.png", CATEGORIES[:6], (3, 2), (8, 10)),
                ("03_freq_users.png", CATEGORIES[6:9], (3, 1), (7, 11))]:
            fig, axes = plt.subplots(*shape, figsize=size)
            for ax, col in zip(axes.flat, cols):
                bar_counts(ax, df[col], col)
            save(name)

        grid(df, USER_NUM, "04_hist_user.png", "hist")
        grid(df, [c for c in num if c not in USER_NUM], "05_hist_product.png", "hist")
        grid(df, num, "06_box.png", "box")

        cv = tables["variation"]["CV, %"]
        plt.figure(figsize=(8, 6))
        plt.barh(cv.index, cv.values)
        plt.axvline(33, color="red", ls="--")
        plt.gca().invert_yaxis()
        plt.title("Коэффициент вариации, %")
        save("07_cv.png")

        fig, axes = plt.subplots(1, 2, figsize=(9, 6), sharey=True)
        for ax, col in zip(axes, ["асимметрия", "эксцесс"]):
            ax.barh(tables["shape"].index, tables["shape"][col])
            ax.axvline(0, color="black", lw=0.8)
            ax.set_title(col)
        axes[0].invert_yaxis()
        save("08_shape.png")

        grid(df, USER_NUM, "09_qq.png", "qq")

        x = df[TARGET]
        med, nmad = x.median(), 1.4826 * (x - x.median()).abs().median()
        plt.figure(figsize=(8, 3.5))
        plt.hist(x, bins=14, edgecolor="white")
        plt.axvspan(med - nmad, med + nmad, alpha=0.15, color="orange", label="медиана ± NMAD")
        for value, label, color in [(x.quantile(0.05), "P5", "red"), (med, "медиана", "black"),
                                    (x.quantile(0.95), "P95", "green")]:
            plt.axvline(value, color=color, ls="--", label=label)
        plt.title(f"{TARGET}: робастные показатели")
        plt.legend()
        save("10_robust.png")


    def main():
        df = pd.read_csv(DATA, parse_dates=["review_date"])
        num = [c for c in df.select_dtypes("number").columns if c != "recommend_to_others"]

        info = sample_info(df)
        print(info, "\n")
        sheets = {"sample": info.to_frame(), "frequencies": frequencies(df),
                  "cleaning": cleaning(df, num)}
        tables = descriptive(df, num)
        sheets.update(tables)

        with pd.ExcelWriter("results.xlsx") as writer:
            for name, table in sheets.items():
                table.round(3).to_excel(writer, sheet_name=name, index=name != "frequencies")

        charts(df, num, tables)
        print("\nГотово: results.xlsx и папка fig")

    main()


# ======================================================================
# Раздел 3: связи, регрессия, ANOVA, кластеры
# ======================================================================
def step_relations(data_path):
    DATA = data_path
    FIG = Path("fig3")
    ALPHA = 0.05

    # Гипотезы: (фактор, результат, тип связи, предположение)
    # rank   - порядковые/количественные признаки (Спирмен и Фехнер)
    # chi2   - есть номинальный признак (хи-квадрат)
    # binary - два альтернативных признака (ассоциация и контингенция)
    HYPOTHESES = [
        ("ease_of_use", "value_for_money", "rank", "Удобство повышает ценность"),
        ("feature_quality", "value_for_money", "rank", "Качество функций повышает ценность"),
        ("monthly_usage_hours", "value_for_money", "rank", "Частое использование повышает ценность"),
        ("value_for_money", "rating", "rank", "Ценность повышает общую оценку"),
        ("rating", "sentiment_score", "rank", "Высокая оценка связана с позитивной тональностью"),
        ("rating", "churn_risk", "rank", "Высокая оценка снижает риск оттока"),
        ("growth_stage_rank", "rating", "rank", "Зрелые продукты получают более высокие оценки"),
        ("subscription_plan", "value_for_money", "chi2", "Ценность зависит от тарифа"),
        ("pricing_model", "value_for_money", "chi2", "Ценность зависит от модели оплаты"),
        ("category", "value_for_money", "chi2", "Ценность зависит от категории инструмента"),
        ("user_role", "value_for_money", "chi2", "Ценность зависит от роли пользователя"),
        ("primary_use_case", "recommend_to_others", "chi2", "Рекомендация зависит от сценария"),
        ("is_paid", "recommend_to_others", "binary", "Платный тариф связан с рекомендацией"),
    ]


    def save(name):
        plt.tight_layout()
        plt.savefig(FIG / name, dpi=130)
        plt.close()


    def strength(value):
        """Шкала Чеддока."""
        v = abs(value)
        for limit, label in [(0.1, "практически нет"), (0.3, "слабая"), (0.5, "умеренная"),
                             (0.7, "заметная"), (0.9, "высокая")]:
            if v < limit:
                return label
        return "весьма высокая"


    def fechner(x, y):
        sx, sy = np.sign(x - x.mean()), np.sign(y - y.mean())
        same = (sx == sy).sum()
        return (same - (len(x) - same)) / len(x)


    def binned(series):
        """Количественный признак -> интервалы по квантилям (для хи-квадрат)."""
        if series.nunique() <= 5:
            return series
        return pd.qcut(series, 4, duplicates="drop")


    def test_hypotheses(df):
        rows = []
        for factor, result, kind, text in HYPOTHESES:
            x, y = df[factor], df[result]
            row = {"гипотеза": text, "фактор": factor, "результат": result}
            if kind == "rank":
                rho, p = stats.spearmanr(x, y)
                row.update(метод="Спирмен | Фехнер", коэффициент=rho, Фехнер=fechner(x, y), p=p,
                           обоснование="порядковые/количественные, распределение не нормальное")
            elif kind == "chi2":
                table = pd.crosstab(x, binned(y))
                chi2, p, dof, expected = stats.chi2_contingency(table)
                v = np.sqrt(chi2 / (len(df) * (min(table.shape) - 1)))
                row.update(метод="хи-квадрат (сила: V Крамера)", коэффициент=v, хи2=chi2,
                           df=dof, p=p, мин_ожидаемая_частота=expected.min(),
                           обоснование="есть качественный номинальный признак")
            else:
                table = pd.crosstab(x, y)
                a, b, c, d = table.values.astype(float).ravel()
                assoc = (a * d - b * c) / (a * d + b * c)
                phi = (a * d - b * c) / np.sqrt((a + b) * (c + d) * (a + c) * (b + d))
                p = stats.chi2_contingency(table, correction=False)[1]
                row.update(метод="коэф. ассоциации и контингенции", коэффициент=phi,
                           ассоциация=assoc, p=p, обоснование="оба признака альтернативные")
            row["сила связи"] = strength(row["коэффициент"])
            row["значима"] = "да" if row["p"] < ALPHA else "нет"
            rows.append(row)
        return pd.DataFrame(rows)


    def plot_links(df, res):
        cols = ["rating", "sentiment_score", "churn_risk", "value_for_money", "ease_of_use",
                "feature_quality", "monthly_usage_hours", "growth_stage_rank"]
        corr = df[cols].corr(method="spearman")
        plt.figure(figsize=(8, 7))
        plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
        plt.colorbar()
        plt.xticks(range(len(cols)), cols, rotation=60, ha="right")
        plt.yticks(range(len(cols)), cols)
        for i in range(len(cols)):
            for j in range(len(cols)):
                plt.text(j, i, f"{corr.iat[i, j]:.2f}", ha="center", va="center", fontsize=8)
        plt.title("Корреляции Спирмена")
        save("01_spearman.png")

        plt.figure(figsize=(9, 6))
        plt.barh(res["фактор"] + " → " + res["результат"], res["коэффициент"])
        plt.gca().invert_yaxis()
        plt.title("Сила связи (ρ, V или φ)")
        save("02_strength.png")

        fig, axes = plt.subplots(3, 2, figsize=(11, 13))
        for ax, (factor, result, kind, _) in zip(
                axes.flat, [h for h in HYPOTHESES if h[2] != "rank"]):
            pd.crosstab(df[factor], binned(df[result]), normalize="index").plot(
                kind="barh", stacked=True, ax=ax)
            ax.set_title(f"{factor} → {result}", fontsize=9)
            ax.legend(fontsize=6)
            ax.tick_params(labelsize=7)
        save("03_contingency.png")


    def regression(df, res):
        """Регрессия для самой сильной значимой связи между количественными признаками."""
        cand = res[(res["метод"] == "Спирмен | Фехнер") & (res["p"] < ALPHA)]
        best = cand.loc[cand["коэффициент"].abs().idxmax()]
        fx, fy = best["фактор"], best["результат"]
        x_tr, x_te, y_tr, y_te = train_test_split(df[fx], df[fy], test_size=0.2, random_state=42)

        models = {}
        for name, degree in [("линейная", 1), ("квадратичная", 2), ("кубическая", 3)]:
            coef = np.polyfit(x_tr, y_tr, degree)
            pred = np.polyval(coef, x_te)
            models[name] = {"coef": coef, "R2": r2_score(y_te, pred),
                            "MAE": mean_absolute_error(y_te, pred)}
        table = pd.DataFrame(models).T
        print(f"\nСамая сильная связь: {fx} → {fy}, rho = {best['коэффициент']:.3f}")
        print(table[["R2", "MAE"]])

        b1, b0 = models["линейная"]["coef"]
        resid = y_tr - (b0 + b1 * x_tr)
        low, high = np.quantile(resid, [0.025, 0.975])
        new_x = np.array([3.0, 4.0, 4.5])
        forecast = pd.DataFrame({fx: new_x, f"прогноз {fy}": b0 + b1 * new_x})
        forecast["нижняя 95%"] = forecast[f"прогноз {fy}"] + low
        forecast["верхняя 95%"] = forecast[f"прогноз {fy}"] + high
        if fy in ("sentiment_score", "churn_risk"):
            forecast.iloc[:, 1:] = forecast.iloc[:, 1:].clip(0, 1)
        print(f"Формула: {fy} = {b0:.4f} + {b1:.4f} * {fx}")
        print(forecast.round(3).to_string(index=False))

        plt.figure(figsize=(8, 5))
        sample = df.sample(min(3000, len(df)), random_state=42)
        plt.scatter(sample[fx], sample[fy], s=5, alpha=0.3)
        grid = np.linspace(df[fx].min(), df[fx].max(), 100)
        for name, m in models.items():
            plt.plot(grid, np.polyval(m["coef"], grid), label=f"{name}, R²={m['R2']:.3f}")
        plt.xlabel(fx)
        plt.ylabel(fy)
        plt.legend()
        save("04_regression.png")

        plt.figure(figsize=(8, 4))
        plt.hist(resid, bins=50)
        plt.title("Остатки линейной модели")
        save("05_residuals.png")
        table["coef"] = table["coef"].astype(str)
        return table, forecast


    def variance_analysis(df):
        """ANOVA; так как распределения не нормальны, проверяем критерием Краскела-Уоллиса."""
        rows = []
        for group in ["subscription_plan", "pricing_model", "category", "tool_name", "user_role"]:
            for target in ["value_for_money", "rating"]:
                samples = [g[target].values for _, g in df.groupby(group)]
                f, p_f = stats.f_oneway(*samples)
                h, p_h = stats.kruskal(*samples)
                grand = df[target].mean()
                eta2 = (sum(len(s) * (s.mean() - grand) ** 2 for s in samples)
                        / ((df[target] - grand) ** 2).sum())
                rows.append({"группировка": group, "признак": target, "F": f, "p ANOVA": p_f,
                             "H": h, "p Краскела-Уоллиса": p_h, "eta2": eta2,
                             "различия значимы": "да" if p_h < ALPHA else "нет",
                             "доля объяснённой дисперсии, %": eta2 * 100})
        for group in ["subscription_plan", "category"]:
            order = df.groupby(group)["value_for_money"].median().sort_values().index
            plt.figure(figsize=(9, 6))
            plt.boxplot([df.loc[df[group] == g, "value_for_money"] for g in order],
                        orientation="horizontal", tick_labels=list(order), showmeans=True)
            plt.title(f"value_for_money по {group}")
            save(f"06_anova_{group}.png")

        groups = dict(tuple(df.groupby("subscription_plan")["value_for_money"]))
        tukey = stats.tukey_hsd(*[g.values for g in groups.values()])
        names = list(groups)
        pairs = pd.DataFrame(
            [{"группа 1": names[i], "группа 2": names[j],
              "разность средних": tukey.statistic[i, j], "p Тьюки": tukey.pvalue[i, j]}
             for i in range(len(names)) for j in range(i + 1, len(names))])
        return pd.DataFrame(rows), pairs


    def clustering(df):
        """Объекты - отзывы пользователей; метод k-средних."""
        cols = ["value_for_money", "ease_of_use", "feature_quality",
                "rating", "churn_risk", "monthly_usage_hours"]
        z = StandardScaler().fit_transform(df[cols])
        idx = np.random.RandomState(42).choice(len(df), min(5000, len(df)), replace=False)

        ks, inertia, silh = range(2, 8), [], []
        for k in ks:
            km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(z)
            inertia.append(km.inertia_)
            silh.append(silhouette_score(z[idx], km.labels_[idx]))
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].plot(ks, inertia, "o-")
        axes[0].set_title("Метод локтя")
        axes[1].plot(ks, silh, "o-")
        axes[1].set_title("Средний силуэт")
        save("07_choose_k.png")

        k = 4  # выбрано по локтю и удобству интерпретации; 
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(z)
        df["cluster"] = km.labels_
        profile = df.groupby("cluster")[cols + ["recommend_to_others"]].mean()
        profile["размер"] = df["cluster"].value_counts()
        profile["доля, %"] = profile["размер"] / len(df) * 100

        # Название складывается из отличий кластера от среднего (в ст. отклонениях)
        centers = pd.DataFrame(km.cluster_centers_, columns=cols)
        words = {"value_for_money": ("высокая ценность", "низкая ценность"),
                 "ease_of_use": ("очень удобно", "неудобно"),
                 "feature_quality": ("сильные функции", "слабые функции"),
                 "rating": ("высокая оценка", "низкая оценка"),
                 "churn_risk": ("риск ухода", "лояльные"),
                 "monthly_usage_hours": ("активные", "редко используют")}
        names = {}
        for c, row in centers.iterrows():
            top = row.abs().sort_values(ascending=False).head(3).index
            names[c] = ", ".join(words[f][0 if row[f] > 0 else 1] for f in top)
        profile.insert(0, "название", pd.Series(names))
        df["cluster_name"] = df["cluster"].map(names)

        points = PCA(n_components=2).fit_transform(z)
        plt.figure(figsize=(9, 7))
        for c in range(k):
            m = idx[km.labels_[idx] == c]
            plt.scatter(points[m, 0], points[m, 1], s=5, alpha=0.4, label=f"{c}: {names[c]}")
        plt.legend(fontsize=8)
        plt.title("Кластеры в пространстве двух главных компонент")
        save("08_clusters.png")

        centers.plot(kind="bar", figsize=(10, 5))
        plt.title("Профили кластеров (стандартизованные значения)")
        plt.xlabel("кластер")
        plt.legend(fontsize=7)
        save("09_profiles.png")

        quality = pd.DataFrame({"k": list(ks), "инерция": inertia, "силуэт": silh})
        return profile, quality


    def main():
        FIG.mkdir(exist_ok=True)
        df = pd.read_csv(DATA)
        stages = {"Emerging": 1, "Growth": 2, "Scaling": 3, "Enterprise Mature": 4}
        df["growth_stage_rank"] = df["growth_stage"].map(stages)
        df["is_paid"] = df["subscription_plan"].isin(["Paid Individual", "Team", "Enterprise"]).astype(int)

        res = test_hypotheses(df)
        print(res[["фактор", "результат", "метод", "коэффициент", "p", "сила связи"]].to_string(index=False))
        plot_links(df, res)
        models, forecast = regression(df, res)
        anova, pairs = variance_analysis(df)
        print("\n", anova[["группировка", "признак", "p ANOVA", "p Краскела-Уоллиса", "eta2"]].to_string(index=False))
        profile, quality = clustering(df)
        print("\n", quality.round(3).to_string(index=False))
        print("\n", profile.round(3).to_string())

        with pd.ExcelWriter("results_3.xlsx") as writer:
            res.to_excel(writer, sheet_name="hypotheses", index=False)
            models.to_excel(writer, sheet_name="regression")
            forecast.to_excel(writer, sheet_name="forecast", index=False)
            anova.to_excel(writer, sheet_name="anova", index=False)
            pairs.to_excel(writer, sheet_name="tukey", index=False)
            profile.to_excel(writer, sheet_name="clusters")
            quality.to_excel(writer, sheet_name="choose_k", index=False)
        print("\nГотово: results_3.xlsx и папка fig3")

    main()


# ======================================================================
# Раздел 4: контроль качества
# ======================================================================
def step_quality(data_path):
    DATA = data_path
    FIG = Path("fig4")
    TARGET = "value_for_money"
    LSL, USL = 3.0, 5.0   # LSL - принятое требование: не ниже 3 из 5; USL - верх шкалы

    # Группировка текстов негативных отзывов по видам проблем
    PROBLEMS = {
        "The tool can be inaccurate.": "Точность и качество ответов",
        "The tool sometimes gives weak output.": "Точность и качество ответов",
        "The tool has inconsistent quality.": "Точность и качество ответов",
        "The tool requires too much manual correction.": "Много ручных правок",
        "The tool needs better reliability.": "Надёжность",
        "The tool is expensive for the value.": "Высокая цена",
    }


    def save(name):
        plt.tight_layout()
        plt.savefig(FIG / name, dpi=130)
        plt.close()


    def c4(n):
        return sqrt(2 / (n - 1)) * exp(lgamma(n / 2) - lgamma((n - 1) / 2))


    def longest_run(flags):
        best = cur = 0
        for f in flags:
            cur = cur + 1 if f else 0
            best = max(best, cur)
        return best


    def control_charts(df):
        """X-S карты по неделям (объём подгрупп разный, поэтому границы переменные)."""
        week = df["review_date"].dt.to_period("W")
        g = df.groupby(week)[TARGET].agg(["count", "mean", "std"])
        n = g["count"]
        center_x = (g["mean"] * n).sum() / n.sum()
        sigma = sqrt(((n - 1) * g["std"] ** 2).sum() / (n - 1).sum())  # внутригрупповая
        k4 = n.map(c4)

        g["CL_x"] = center_x
        g["UCL_x"] = center_x + 3 * sigma / np.sqrt(n)
        g["LCL_x"] = center_x - 3 * sigma / np.sqrt(n)
        g["CL_s"] = k4 * sigma
        g["UCL_s"] = sigma * (k4 + 3 * np.sqrt(1 - k4 ** 2))
        g["LCL_s"] = (sigma * (k4 - 3 * np.sqrt(1 - k4 ** 2))).clip(lower=0)
        g["вне границ X"] = (g["mean"] > g["UCL_x"]) | (g["mean"] < g["LCL_x"])
        g["вне границ S"] = (g["std"] > g["UCL_s"]) | (g["std"] < g["LCL_s"])
        g.index = g.index.start_time.date

        for col, prefix, title, name in [("mean", "x", "X-карта: среднее", "01_x_chart.png"),
                                         ("std", "s", "S-карта: ст. отклонение", "02_s_chart.png")]:
            plt.figure(figsize=(11, 4))
            plt.plot(g.index, g[col], "o-", ms=3)
            plt.plot(g.index, g[f"CL_{prefix}"], color="green", label="CL")
            plt.plot(g.index, g[f"UCL_{prefix}"], color="red", ls="--", label="UCL / LCL")
            plt.plot(g.index, g[f"LCL_{prefix}"], color="red", ls="--")
            bad = g[g[f"вне границ {prefix.upper()}"]]
            plt.scatter(bad.index, bad[col], color="red", zorder=3)
            plt.title(f"{title} {TARGET} по неделям")
            plt.legend()
            plt.xticks(rotation=45)
            save(name)

        above = g["mean"] > center_x
        diff = np.sign(g["mean"].diff().dropna())
        summary = {
            "Число подгрупп (недель)": len(g),
            "Объём подгруппы, min": int(n.min()),
            "Объём подгруппы, max": int(n.max()),
            "Центральная линия X": center_x,
            "Внутригрупповая сигма": sigma,
            "Точек вне границ X": int(g["вне границ X"].sum()),
            "Точек вне границ S": int(g["вне границ S"].sum()),
            "Макс. серия по одну сторону от CL (сигнал при >= 9)": max(longest_run(above), longest_run(~above)),
            "Макс. монотонная серия точек (сигнал при >= 6)": max(longest_run(diff > 0), longest_run(diff < 0)) + 1,
        }
        return g, summary, sigma


    def capability(df, sigma_within):
        x = df[TARGET]
        mean, sigma_total = x.mean(), x.std()
        result = {
            "LSL": LSL, "USL": USL, "Среднее": mean,
            "Cp": (USL - LSL) / (6 * sigma_within),
            "Cpl": (mean - LSL) / (3 * sigma_within),
            "Cpu": (USL - mean) / (3 * sigma_within),
            "Pp": (USL - LSL) / (6 * sigma_total),
            "Ppl": (mean - LSL) / (3 * sigma_total),
            "Ppu": (USL - mean) / (3 * sigma_total),
        }
        result["Cpk"] = min(result["Cpl"], result["Cpu"])
        result["Ppk"] = min(result["Ppl"], result["Ppu"])
        # распределение не нормальное: оценка по персентилям
        p_low, median = x.quantile(0.00135), x.median()
        result["Cpl по персентилям"] = (median - LSL) / (median - p_low)
        result["Доля ниже LSL, %"] = (x < LSL).mean() * 100

        plt.figure(figsize=(8, 4))
        plt.hist(x, bins=np.arange(0.95, 5.11, 0.1), edgecolor="white")
        for value, label, color in [(LSL, "LSL", "red"), (USL, "USL", "red"), (mean, "среднее", "black")]:
            plt.axvline(value, color=color, ls="--")
            plt.text(value, plt.ylim()[1] * 0.92, label, color=color)
        plt.title(f"Пригодность процесса: {TARGET}")
        save("03_capability.png")
        return result


    def pareto(df):
        negative = df[df["sentiment_label"] == "Negative"]
        cause = negative["review_text"].map(PROBLEMS).fillna("Прочее")
        table = cause.value_counts().to_frame("число отзывов")
        table["доля, %"] = table["число отзывов"] / table["число отзывов"].sum() * 100
        table["накопленная доля, %"] = table["доля, %"].cumsum()

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.bar(table.index, table["число отзывов"])
        ax.tick_params(axis="x", rotation=15)
        ax2 = ax.twinx()
        ax2.plot(table.index, table["накопленная доля, %"], "o-", color="red")
        ax2.axhline(80, color="gray", ls="--")
        ax2.set_ylim(0, 105)
        ax.set_title("Диаграмма Парето: проблемы в негативных отзывах")
        save("04_pareto.png")
        return table


    def main():
        FIG.mkdir(exist_ok=True)
        df = pd.read_csv(DATA, parse_dates=["review_date"])
        weekly, summary, sigma = control_charts(df)
        cap = capability(df, sigma)
        par = pareto(df)

        for title, data in [("Управляемость", summary), ("Пригодность", cap)]:
            print(f"\n{title}")
            for key, value in data.items():
                print(f"  {key}: {round(float(value), 4)}")
        print("\nПарето\n", par.round(1).to_string())

        with pd.ExcelWriter("results_4.xlsx") as writer:
            weekly.to_excel(writer, sheet_name="weekly")
            pd.Series(summary, name="значение").to_excel(writer, sheet_name="control")
            pd.Series(cap, name="значение").to_excel(writer, sheet_name="capability")
            par.to_excel(writer, sheet_name="pareto")
        print("\nГотово: results_4.xlsx и папка fig4")

    main()


# ======================================================================
# Раздел 5: динамический ряд
# ======================================================================
def step_timeseries(data_path):
    DATA = data_path
    FIG = Path("fig5")
    TARGET = "value_for_money"
    TRAIN_START = 12   # первые 12 месяцев - обучение, дальше проверка на 1 шаг вперёд
    HORIZON = 3


    def save(name):
        plt.tight_layout()
        plt.savefig(FIG / name, dpi=130)
        plt.close()


    def indicators(y):
        t = pd.DataFrame({"уровень": y})
        t["абс. прирост цепной"] = y.diff()
        t["абс. прирост базисный"] = y - y.iloc[0]
        t["темп роста цепной, %"] = y / y.shift() * 100
        t["темп роста базисный, %"] = y / y.iloc[0] * 100
        t["темп прироста цепной, %"] = t["темп роста цепной, %"] - 100
        t["темп прироста базисный, %"] = t["темп роста базисный, %"] - 100
        t["значение 1% прироста"] = y.shift() / 100
        return t


    # ---------- Модели: каждая принимает прошлые значения и горизонт h ----------
    def naive(y, h):
        return np.repeat(y[-1], h)


    def mean_model(y, h):
        return np.repeat(y.mean(), h)


    def moving_average(y, h):
        hist = list(y)
        for _ in range(h):
            hist.append(np.mean(hist[-3:]))
        return np.array(hist[-h:])


    def exp_smoothing(y, h):
        def run(a):
            level, sse = y[0], 0.0
            for value in y[1:]:
                sse += (value - level) ** 2
                level = a * value + (1 - a) * level
            return sse, level
        alpha = min(np.linspace(0.05, 0.95, 19), key=lambda a: run(a)[0])
        return np.repeat(run(alpha)[1], h)


    def polynomial(degree):
        def model(y, h):
            t = np.arange(len(y))
            return np.polyval(np.polyfit(t, y, degree), np.arange(len(y), len(y) + h))
        return model


    def ar1(y, h):
        b, a = np.polyfit(y[:-1], y[1:], 1)
        out, last = [], y[-1]
        for _ in range(h):
            last = a + b * last
            out.append(last)
        return np.array(out)


    MODELS = {
        "Наивная": naive,
        "Средний уровень": mean_model,
        "Скользящее среднее m=3": moving_average,
        "Экспоненциальное сглаживание": exp_smoothing,
        "Линейный тренд": polynomial(1),
        "Полином 2-й степени": polynomial(2),
        "AR(1)": ar1,
    }


    def compare(y):
        actual = y[TRAIN_START:]
        preds = {name: np.array([f(y[:i], 1)[0] for i in range(TRAIN_START, len(y))])
                 for name, f in MODELS.items()}
        table = pd.DataFrame({
            name: {"MAE": np.abs(actual - p).mean(),
                   "RMSE": np.sqrt(((actual - p) ** 2).mean()),
                   "MAPE, %": (np.abs(actual - p) / actual).mean() * 100}
            for name, p in preds.items()}).T.sort_values("RMSE")
        return table, preds


    def runs_test(y):
        """Критерий серий относительно медианы (H0: уровни случайны)."""
        s = y[y != np.median(y)] > np.median(y)
        n1, n2 = s.sum(), (~s).sum()
        runs = 1 + (s[1:] != s[:-1]).sum()
        mu = 2 * n1 * n2 / (n1 + n2) + 1
        var = (mu - 1) * (mu - 2) / (n1 + n2 - 1)
        z = (runs - mu) / np.sqrt(var)
        return runs, 2 * stats.norm.sf(abs(z))


    def main():
        FIG.mkdir(exist_ok=True)
        df = pd.read_csv(DATA, parse_dates=["review_date"])
        group = df.groupby(df["review_date"].dt.to_period("M"))[TARGET]
        series, counts = group.mean(), group.size()
        series.index = series.index.astype(str)
        y = series.values

        ind = indicators(series)
        mean_increment = (y[-1] - y[0]) / (len(y) - 1)
        mean_rate = (y[-1] / y[0]) ** (1 / (len(y) - 1)) * 100
        slope = stats.linregress(np.arange(len(y)), y)
        runs, p_runs = runs_test(y)
        r1 = np.corrcoef(y[:-1], y[1:])[0, 1]
        summary = {
            "Число уровней": len(y),
            "Средний уровень": y.mean(),
            "Средний уровень (взвешенный по числу отзывов)": np.average(y, weights=counts),
            "Средний абсолютный прирост": mean_increment,
            "Средний темп роста, %": mean_rate,
            "Средний темп прироста, %": mean_rate - 100,
            "Наклон линейного тренда": slope.slope,
            "p-значение наклона": slope.pvalue,
            "Число серий": runs,
            "p критерия серий": p_runs,
            "Автокорреляция 1-го порядка": r1,
        }

        table, preds = compare(y)
        best = table.index[0]
        forecast = MODELS[best](y, HORIZON)
        errors = y[TRAIN_START:] - preds[best]
        half = stats.t.ppf(0.975, len(errors) - 1) * np.sqrt((errors ** 2).mean())
        future = [str(pd.Period(series.index[-1], "M") + i) for i in range(1, HORIZON + 1)]
        fc = pd.DataFrame({"месяц": future, "прогноз": forecast,
                           "нижняя 95%": forecast - half, "верхняя 95%": forecast + half})

        print(ind.round(4).to_string())
        print()
        for key, value in summary.items():
            print(f"{key}: {round(float(value), 5)}")
        print("\nСравнение моделей\n", table.round(5).to_string())
        print(f"\nЛучшая модель: {best}\n", fc.round(4).to_string(index=False))

        x = np.arange(len(y))
        labels = list(series.index) + future
        plt.figure(figsize=(11, 4))
        plt.plot(x, y, "o-", label="фактические уровни")
        plt.plot(x[2:], series.rolling(3).mean().values[2:], label="скользящее среднее m=3")
        plt.plot(x, np.polyval(np.polyfit(x, y, 1), x), ls="--", label="линейный тренд")
        plt.xticks(x, series.index, rotation=60)
        plt.title(f"Средняя {TARGET} по месяцам")
        plt.legend()
        save("01_series.png")

        fig, axes = plt.subplots(2, 1, figsize=(11, 6))
        axes[0].bar(series.index, ind["абс. прирост цепной"].fillna(0))
        axes[0].set_title("Цепной абсолютный прирост")
        axes[1].plot(series.index, ind["темп роста базисный, %"], "o-")
        axes[1].set_title("Базисный темп роста, %")
        for ax in axes:
            ax.tick_params(axis="x", rotation=60, labelsize=7)
        save("02_dynamics.png")

        plt.figure(figsize=(9, 4))
        plt.barh(table.index, table["RMSE"])
        plt.gca().invert_yaxis()
        plt.title("RMSE прогноза на 1 месяц вперёд (меньше - лучше)")
        save("03_models.png")

        plt.figure(figsize=(11, 4))
        plt.plot(x, y, "o-", label="факт")
        plt.plot(x[TRAIN_START:], preds[best], "s--", label="проверка модели")
        fx = np.arange(len(y), len(y) + HORIZON)
        plt.errorbar(fx, forecast, yerr=half, fmt="o", color="red", capsize=4, label="прогноз")
        plt.xticks(np.arange(len(labels)), labels, rotation=60)
        plt.title(f"Прогноз: {best}")
        plt.legend()
        save("04_forecast.png")

        with pd.ExcelWriter("results_5.xlsx") as writer:
            ind.to_excel(writer, sheet_name="dynamics")
            pd.Series(summary, name="значение").to_excel(writer, sheet_name="summary")
            table.to_excel(writer, sheet_name="models")
            fc.to_excel(writer, sheet_name="forecast", index=False)
        print("\nГотово: results_5.xlsx и папка fig5")

    main()


# ======================================================================
# Оркестрация
# ======================================================================
STEPS = [
    ("Первичный анализ", step_primary),
    ("Оценка связей", step_relations),
    ("Контроль качества", step_quality),
    ("Динамический ряд", step_timeseries),
]
REQUIRED = {"review_date", "value_for_money", "rating", "sentiment_label", "review_text",
            "subscription_plan", "growth_stage", "recommend_to_others"}


def check_data(path):
    if not Path(path).exists():
        sys.exit(f"Файл не найден: {path}")
    missing = REQUIRED - set(pd.read_csv(path, nrows=5).columns)
    if missing:
        sys.exit(f"В файле нет столбцов: {sorted(missing)}")


def run_pipeline(path):
    check_data(path)
    log = []
    for title, step in STEPS:
        print(f"\n>>> {title}")
        start = time.time()
        try:
            step(path)
            status = "выполнен"
        except Exception as error:  # ошибка одного этапа не останавливает остальные
            status = f"ошибка: {error}"
        log.append({"этап": title, "статус": status, "время, с": round(time.time() - start, 1)})
    print("\n" + pd.DataFrame(log).to_string(index=False))


if __name__ == "__main__":
    run_pipeline(sys.argv[1] if len(sys.argv) > 1 else "generative_ai_ecosystem_intelligence_2026.csv")
