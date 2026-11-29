# Zaawansowana analityka biznesowa - Zadanie 1 (wersja A), zbior ka02
# Czesc 1: analiza struktury danych i brakow danych
# Czesc 2: ocena mechanizmu brakow danych + model ANCOVA przy zalozeniu MCAR
# Czesc 3: imputacja wielokrotna i model ANCOVA przy zalozeniu MAR
from pathlib import Path

# sciezka do danych
SCIEZKA = Path(__file__).resolve().parent
PLIK = SCIEZKA / "ka02.csv"
WYNIKI_ROOT = SCIEZKA / "wyniki"


import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.formula.api as smf
import statsmodels.api as sm
import sys
sys.path.insert(0, str(SCIEZKA))
import mi_engine as mi

WYNIKI_ROOT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 20)
pd.set_option("display.float_format", lambda v: f"{v:.4f}")
sns.set_theme(style="whitegrid")

kol_trt = {"TRT=1": "#1f77b4", "TRT=2": "#d62728"}
kol_m = {"obserwowane": "#2b8cbe", "brak": "#e34a33"}


def tytul(t):
    print("\n" + "=" * 70 + "\n" + t + "\n" + "=" * 70)


def zapisz(fig, nazwa):
    fig.savefig(WYNIKI / nazwa, dpi=150, bbox_inches="tight")
    plt.close(fig)


# wczytanie danych
df = pd.read_csv(PLIK)
kolumny = list(df.columns)
df["chg"] = df["y_t2"] - df["y_t1"]
df["m"] = df["y_t2"].isna().astype(int)          # wskaznik braku: 1 = brak y_t2
df["gr"] = "TRT=" + df["trt"].astype(str)
df["stan"] = np.where(df["m"] == 1, "brak", "obserwowane")
df["t1"] = (df["trt"] == 1).astype(int)          # 1 = czynnik, 0 = kontrola


# CZESC 1: analiza struktury danych i brakow danych
WYNIKI = WYNIKI_ROOT / "czesc1"
WYNIKI.mkdir(exist_ok=True)

tytul("1.1 Metadane")
print("Liczba obserwacji:", len(df), " liczba zmiennych:", len(kolumny))

meta = pd.DataFrame({
    "typ": df[kolumny].dtypes.astype(str),
    "rodzaj": ["ciagla", "ciagla", "skokowa", "skokowa", "ciagla"],
    "n": df[kolumny].notna().sum(),
    "braki": df[kolumny].isna().sum(),
    "proc_brakow": df[kolumny].isna().mean() * 100,
    "unikalne": df[kolumny].nunique(),
})
print(meta)
meta.to_csv(WYNIKI / "t01_metadane.csv")

ciagle = ["y_t1", "x1", "y_t2", "chg"]
kompl = df[df["m"] == 0]


# 2. jakosc danych 
tytul("1.2 Jakosc danych")
print("Duplikaty:", df.duplicated(subset=["y_t1", "x1", "trt", "x2", "y_t2"]).sum())
print("Wartosci trt:", sorted(df["trt"].unique().tolist()))
print("Wartosci x2:", sorted(df["x2"].unique().tolist()))

odst = []
for v in ciagle:
    s = df[v].dropna()
    z = (s - s.mean()) / s.std()
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    odst.append([v, (abs(z) > 3).sum(), ((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum(),
                 s.min(), s.max()])
odst = pd.DataFrame(odst, columns=["zmienna", "3_sigma", "reg_IQR", "min", "max"]).set_index("zmienna")
print(odst)
odst.to_csv(WYNIKI / "t02_odstajace.csv")


# 3. cechy ciagle 
def opis(s):
    s = s.dropna()
    sw = stats.shapiro(s)
    return pd.Series({"n": len(s), "srednia": s.mean(), "sd": s.std(), "min": s.min(),
                      "q1": s.quantile(.25), "mediana": s.median(), "q3": s.quantile(.75),
                      "max": s.max(), "skosnosc": s.skew(), "kurtoza": s.kurt(),
                      "SW_W": sw.statistic, "SW_p": sw.pvalue})


tytul("1.3 Cechy ciagle")
tab_c = pd.DataFrame({v: opis(df[v]) for v in ciagle}).T
print(tab_c)
tab_c.to_csv(WYNIKI / "t03_ciagle.csv")

tab_c_trt = pd.concat({g: pd.DataFrame({v: opis(d[v]) for v in ciagle}).T
                       for g, d in df.groupby("gr")})[["n", "srednia", "sd", "min", "mediana", "max"]]
print("\nW grupach:")
print(tab_c_trt)
tab_c_trt.to_csv(WYNIKI / "t04_ciagle_trt.csv")


# porownanie grup na starcie badania
tytul("1.3a Porownanie grup na poczatku badania")
g1, g2 = df[df.trt == 1], df[df.trt == 2]
por = []
for v in ["y_t1", "x1"]:
    t = stats.ttest_ind(g1[v], g2[v], equal_var=False)
    smd = (g1[v].mean() - g2[v].mean()) / np.sqrt((g1[v].var() + g2[v].var()) / 2)
    por.append([v, g1[v].mean(), g2[v].mean(), smd, t.pvalue])
p1, p2 = g1.x2.mean(), g2.x2.mean()
smd = (p1 - p2) / np.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / 2)
chi = stats.chi2_contingency(pd.crosstab(df.trt, df.x2))
por.append(["x2 (% =1)", p1 * 100, p2 * 100, smd, chi.pvalue])
por = pd.DataFrame(por, columns=["zmienna", "TRT=1", "TRT=2", "SMD", "p"]).set_index("zmienna")
print(por)
print("(t Welcha dla y_t1 i x1, chi-kwadrat dla x2; |SMD| > 0.1 = nierownowaga)")
por.to_csv(WYNIKI / "t05_porownanie_grup.csv")


# 4. cechy skokowe 
tytul("1.4 Cechy skokowe")
for v in ["trt", "x2"]:
    n = df[v].value_counts().sort_index()
    print(pd.DataFrame({"n": n, "%": n / len(df) * 100}), "\n")
kt = pd.crosstab(df.gr, df.x2, margins=True, margins_name="razem")
print(kt)
print("\n% w wierszach:")
print(pd.crosstab(df.gr, df.x2, normalize="index") * 100)
kt.to_csv(WYNIKI / "t06_trt_x2.csv")


# 5. wyniki badania
tytul("1.5 Wyniki badania (dane obserwowane)")
dl = df.melt(id_vars=["gr"], value_vars=["y_t1", "y_t2"], var_name="moment", value_name="y")
prof = dl.groupby(["gr", "moment"])["y"].agg(n="count", srednia="mean", sd="std").reset_index()
print(prof.to_string(index=False))
prof.to_csv(WYNIKI / "t07_profil.csv", index=False)

zm = kompl.groupby("gr")["chg"].agg(n="count", srednia="mean", sd="std", mediana="median")
zm["se"] = zm["sd"] / np.sqrt(zm["n"])
print("\nCHG w grupach:")
print(zm)
print("Roznica srednich CHG (TRT1 - TRT2):", round(zm.loc["TRT=1", "srednia"] - zm.loc["TRT=2", "srednia"], 4))
lev = stats.levene(kompl.loc[kompl.trt == 1, "chg"], kompl.loc[kompl.trt == 2, "chg"])
print(f"Test Levene'a (wariancje CHG): W={lev.statistic:.3f}, p={lev.pvalue:.3g}")
zm.to_csv(WYNIKI / "t08_chg.csv")

for g, d in kompl.groupby("gr"):
    print(f"\n{g} - kowariancja i korelacja (y_t1, y_t2):")
    print(d[["y_t1", "y_t2"]].cov())
    print(d[["y_t1", "y_t2"]].corr())
kor = df[ciagle].corr()
print("\nKorelacje cech ciaglych:")
print(kor)
kor.to_csv(WYNIKI / "t09_korelacje.csv")


# 6. braki danych
tytul("1.6 Braki danych")
wz = df[["y_t1", "x1", "trt", "x2", "y_t2"]].isna().astype(int).value_counts().rename("n").reset_index()
print("Wzorzec brakow (1 = brak):")
print(wz.to_string(index=False))
wz.to_csv(WYNIKI / "t10_wzorzec.csv", index=False)


def braki(kol):
    b = df.groupby(kol, observed=True)["m"].agg(n="count", braki="sum")
    b["proc"] = b["braki"] / b["n"] * 100
    return b


df["kw_y_t1"] = pd.qcut(df["y_t1"], 4, labels=["Q1", "Q2", "Q3", "Q4"])
b_trt, b_x2, b_trt_x2, b_kw = braki("gr"), braki("x2"), braki(["gr", "x2"]), braki("kw_y_t1")
for nazwa, b in [("trt", b_trt), ("x2", b_x2), ("trt_x2", b_trt_x2), ("kwartyl_y_t1", b_kw)]:
    print(f"\nBraki y_t2 wg {nazwa}:")
    print(b)
    b.to_csv(WYNIKI / f"t11_braki_{nazwa}.csv")

sr_m = df.groupby("stan")[["y_t1", "x1", "x2"]].agg(["mean", "std"])
print("\nCechy wyjsciowe: y_t2 obserwowane vs brak")
print(sr_m)
sr_m.to_csv(WYNIKI / "t12_cechy_wg_braku.csv")


# 7. wykresy


# histogramy
fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
for a, v in zip(ax, ciagle):
    s = df[v].dropna()
    a.hist(s, bins=30, density=True, color="#9ecae1", edgecolor="white")
    x = np.linspace(s.min(), s.max(), 200)
    a.plot(x, stats.norm.pdf(x, s.mean(), s.std()), color="#08519c", lw=2)
    a.set_title(f"{v} (n={len(s)})")
ax[0].set_ylabel("gestosc")
fig.suptitle("Rozklady cech ciaglych i dopasowany rozklad normalny")
fig.tight_layout()
zapisz(fig, "w01_histogramy.png")


# boxploty wg trt
fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
for a, v in zip(ax, ciagle):
    sns.boxplot(data=df, x="gr", y=v, hue="gr", palette=kol_trt, ax=a, legend=False)
    a.set_xlabel("")
    a.set_title(v)
fig.suptitle("Cechy ciagle w grupach TRT")
fig.tight_layout()
zapisz(fig, "w02_boxploty.png")


# cechy skokowe
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
df["trt"].value_counts().sort_index().plot.bar(ax=ax[0], color=list(kol_trt.values()))
ax[0].set_title("Liczebnosc grup TRT")
ax[0].tick_params(rotation=0)
(pd.crosstab(df.gr, df.x2, normalize="index") * 100).plot.bar(stacked=True, ax=ax[1],
                                                               color=["#bdbdbd", "#636363"])
ax[1].set_title("Struktura x2 w grupach [%]")
ax[1].set_xlabel("")
ax[1].tick_params(rotation=0)
ax[1].legend(title="x2")
fig.tight_layout()
zapisz(fig, "w03_skokowe.png")


# zmiany indywidualne i srednie w czasie
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for g, d in kompl.groupby("gr"):
    for _, r in d.sample(80, random_state=1).iterrows():
        ax[0].plot([1, 2], [r.y_t1, r.y_t2], color=kol_trt[g], alpha=0.25, lw=0.8)
ax[0].set_xticks([1, 2], ["t1", "t2"])
ax[0].set_ylabel("Y")
ax[0].set_title("Zmiany indywidualne (80 losowych jednostek w grupie)")
for g, d in prof.groupby("gr"):
    x = np.array([1, 2]) + (0.03 if g == "TRT=2" else -0.03)
    ax[1].errorbar(x, d["srednia"], yerr=1.96 * d["sd"] / np.sqrt(d["n"]), marker="o",
                   capsize=4, color=kol_trt[g], label=g, lw=2)
ax[1].set_xticks([1, 2], ["t1", "t2"])
ax[1].set_title("Srednie w czasie z 95% przedzialem ufnosci")
ax[1].legend()
fig.tight_layout()
zapisz(fig, "w04_zmiany_w_czasie.png")


# rozklad chg
fig, ax = plt.subplots(figsize=(8, 4))
for g, d in kompl.groupby("gr"):
    sns.kdeplot(d["chg"], ax=ax, color=kol_trt[g], fill=True, alpha=0.25,
                label=f"{g}: srednia={d.chg.mean():.2f}, sd={d.chg.std():.2f}")
ax.axvline(0, color="grey", ls="--", lw=1)
ax.set_title("Rozklad CHG = y_t2 - y_t1")
ax.legend()
zapisz(fig, "w05_chg.png")


# y_t1 vs y_t2
fig, ax = plt.subplots(figsize=(7, 4.5))
for g, d in kompl.groupby("gr"):
    sns.regplot(data=d, x="y_t1", y="y_t2", ax=ax, color=kol_trt[g], label=g,
                scatter_kws={"s": 10, "alpha": 0.5})
ax.set_title("Zaleznosc y_t2 od y_t1")
ax.legend()
zapisz(fig, "w06_y_t1_y_t2.png")


# procent brakow wg cech
fig, ax = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for a, (b, nazwa) in zip(ax, [(b_trt, "grupy TRT"), (b_x2, "x2"), (b_kw, "kwartyli y_t1")]):
    a.bar(b.index.astype(str), b["proc"], color="#e34a33")
    for i, p in enumerate(b["proc"]):
        a.text(i, p + 0.7, f"{p:.1f}%", ha="center", fontsize=9)
    a.axhline(df.m.mean() * 100, color="grey", ls="--", lw=1)
    a.set_title(f"% brakow y_t2 wg {nazwa}")
    a.set_ylim(0, 40)
ax[0].set_ylabel("% brakow")
fig.suptitle("Braki y_t2 (linia przerywana = 28.2% ogolem)")
fig.tight_layout()
zapisz(fig, "w07_braki_wg_cech.png")


# rozklady y_t1 i x1 wg braku
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for a, v in zip(ax, ["y_t1", "x1"]):
    sns.kdeplot(data=df, x=v, hue="stan", palette=kol_m, common_norm=False, fill=True,
                alpha=0.25, ax=a)
    a.set_title(f"{v}: y_t2 obserwowane vs brak")
fig.tight_layout()
zapisz(fig, "w08_rozklady_wg_braku.png")


# wykres jak na zajeciach (Lab26): braki chg zastapione wartoscia -8
df["chg8"] = df["chg"].fillna(-8)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
for s, d in df.groupby("stan"):
    ax[0].scatter(d.y_t1, d.chg8, s=10, alpha=0.6, color=kol_m[s], label=s)
for g, d in df.groupby("gr"):
    ax[1].scatter(d.y_t1, d.chg8, s=10, alpha=0.6, color=kol_trt[g], label=g)
ax[0].set_title("CHG vs y_t1 (kolor: y_t2 obserwowane / brak)")
ax[1].set_title("CHG vs y_t1 (kolor: grupa)")
ax[0].set_ylabel("CHG (brak = -8)")
for a in ax:
    a.set_xlabel("y_t1")
    a.legend()
fig.tight_layout()
zapisz(fig, "w09_chg_braki.png")


# macierz brakow
fig, ax = plt.subplots(figsize=(8, 3.5))
mm = df.sort_values(["trt", "m"])[["y_t1", "x1", "trt", "x2", "y_t2"]].isna().T.astype(int)
ax.imshow(mm, aspect="auto", interpolation="nearest",
          cmap=matplotlib.colors.ListedColormap(["#f0f0f0", "#e34a33"]))
ax.grid(False)
n1 = (df.trt == 1).sum()
ax.axvline(n1 - 0.5, color="black", lw=1.5)
ax.set_yticks(range(5), mm.index)
ax.set_xticks([n1 / 2, n1 + (len(df) - n1) / 2], ["TRT=1", "TRT=2"])
ax.set_title("Macierz brakow M (czerwony = brak)")
zapisz(fig, "w10_macierz_brakow.png")


# CZESC 2: ocena mechanizmu brakow danych + model ANCOVA przy zalozeniu MCAR
WYNIKI = WYNIKI_ROOT / "czesc2"
WYNIKI.mkdir(exist_ok=True)
tytul("2.1 Dane")
print("n =", len(df), " braki y_t2 =", df.m.sum(), f"({df.m.mean() * 100:.1f}%)")


# metoda I: roznice srednich
tytul("2.2 Metoda I - porownanie srednich cech ciaglych: y_t2 obserwowane vs brak")


def porownaj(d, v):
    a, b = d.loc[d.m == 0, v], d.loc[d.m == 1, v]
    ts = stats.ttest_ind(a, b)                    # Student (rowne wariancje)
    tw = stats.ttest_ind(a, b, equal_var=False)   # Welch
    mw = stats.mannwhitneyu(a, b)
    return [v, len(a), a.mean(), len(b), b.mean(), b.mean() - a.mean(),
            ts.pvalue, tw.pvalue, mw.pvalue]


kol = ["zmienna", "n_obs", "srednia_obs", "n_brak", "srednia_brak", "roznica",
       "p_Student", "p_Welch", "p_MannWhitney"]
t_srednie = pd.DataFrame([porownaj(df, v) for v in ["y_t1", "x1"]], columns=kol).set_index("zmienna")
print("Cala proba:")
print(t_srednie)

t_srednie_gr = pd.concat({g: pd.DataFrame([porownaj(d, v) for v in ["y_t1", "x1"]], columns=kol)
                         .set_index("zmienna") for g, d in df.groupby("gr")})
print("\nW grupach TRT (czy po uwzglednieniu TRT y_t1 i x1 nadal roznicuja braki):")
print(t_srednie_gr)
t_srednie.to_csv(WYNIKI / "t01_srednie_wg_braku.csv")
t_srednie_gr.to_csv(WYNIKI / "t02_srednie_wg_braku_trt.csv")


# metoda II: miary asocjacji
tytul("2.3 Metoda II - zaleznosc wskaznika braku od cech skokowych")


def chi2(d, v):
    tab = pd.crosstab(d[v], d.m)
    c = stats.chi2_contingency(tab, correction=False)
    v_cr = np.sqrt(c.statistic / tab.values.sum())     # V Cramera dla tablicy 2x2
    proc = d.groupby(v)["m"].mean() * 100
    return [v, *[round(p, 2) for p in proc.values], c.statistic, c.pvalue, v_cr]


t_chi = pd.DataFrame([chi2(df, "trt"), chi2(df, "x2")],
                     columns=["cecha", "%brak_kat1", "%brak_kat2", "chi2", "p", "V_Cramera"]).set_index("cecha")
print("Cala proba (kat1/kat2: trt = 1/2, x2 = 0/1):")
print(t_chi)
print("\nPelne tablice:")
print(pd.crosstab(df.gr, df.stan, margins=True))
print(pd.crosstab(df.x2, df.stan, margins=True))

t_chi_gr = pd.DataFrame([[g] + chi2(d, "x2")[1:] for g, d in df.groupby("gr")],
                        columns=["grupa", "%brak_x2=0", "%brak_x2=1", "chi2", "p", "V_Cramera"]).set_index("grupa")
print("\nx2 a braki w grupach TRT:")
print(t_chi_gr)
cmh = sm.stats.StratifiedTable([pd.crosstab(d.x2, d.m).values for _, d in df.groupby("gr")])
print(f"Test Cochrana-Mantela-Haenszela (x2 vs brak, warstwy TRT): "
      f"chi2={cmh.test_null_odds().statistic:.3f}, p={cmh.test_null_odds().pvalue:.4f}, "
      f"wspolny OR={cmh.oddsratio_pooled:.3f}")
t_chi.to_csv(WYNIKI / "t03_chi2.csv")
t_chi_gr.to_csv(WYNIKI / "t04_chi2_x2_w_grupach.csv")


# model logistyczny dla wskaznika braku
tytul("2.4 Regresja logistyczna: P(brak y_t2) ~ trt + y_t1 + x1 + x2")
logit = smf.logit("m ~ C(trt, Treatment(1)) + y_t1 + x1 + C(x2)", data=df).fit(disp=0)
print(logit.summary2().tables[1])
t_or = pd.DataFrame({"OR": np.exp(logit.params), "OR_dolny": np.exp(logit.conf_int()[0]),
                     "OR_gorny": np.exp(logit.conf_int()[1]), "p": logit.pvalues}).drop("Intercept")
t_or.index = ["trt = 2 (vs 1)", "x2 = 1 (vs 0)", "y_t1 (+1)", "x1 (+1)"]
print("\nIlorazy szans:")
print(t_or)
print(f"Test LR calego modelu: chi2={logit.llr:.3f}, df={logit.df_model:.0f}, p={logit.llr_pvalue:.4f}")
print(f"Pseudo R2 McFaddena: {logit.prsquared:.4f}")
pr = logit.predict(df)
auc = stats.mannwhitneyu(pr[df.m == 1], pr[df.m == 0]).statistic / (df.m.sum() * (df.m == 0).sum())
print(f"AUC: {auc:.3f}  (0.5 = brak zdolnosci przewidywania brakow)")
t_or.to_csv(WYNIKI / "t05_logit_OR.csv")


# czy y_t1, x1, x2 cokolwiek wnosza ponad trt
logit_trt = smf.logit("m ~ C(trt)", data=df).fit(disp=0)
lr = 2 * (logit.llf - logit_trt.llf)
p_lr = stats.chi2.sf(lr, 3)
print(f"\nTest LR: y_t1 + x1 + x2 ponad samo trt: chi2={lr:.3f}, df=3, p={p_lr:.4f}")

# czy zaleznosc od cech jest inna w grupach (interakcje z trt)
logit_int = smf.logit("m ~ C(trt) * (y_t1 + x1 + C(x2))", data=df).fit(disp=0)
lr_int = 2 * (logit_int.llf - logit.llf)
p_int = stats.chi2.sf(lr_int, 3)
print(f"Test LR interakcji z trt: chi2={lr_int:.3f}, df=3, p={p_int:.4f}")


# test Little'a (MCAR)
tytul("2.5 Test MCAR Little'a")
# wzorzec monotoniczny: y_t1, x1, trt, x2 kompletne, braki tylko w y_t2
# estymatory NW sredniej i kowariancji wg faktoryzacji dla wzorca monotonicznego
A = ["y_t1", "x1", "trt", "x2"]
XA = df[A].values
n = len(df)
mu_a = XA.mean(0)
s_aa = np.cov(XA, rowvar=False, bias=True)
k = df[df.m == 0]
X = np.column_stack([np.ones(len(k)), k[A].values])
b = np.linalg.lstsq(X, k.y_t2.values, rcond=None)[0]
s2 = np.mean((k.y_t2.values - X @ b) ** 2)
mu_y = b[0] + b[1:] @ mu_a
s_ya = b[1:] @ s_aa
s_yy = s2 + b[1:] @ s_aa @ b[1:]
mu = np.append(mu_a, mu_y)
sig = np.block([[s_aa, s_ya[:, None]], [s_ya[None, :], np.array([[s_yy]])]])

d2 = 0
# wzorzec 1: wszystkie zmienne obserwowane
w = df.loc[df.m == 0, A + ["y_t2"]].values
r = w.mean(0) - mu
d2 += len(w) * r @ np.linalg.solve(sig, r)
# wzorzec 2: y_t2 brak
w = df.loc[df.m == 1, A].values
r = w.mean(0) - mu_a
d2 += len(w) * r @ np.linalg.solve(s_aa, r)
df_little = 5 + 4 - 5
p_little = stats.chi2.sf(d2, df_little)
print(f"Statystyka d2 = {d2:.3f}, df = {df_little}, p = {p_little:.4f}")
print("H0: braki typu MCAR")
pd.DataFrame({"d2": [d2], "df": [df_little], "p": [p_little]}).to_csv(WYNIKI / "t06_test_Little.csv", index=False)


# model ANCOVA przy zalozeniu MCAR (analiza kompletnych obserwacji)
tytul("2.6 ANCOVA przy zalozeniu MCAR: chg = b0 + b1*TRT + b2*y_t1 (obserwacje kompletne)")
cc = df[df.m == 0].copy()
anc = smf.ols("chg ~ C(trt, Treatment(2)) + y_t1", data=cc).fit()
print(anc.summary())
t_par = pd.DataFrame({"ocena": anc.params, "blad_std": anc.bse, "t": anc.tvalues, "p": anc.pvalues,
                      "dolny_95": anc.conf_int()[0], "gorny_95": anc.conf_int()[1]})
t_par.index = ["wyraz wolny", "TRT = 1 (vs 2)", "y_t1"]
print(t_par)
t_par.to_csv(WYNIKI / "t07_ancova_mcar_parametry.csv")

print("\nTabela analizy wariancji (typ III):")
anc_c = smf.ols("chg ~ C(trt, Sum) + y_t1", data=cc).fit()
print(sm.stats.anova_lm(anc_c, typ=3))


# srednie skorygowane (LS-means) - przy sredniej y_t1, jak lsmeans w PROC MIXED
y1_sr = cc.y_t1.mean()
V = anc.cov_params().values
ls = []
for g, x in [("TRT=1", [1, 1, y1_sr]), ("TRT=2", [1, 0, y1_sr])]:
    x = np.array(x)
    est, se = x @ anc.params.values, np.sqrt(x @ V @ x)
    tk = stats.t.ppf(0.975, anc.df_resid)
    ls.append([g, est, se, est - tk * se, est + tk * se, 2 * stats.t.sf(abs(est / se), anc.df_resid)])
t_ls = pd.DataFrame(ls, columns=["grupa", "LSmean_chg", "blad_std", "dolny_95", "gorny_95", "p(=0)"]).set_index("grupa")
print(f"\nSrednie skorygowane CHG (przy y_t1 = {y1_sr:.3f}):")
print(t_ls)
roz = anc.params.iloc[1]
print(f"Roznica TRT1 - TRT2: {roz:.4f}, blad std {anc.bse.iloc[1]:.4f}, "
      f"95% CI [{anc.conf_int().iloc[1, 0]:.4f}; {anc.conf_int().iloc[1, 1]:.4f}], p = {anc.pvalues.iloc[1]:.4f}")
t_ls.to_csv(WYNIKI / "t08_lsmeans_mcar.csv")


# odporne bledy standardowe - wariancje chg roznia sie miedzy grupami
anc_hc = smf.ols("chg ~ C(trt, Treatment(2)) + y_t1", data=cc).fit(cov_type="HC3")
print(f"\nWrazliwosc: bledy odporne HC3 -> efekt TRT {anc_hc.params.iloc[1]:.4f}, "
      f"blad std {anc_hc.bse.iloc[1]:.4f}, p = {anc_hc.pvalues.iloc[1]:.4f}")
anc_full = smf.ols("chg ~ C(trt, Treatment(2)) + y_t1 + x1 + C(x2)", data=cc).fit()
print(f"Wrazliwosc: model z x1 i x2 -> efekt TRT {anc_full.params.iloc[1]:.4f}, "
      f"blad std {anc_full.bse.iloc[1]:.4f}, p = {anc_full.pvalues.iloc[1]:.4f}")
pd.DataFrame({
    "model": ["ANCOVA (MCAR)", "ANCOVA, bledy HC3", "ANCOVA + x1 + x2"],
    "efekt_TRT": [anc.params.iloc[1], anc_hc.params.iloc[1], anc_full.params.iloc[1]],
    "blad_std": [anc.bse.iloc[1], anc_hc.bse.iloc[1], anc_full.bse.iloc[1]],
    "p": [anc.pvalues.iloc[1], anc_hc.pvalues.iloc[1], anc_full.pvalues.iloc[1]],
}).to_csv(WYNIKI / "t09_wrazliwosc_mcar.csv", index=False)


# diagnostyka reszt
cc["reszty"] = anc.resid
cc["dopasowane"] = anc.fittedvalues
sw = stats.shapiro(cc.reszty)
bp = sm.stats.het_breuschpagan(anc.resid, anc.model.exog)
print(f"\nShapiro-Wilk dla reszt: W={sw.statistic:.4f}, p={sw.pvalue:.4f}")
print(f"Breusch-Pagan (heteroskedastycznosc): LM={bp[0]:.3f}, p={bp[1]:.4g}")
print("Odch. std reszt w grupach:")
print(cc.groupby("gr")["reszty"].std())


# wykresy
# srednie y_t1 i x1 wg braku w grupach
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for a, v in zip(ax, ["y_t1", "x1"]):
    sns.boxplot(data=df, x="gr", y=v, hue="stan", palette=kol_m, ax=a)
    a.set_xlabel("")
    a.set_title(f"{v} wg grupy i obecnosci y_t2")
fig.tight_layout()
zapisz(fig, "w01_cechy_wg_braku.png")


# odsetek brakow z przedzialami ufnosci
fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for a, v in zip(ax, ["gr", "x2"]):
    p = df.groupby(v)["m"].agg(["mean", "count"])
    se = np.sqrt(p["mean"] * (1 - p["mean"]) / p["count"])
    a.bar(p.index.astype(str), p["mean"] * 100, yerr=1.96 * se * 100, capsize=6,
          color="#e34a33", alpha=0.85)
    a.axhline(df.m.mean() * 100, color="grey", ls="--", lw=1)
    a.set_title(f"% brakow y_t2 wg {v} (95% CI)")
ax[0].set_ylabel("% brakow")
fig.tight_layout()
zapisz(fig, "w02_braki_ci.png")


# ilorazy szans z modelu logistycznego
fig, ax = plt.subplots(figsize=(7, 3.2))
y = np.arange(len(t_or))
ax.errorbar(t_or["OR"], y, xerr=[t_or["OR"] - t_or["OR_dolny"], t_or["OR_gorny"] - t_or["OR"]],
            fmt="o", color="#08519c", capsize=4)
ax.axvline(1, color="grey", ls="--")
ax.set_yticks(y, t_or.index)
ax.set_xscale("log")
ax.set_xticks([0.6, 0.8, 1, 1.5, 2, 2.5], ["0.6", "0.8", "1", "1.5", "2", "2.5"])
ax.minorticks_off()
ax.set_xlabel("iloraz szans braku y_t2 (skala log)")
ax.set_title("Model logistyczny dla wskaznika braku")
zapisz(fig, "w03_logit_OR.png")


# rozklad prawdopodobienstwa braku z modelu
df["p_brak"] = logit.predict(df)
fig, ax = plt.subplots(figsize=(8, 3.8))
sns.kdeplot(data=df, x="p_brak", hue="stan", palette=kol_m, common_norm=False, fill=True, alpha=0.3, ax=ax)
ax.set_title(f"Przewidywane P(brak) wg faktycznego stanu y_t2 (AUC = {auc:.3f})")
zapisz(fig, "w04_p_brak.png")


# srednie skorygowane
fig, ax = plt.subplots(figsize=(6, 4))
for i, (g, r) in enumerate(t_ls.iterrows()):
    ax.errorbar(i, r.LSmean_chg, yerr=r.LSmean_chg - r.dolny_95, fmt="o", ms=8, capsize=6,
                color=kol_trt[g])
ax.axhline(0, color="grey", ls="--", lw=1)
ax.set_xticks([0, 1], t_ls.index)
ax.set_xlim(-0.6, 1.6)
ax.set_ylabel("skorygowana srednia CHG")
ax.set_title("ANCOVA przy MCAR: LS-means z 95% CI")
zapisz(fig, "w05_lsmeans.png")


# diagnostyka reszt
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for g, d in cc.groupby("gr"):
    ax[0].scatter(d.dopasowane, d.reszty, s=10, alpha=0.5, color=kol_trt[g], label=g)
ax[0].axhline(0, color="grey", lw=1)
ax[0].set_xlabel("wartosci dopasowane")
ax[0].set_ylabel("reszty")
ax[0].legend()
ax[0].set_title("Reszty vs dopasowane")
sm.qqplot(cc.reszty, line="s", ax=ax[1], markersize=3)
ax[1].set_title("Wykres kwantylowy reszt")
fig.tight_layout()
zapisz(fig, "w06_reszty.png")


# CZESC 3: imputacja wielokrotna i model ANCOVA przy zalozeniu MAR
M = 500          # liczba imputacji
SEED = 2012      # ziarno

OUT_DIR = WYNIKI_ROOT / "czesc3"
OUT_DIR.mkdir(exist_ok=True)
pd.set_option("display.width", 200, "display.max_columns", 20,
              "display.float_format", lambda v: f"{v:,.4f}")

n, n_mis = len(df), int(df["y_t2"].isna().sum())

print("=" * 78)
print("3a | Imputacja wielokrotna (MAR) | zbior:", PLIK.name)
print("=" * 78)
print(f"n = {n}, braki y_t2 = {n_mis} ({n_mis / n:.1%}); "
      f"wzorzec monotoniczny: braki wylacznie w y_t2 -> {df.drop(columns=['y_t2', 'chg']).isna().sum().sum() == 0}")
print(df.groupby("trt")["y_t2"].apply(lambda s: s.isna().mean()).rename("odsetek brakow").to_string(), "\n")


# 1. Specyfikacja i oszacowanie modelu imputacyjnego
X, names = mi.design_matrix(df, mi.IMP_COVARS, mi.IMP_CLASS)
obs = df["y_t2"].notna().to_numpy()
fit = mi.fit_imputation_model(X[obs], df.loc[obs, "y_t2"].to_numpy())
se_b = np.sqrt(np.diag(fit["XtX_inv"]) * fit["sigma2_hat"])
imp_tab = pd.DataFrame({"beta_hat": fit["beta_hat"], "se": se_b,
                        "t": fit["beta_hat"] / se_b}, index=names)
print("MODEL IMPUTACYJNY:  y_t2 = a0 + a1*1{trt=1} + a2*y_t1 + a3*x1 + a4*1{x2=0} + e,  e~N(0,s2)")
print(f"r = {fit['r']} obserwacji kompletnych, k = {fit['p'] - 1}, "
      f"sigma2_hat = {fit['sigma2_hat']:.4f}, df = r-k-1 = {fit['dof']}")
print(imp_tab.to_string(), "\n")
imp_tab.to_csv(OUT_DIR / "model_imputacyjny.csv")


# 2. Imputacja i analiza z regulami Rubina
imps = mi.impute(df, m=M, seed=SEED)  # MAR: delta = 0
res_mar = mi.analyze(imps)
res_cc = mi.complete_case(df)

cols = ["estimate", "se", "ci_low", "ci_high", "df", "t", "p"]
print(f"ANCOVA chg = b0 + b1*TRT + b2*Y_T1 | MAR, m = {M}, seed = {SEED} (reguly Rubina)")
print(res_mar[cols].to_string(), "\n")
print("Diagnostyka MI: W, B, T, r, lambda, efektywnosc, df Rubina i df z poprawka dla malych prob")
print(res_mar[["within", "between", "total", "r", "lambda_", "efficiency",
               "df_rubin", "df"]].to_string(), "\n")
print("Dla porownania: ANCOVA na obserwacjach kompletnych (MCAR / CC)")
print(res_cc[cols].to_string(), "\n")

res_mar.to_csv(OUT_DIR / "ancova_mar_rubin.csv")
res_cc.to_csv(OUT_DIR / "ancova_cc.csv")


# Srednia zmiana w grupach i roznica
key = ["LSM trt=1", "LSM trt=2", "LSM diff 1-2"]
summary = pd.concat({"CC (MCAR)": res_cc.loc[key, ["estimate", "se", "p"]],
                     "MI (MAR)": res_mar.loc[key, ["estimate", "se", "p"]]}, axis=1)
print("PODSUMOWANIE: srednia zmiana CHG (LS-means) w grupach i roznica TRT=1 - TRT=2")
print(summary.to_string(), "\n")
summary.to_csv(OUT_DIR / "podsumowanie_cc_vs_mar.csv")


# Zbieznosci: granica MI przy m -> inf (imputacja wartoscia oczekiwana)
lim = mi.regression_imputation_limit(df)
mc_err = np.sqrt(res_mar.loc["trt=1", "between"] / M)
print(f"Kontrola: b1 MI = {res_mar.loc['trt=1', 'estimate']:.4f}, granica m->inf = "
      f"{lim['trt=1']:.4f}, |roznica| = {abs(res_mar.loc['trt=1', 'estimate'] - lim['trt=1']):.4f} "
      f"(blad Monte Carlo sqrt(B/m) = {mc_err:.4f})")


# 3. Wykres: rozklad oszacowan b1 z m imputacji (zmiennosc miedzyimputacyjna)
b1 = np.array([mi.ancova(d)["est"]["trt=1"] for d in imps])
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].hist(b1, bins=40, color="#4C72B0", alpha=.8)
ax[0].axvline(res_mar.loc["trt=1", "estimate"], color="k", lw=2, label="MI (srednia, Rubin)")
ax[0].axvline(res_cc.loc["trt=1", "estimate"], color="#C44E52", lw=2, ls="--", label="CC")
ax[0].set(title=f"Oszacowania b1 (TRT=1 vs 2) w {M} imputacjach",
          xlabel="b1", ylabel="liczba imputacji"); ax[0].legend()
run_mean = np.cumsum(b1) / np.arange(1, M + 1)
ax[1].plot(np.arange(1, M + 1), run_mean, color="#4C72B0")
ax[1].axhline(lim["trt=1"], color="k", ls=":", label="granica m→∞")
ax[1].set(title="Srednia krokowa b1 wzgledem liczby imputacji",
          xlabel="liczba imputacji m", ylabel="srednia b1"); ax[1].legend()
fig.tight_layout(); fig.savefig(OUT_DIR / "mi_b1_rozklad.png", dpi=130)
print("\nZapisano wyniki w:", OUT_DIR)


tytul("Koniec. Wyniki w folderze: " + str(WYNIKI_ROOT))

# CZESC 4: Analiza wrażliwości MNAR i wyznaczenie punktu krytycznego

# Ścieżki do plików
REF_FILE = WYNIKI_ROOT / "czesc3" / "ancova_mar_rubin.csv"
OUT_DIR = WYNIKI_ROOT / "czesc4"

# Folder na wyniki
OUT_DIR.mkdir(parents=True, exist_ok=True)

from scipy import optimize


# Parametry analizy MNAR i analizy wrażliwości
ALPHA = 0.05
DELTA_GRID = np.round(np.arange(0, -2.01, -0.1), 2)
DIFF = "LSM diff 1-2"
KOL = {1: "#08519c", 2: "#e6550d"}

pd.set_option("display.width", 170, "display.max_columns", 25,
              "display.float_format", lambda v: f"{v:,.4f}")
sns.set_theme(style="whitegrid")

# Funkcja zapisująca wykresy w folderze wynikowym i wyświetlająca je
def zapisz(fig, nazwa):
    fig.tight_layout()
    fig.savefig(OUT_DIR / nazwa, dpi=200, bbox_inches="tight")
    plt.show()

# Dane

# Podsumowanie liczby obserwacji i braków danych
n, n_mis = len(df), int(df["y_t2"].isna().sum())
print(f"n = {n}, braki y_t2 = {n_mis} ({n_mis / n:.1%})")

# Statystyki opisowe i odsetek braków w poszczególnych grupach
opis = df.groupby("trt").agg(n=("trt", "size"), braki=("y_t2", lambda s: int(s.isna().sum())),
                             sr_chg=("chg", "mean"), sd_chg=("chg", "std"))
opis["% braków"] = opis["braki"] / opis["n"] * 100
print(opis)

# Średnia i odchylenie standardowe zmiany w grupie TRT=1
SD_CHG1 = df.loc[df.trt == 1, "chg"].std()
SR_CHG1 = df.loc[df.trt == 1, "chg"].mean()


# Test poprawności

imps0 = mi.impute(df, m=M, seed=SEED, delta=0.0, delta_group=1)   # MAR
res0 = mi.analyze(imps0)
ref = pd.read_csv(REF_FILE, index_col="parametr")
kol = ["estimate", "se", "p"]
print(pd.concat({"moje (δ=0)": res0[kol], "część 3b": ref[kol]}, axis=1).loc[["trt=1", DIFF]])
zgodne = np.allclose(res0[kol].values, ref.loc[res0.index, kol].values, rtol=1e-8)
print("\nZgodność z częścią 3b:", "TAK" if zgodne else "NIE – sprawdź ziarno, m i wersję silnika")
assert zgodne


# Funkcja pomocnicza: analiza dla zadanego δ

def run_delta(delta, delta_group=1, m=M, seed=SEED):
    imps = mi.impute(df, m=m, seed=seed, delta=delta, delta_group=delta_group)
    r = mi.analyze(imps)
    d = r.loc[DIFF]
    return dict(delta=delta, estimate=d.estimate, se=d.se, ci_low=d.ci_low, ci_high=d.ci_high,
                df=d.df, t=d.t, p=d.p, gamma=d.gamma, lambda_=d.lambda_,
                lsm_trt1=r.loc["LSM trt=1", "estimate"], lsm_trt2=r.loc["LSM trt=2", "estimate"])


# Analiza tipping point dla różnych wartości delta, ocena istotności wyników i zapis rezultatów

tab_tp = pd.DataFrame([run_delta(d) for d in DELTA_GRID])
tab_tp["decyzja"] = np.where(tab_tp.p < ALPHA, "istotny", "nieistotny")
print(tab_tp[["delta", "estimate", "se", "ci_low", "ci_high", "p", "decyzja"]].to_string(index=False))
tab_tp.to_csv(OUT_DIR / "tipping_trt1.csv", index=False)

# Wyznaczenie granicy, przy której wynik analizy tipping point traci istotność statystyczną

nieist = tab_tp[tab_tp.p >= ALPHA]
d_hi = tab_tp.loc[tab_tp.p < ALPHA, "delta"].min()
d_lo = nieist["delta"].max() if len(nieist) else np.nan
print(f"Siatka: ostatnie istotne δ = {d_hi}, pierwsze nieistotne δ = {d_lo}")

# Wyznaczenie dokładnego punktu krytycznego delta, w którym wynik traci istotność statystyczną

f = lambda d: run_delta(d)["p"] - ALPHA
DELTA_KRYT = optimize.brentq(f, d_lo, tab_tp.loc[tab_tp.delta > d_lo, "delta"].min(), xtol=1e-5)
res_kryt = run_delta(DELTA_KRYT)
print(f"\nPUNKT KRYTYCZNY δ* = {DELTA_KRYT:.4f}")
print(f"przy δ*: efekt = {res_kryt['estimate']:.4f}, SE = {res_kryt['se']:.4f}, "
      f"95% CI [{res_kryt['ci_low']:.4f}; {res_kryt['ci_high']:.4f}], p = {res_kryt['p']:.4f}")

# Sprawdzenie liniowej zależności efektu od parametru delta i przybliżona weryfikacja punktu krytycznego

nach = np.polyfit(tab_tp.delta, tab_tp.estimate, 1)[0]
print(f"\nNachylenie d(efekt)/dδ = {nach:.4f}  (oczekiwane ≈ udział brakujących w TRT=1 = {85/380:.4f})")
print(f"Efekt przy MAR = {tab_tp.estimate.iloc[0]:.4f}  ->  δ* ≈ -(efekt − 1,96·SE)/nachylenie (grube sprawdzenie): "
      f"{-(tab_tp.estimate.iloc[0] - 1.96*tab_tp.se.iloc[0]) / nach:.3f}")


# Wykresy

fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
ax[0].fill_between(tab_tp.delta, tab_tp.ci_low, tab_tp.ci_high, color=KOL[1], alpha=0.2, label="95% CI")
ax[0].plot(tab_tp.delta, tab_tp.estimate, "o-", color=KOL[1], ms=4, label="efekt TRT1 − TRT2")
ax[0].axhline(0, color="grey", ls="--", lw=1)
ax[0].axvline(DELTA_KRYT, color="#cb181d", ls=":", lw=1.6, label=f"δ* = {DELTA_KRYT:.2f}")
ax[0].set_xlabel("δ (przesunięcie wartości imputowanych w TRT=1)")
ax[0].set_ylabel("różnica LS-means zmiany CHG")
ax[0].set_title("Oszacowanie efektu a δ")
ax[0].legend()

ax[1].plot(tab_tp.delta, tab_tp.p, "o-", color=KOL[1], ms=4)
ax[1].axhline(ALPHA, color="grey", ls="--", lw=1, label="α = 0,05")
ax[1].axvline(DELTA_KRYT, color="#cb181d", ls=":", lw=1.6, label=f"δ* = {DELTA_KRYT:.2f}")
ax[1].set_xlabel("δ (przesunięcie wartości imputowanych w TRT=1)")
ax[1].set_ylabel("p-value")
ax[1].set_title("p-value a δ")
ax[1].legend()
fig.suptitle("Tipping-point analysis (MNAR, δ tylko w TRT=1), m = 500", y=1.02)
zapisz(fig, "w_tipping_trt1.png")

imp_chg1 = np.mean([d.loc[(d.imp == 1) & (d.trt == 1), "chg"].mean() for d in imps0])   # MAR
chg_mnar = imp_chg1 + DELTA_KRYT
tab_pl = pd.Series({
    "δ*": DELTA_KRYT,
    "sd CHG, TRT=1 (obserwowane)": SD_CHG1,
    "|δ*| / sd CHG (TRT=1)": abs(DELTA_KRYT) / SD_CHG1,
    "obserwowana średnia CHG, TRT=1": SR_CHG1,
    "średnia CHG brakujących TRT=1, MAR": imp_chg1,
    "średnia CHG brakujących TRT=1, po δ*": chg_mnar,
    "średnia CHG, TRT=2 (obserwowane)": df.loc[df.trt == 2, "chg"].mean(),
}).to_frame("wartość")
print(tab_pl)
tab_pl.to_csv(OUT_DIR / "plausibility_delta.csv")


# Błąd Monte Carlo punktu krytycznego

def tipping(seed, lo=-0.2, hi=-1.5):
    g = lambda d: run_delta(d, seed=seed)["p"] - ALPHA
    return optimize.brentq(g, lo, hi, xtol=1e-4)

ziarna = [2012, 1, 2, 3, 4, 5, 6, 7]
dk = pd.Series({s: tipping(s) for s in ziarna}, name="δ*")
print(dk.to_frame())
print(f"\nśrednia δ* = {dk.mean():.3f}, sd = {dk.std():.3f}, zakres [{dk.min():.3f}; {dk.max():.3f}]")
dk.to_csv(OUT_DIR / "tipping_ziarna.csv")
podsum = pd.DataFrame({
    "scenariusz": ["MAR (δ=0)", "MNAR: punkt krytyczny, δ w TRT=1"],
    "δ": [0.0, DELTA_KRYT],
}).set_index("scenariusz")
podsum.to_csv(OUT_DIR / "podsumowanie_3c.csv")
