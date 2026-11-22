"""Step 2: which indicators are associated with zero-dose children?

Run in your notebook AFTER the zero-dose cell (it needs `data`, `meta` and `ch` with the
columns zero_dose and zero_dose_penta):

    %run -i zero_dose_step2.py

It makes:
    d         - one row per child: child + mother (through UF4) + household
    or_1      - odds ratios, model 1 (zero_dose, 12-35 months, background indicators)
    or_2      - odds ratios, model 2 (zero_dose, 12-23 months, + pregnancy and delivery care)
    imp_1, imp_2 - ML importance of each indicator for the same two models
"""
import re
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

for _name in ('data', 'meta', 'ch'):
    if _name not in globals():
        raise NameError(f"'{_name}' is not defined. Run the file-reading cell and the zero-dose cell first.")


# ---------- 1. Build one table: child + mother + household ----------
def value_labels(var):
    for f in ('ch', 'wm', 'hh'):
        if var in meta[f].variable_value_labels:
            return meta[f].variable_value_labels[var]
    return {}


def blank_dk(s, var):
    """Codes labelled DK / no response / missing / inconsistent become blank."""
    bad = [c for c, lab in value_labels(var).items()
           if re.search(r"\bDK\b|don.?t know|no response|missing|inconsistent", str(lab), re.I)]
    return s.where(~s.isin(bad))


print("Check these codes (used in the recodes below):")
for v in ['MT1', 'MN2', 'MN8', 'MN20']:
    print(f"  {v}: {value_labels(v)}")

wm = data['wm']
mother_cols = ['WAGE', 'MT1', 'MT2', 'MT3', 'MN2', 'MN5', 'MN8', 'MN20', 'MN19A', 'MN19B', 'MN19C', 'MN19D']
mother = wm.loc[wm['WM17'] == 1, ['HH1', 'HH2', 'LN'] + mother_cols].rename(columns={'LN': 'UF4'})
house = data['hh'][['HH1', 'HH2', 'HH48', 'HHSEX', 'helevel']]

d = (ch.merge(mother, on=['HH1', 'HH2', 'UF4'], how='left', validate='m:1')
       .merge(house, on=['HH1', 'HH2'], how='left', validate='m:1'))
for c in ['HL4', 'melevel', 'windex5', 'HH6', 'division', 'HHSEX', 'helevel', 'WAGE',
          'MT1', 'MT2', 'MT3', 'MN2', 'MN5', 'MN8', 'MN20']:
    d[c] = blank_dk(d[c], c)
print(f"\n{len(d):,} children; mother's interview found for {d['WAGE'].notna().sum():,}")

# simple yes/no indicators (1 = yes, 0 = no, blank = not known / not asked)
media = d[['MT1', 'MT2', 'MT3']]
d['media_weekly'] = (media >= 2).any(axis=1).astype(float)          # 2 = at least once a week, 3 = almost every day
d.loc[media.isna().all(axis=1), 'media_weekly'] = np.nan
d['anc_4plus'] = np.select([d['MN2'] == 2, d['MN5'].between(0, 3), d['MN5'].between(4, 90)], [0, 0, 1], np.nan)
d['tt_in_pregnancy'] = d['MN8'].map({1: 1.0, 2: 0.0})
d['facility_birth'] = np.select([d['MN20'].between(11, 12), d['MN20'].between(21, 39)], [0, 1], np.nan)
att = d[['MN19A', 'MN19B', 'MN19C', 'MN19D']]
d['skilled_birth'] = (att.notna() & (att.astype(str).apply(lambda s: s.str.strip()) != '')).any(axis=1).astype(float)
d.loc[d['MN20'].isna(), 'skilled_birth'] = np.nan                   # delivery questions not asked about this child

NAMES = {'HL4': "Child's sex", 'CAGE': "Child's age (months)", 'melevel': "Mother's education",
         'windex5': 'Wealth quintile', 'HH6': 'Area', 'division': 'Division', 'HH48': 'Household size',
         'HHSEX': 'Sex of household head', 'helevel': 'Education of household head', 'WAGE': "Mother's age",
         'media_weekly': 'Mother uses newspaper/radio/TV weekly', 'anc_4plus': '4+ antenatal visits',
         'tt_in_pregnancy': 'Tetanus toxoid in pregnancy', 'facility_birth': 'Born in a health facility',
         'skilled_birth': 'Skilled birth attendant'}
CATEGORICAL = ['HL4', 'melevel', 'windex5', 'HH6', 'division', 'HHSEX', 'helevel', 'WAGE']
BACKGROUND = ['HL4', 'CAGE', 'melevel', 'windex5', 'HH6', 'division', 'HH48', 'HHSEX', 'helevel',
              'WAGE', 'media_weekly']
PREGNANCY = ['anc_4plus', 'tt_in_pregnancy', 'facility_birth', 'skilled_birth']


# ---------- 2. Survey-weighted logistic regression (odds ratios) ----------
def svy_logit(df, outcome, predictors, weight='chweight', cluster='HH1'):
    """Weighted logistic regression; 95% CIs allow for clustering (children in the same cluster)."""
    x = df[[outcome, weight, cluster] + predictors].dropna()
    cats = [c for c in predictors if c in CATEGORICAL]
    X = pd.get_dummies(x[predictors], columns=cats, drop_first=True, dtype=float)
    X = X.loc[:, X.std() > 0]
    y = x[outcome].astype(float).values
    w = (x[weight] / x[weight].mean()).values
    lr = LogisticRegression(C=1e10, max_iter=10000, tol=1e-10)    # huge C = ordinary (unpenalised) logistic regression
    lr.fit(X, y, sample_weight=w)
    X.insert(0, 'const', 1.0)
    beta = np.r_[lr.intercept_, lr.coef_[0]]
    p = 1 / (1 + np.exp(-X.values @ beta))
    A_inv = np.linalg.inv((X.values * (w * p * (1 - p))[:, None]).T @ X.values)
    S = pd.DataFrame(X.values * (w * (y - p))[:, None]).groupby(x[cluster].values).sum().values
    G = len(S)
    B = G / (G - 1) * (S - S.mean(0)).T @ (S - S.mean(0))
    se = np.sqrt(np.diag(A_inv @ B @ A_inv))
    q = stats.t.ppf(0.975, G - 1)
    pval = 2 * stats.t.sf(np.abs(beta / se), G - 1)

    def readable(term):
        if term == 'const':
            return 'Intercept'
        if term in NAMES:
            return NAMES[term]
        var, code = term.rsplit('_', 1)
        code = float(code)
        return f"{NAMES.get(var, var)}: {value_labels(var).get(code, code)}"

    out = pd.DataFrame({'indicator': [readable(t) for t in X.columns], 'odds_ratio': np.exp(beta),
                        'ci_low': np.exp(beta - q * se), 'ci_high': np.exp(beta + q * se), 'p_value': pval})
    out = out[X.columns != 'const'].round(3).reset_index(drop=True)
    print(f"  {len(x):,} children, {int(y.sum()):,} zero-dose, {G} clusters "
          f"(reference = lowest code of each category)")
    return out


# ---------- 3. ML: gradient boosting + permutation importance ----------
def ml_importance(df, outcome, predictors, cluster='HH1'):
    """Which indicators help most to predict zero-dose (test set = 25% of clusters)."""
    x = df[[outcome, cluster] + predictors].dropna(subset=[outcome])
    X, y = x[predictors].astype(float), x[outcome].astype(int)
    train, test = next(GroupShuffleSplit(test_size=0.25, random_state=42).split(X, y, x[cluster]))
    model = HistGradientBoostingClassifier(categorical_features=[p in CATEGORICAL for p in predictors],
                                           class_weight='balanced', random_state=42)
    model.fit(X.iloc[train], y.iloc[train])
    prob = model.predict_proba(X.iloc[test])[:, 1]
    print(f"  test set: {len(test):,} children | AUC = {roc_auc_score(y.iloc[test], prob):.3f} | "
          f"recall = {recall_score(y.iloc[test], (prob >= 0.5).astype(int)):.3f}")
    pi = permutation_importance(model, X.iloc[test], y.iloc[test], scoring='roc_auc',
                                n_repeats=10, random_state=42)
    return (pd.DataFrame({'indicator': [NAMES.get(p, p) for p in predictors],
                          'importance (AUC drop)': pi.importances_mean})
              .sort_values('importance (AUC drop)', ascending=False).round(4).reset_index(drop=True))


m1 = d[d['CAGE'].between(12, 35)]
m2 = d[d['CAGE'].between(12, 23)]

print("\nMODEL 1 - zero-dose (no routine vaccine), 12-35 months, background indicators")
or_1 = svy_logit(m1, 'zero_dose', BACKGROUND)
imp_1 = ml_importance(m1, 'zero_dose', BACKGROUND)

print("\nMODEL 2 - zero-dose, 12-23 months, + pregnancy and delivery care")
or_2 = svy_logit(m2, 'zero_dose', BACKGROUND + PREGNANCY)
imp_2 = ml_importance(m2, 'zero_dose', BACKGROUND + PREGNANCY)

print("\nDone. Show the results with:  or_1, imp_1, or_2, imp_2")