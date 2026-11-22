"""Step 3: charts for "Are there zero-dose children, and which indicators go with it?"

Run in your notebook AFTER zero_dose_step2.py:

    %run -i zero_dose_step3.py

Shows three charts (also saved as PNG files in a 'figures' folder) and makes `summary`,
a small table with the size and performance of each model.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import recall_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

for _name in ('m1', 'm2', 'or_1', 'or_2', 'imp_1', 'imp_2', 'BACKGROUND', 'PREGNANCY'):
    if _name not in globals():
        raise NameError(f"'{_name}' is not defined. Run %run -i zero_dose_step2.py first.")

os.makedirs('figures', exist_ok=True)
INK, GREY, ACCENT, LIGHT = '#222222', '#9a9a9a', '#1f6fb4', '#d9d9d9'
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#888888', 'axes.titleweight': 'bold', 'axes.titlesize': 11})


# ---------- model summary: size, AUC, recall ----------
def model_scores(df, outcome, predictors, name):
    reg_rows = df[[outcome, 'chweight', 'HH1'] + predictors].dropna()
    x = df[[outcome, 'HH1'] + predictors].dropna(subset=[outcome])
    X, y = x[predictors].astype(float), x[outcome].astype(int)
    train, test = next(GroupShuffleSplit(test_size=0.25, random_state=42).split(X, y, x['HH1']))
    model = HistGradientBoostingClassifier(categorical_features=[p in CATEGORICAL for p in predictors],
                                           class_weight='balanced', random_state=42)
    model.fit(X.iloc[train], y.iloc[train])
    prob = model.predict_proba(X.iloc[test])[:, 1]
    return {'model': name,
            'children (regression)': len(reg_rows), 'zero-dose (regression)': int(reg_rows[outcome].sum()),
            'children (ML)': len(x), 'ML test AUC': round(roc_auc_score(y.iloc[test], prob), 3),
            'ML test recall': round(recall_score(y.iloc[test], (prob >= 0.5).astype(int)), 3)}


summary = pd.DataFrame([
    model_scores(m1, 'zero_dose', BACKGROUND, 'Model 1: 12-35 months, background'),
    model_scores(m2, 'zero_dose', BACKGROUND + PREGNANCY, 'Model 2: 12-23 months, + pregnancy care'),
]).set_index('model')


# ---------- chart 1: zero-dose % by wealth and by division ----------
def weighted_pct(df, in_group, outcome='zero_dose', weight='chweight', cluster='HH1'):
    """Weighted % with a 95% CI that allows for clustering (whole sample kept for the variance)."""
    y = df[outcome].astype(float).values
    w = df[weight].values * np.asarray(in_group, dtype=float)
    pct = (w * y).sum() / w.sum()
    z = pd.Series(w * (y - pct) / w.sum()).groupby(df[cluster].values).sum()
    G = len(z)
    se = np.sqrt(G / (G - 1) * ((z - z.mean()) ** 2).sum())
    return 100 * pct, 100 * 1.96 * se, int(np.asarray(in_group).sum())


def breakdown(df, var):
    labels = value_labels(var)
    rows = []
    for code in sorted(df[var].dropna().unique()):
        pct, ci, n = weighted_pct(df, (df[var] == code).values)
        rows.append({'group': str(labels.get(code, code)).title(), 'pct': pct, 'ci': ci, 'n': n})
    return pd.DataFrame(rows)


overall, overall_ci, _ = weighted_pct(m1, np.ones(len(m1)))
by_wealth = breakdown(m1, 'windex5')
by_division = breakdown(m1, 'division').sort_values('pct')

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
for ax, tab, title in [(axes[0], by_wealth, 'By wealth quintile'), (axes[1], by_division, 'By division')]:
    yy = np.arange(len(tab))
    ax.barh(yy, tab['pct'], color=ACCENT, height=0.6)
    ax.errorbar(tab['pct'], yy, xerr=tab['ci'], fmt='none', ecolor=INK, elinewidth=1, capsize=3)
    for i, r in enumerate(tab.itertuples()):
        ax.text(r.pct + r.ci + 0.8, i, f"{r.pct:.1f}%", va='center', fontsize=9, color=INK)
    ax.axvline(overall, color=GREY, linestyle='--', linewidth=1)
    ax.set_yticks(yy, tab['group'])
    ax.set_title(title, loc='left')
    ax.set_xlabel('Zero-dose children (%)')
axes[1].text(overall, len(by_division) - 0.35, f" Sindh {overall:.1f}%", color=GREY, fontsize=9)
fig.suptitle(f"{overall:.1f}% of children aged 12-35 months in Sindh had no routine vaccine "
             f"(95% CI {overall - overall_ci:.1f}-{overall + overall_ci:.1f}%)", x=0.01, ha='left',
             fontweight='bold')
fig.text(0.01, -0.02, "Survey-weighted; bars show 95% confidence intervals. Source: Sindh MICS 2018-19.",
         fontsize=8, color=GREY)
fig.tight_layout()
fig.savefig('figures/1_zero_dose_by_wealth_division.png', dpi=200, bbox_inches='tight')
plt.show()


# ---------- chart 2: odds ratios (forest plot) ----------
def forest(ax, table, title):
    t = table.iloc[::-1].reset_index(drop=True)
    yy = np.arange(len(t))
    sig = (t['ci_low'] > 1) | (t['ci_high'] < 1)
    for i, r in t.iterrows():
        colour = ACCENT if sig[i] else GREY
        ax.plot([r.ci_low, r.ci_high], [i, i], color=colour, linewidth=1.4)
        ax.plot(r.odds_ratio, i, 'o', color=colour, markersize=5)
    ax.axvline(1, color=INK, linewidth=0.8)
    ax.set_xscale('log')
    lo = max(min(t['ci_low'].min(), 0.9) * 0.8, 0.02)
    hi = min(max(t['ci_high'].max(), 1.1) * 1.25, 50)
    ax.set_xlim(lo, hi)
    ticks = [v for v in [0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16] if lo <= v <= hi]
    ax.set_xticks(ticks, [f'{v:g}' for v in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(yy, t['indicator'], fontsize=8.5)
    ax.set_ylim(-0.7, len(t) - 0.3)
    ax.set_title(title, loc='left')
    ax.set_xlabel('Odds ratio (log scale): < 1 less likely, > 1 more likely to be zero-dose')


fig, axes = plt.subplots(1, 2, figsize=(14, 0.27 * max(len(or_1), len(or_2)) + 1.6))
forest(axes[0], or_1, 'Model 1: 12-35 months')
forest(axes[1], or_2, 'Model 2: 12-23 months, + pregnancy and delivery care')
fig.suptitle('Indicators associated with zero-dose children (blue = 95% CI does not cross 1)',
             x=0.01, ha='left', fontweight='bold')
fig.tight_layout()
fig.savefig('figures/2_odds_ratios.png', dpi=200, bbox_inches='tight')
plt.show()


# ---------- chart 3: ML importance ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
for ax, imp, title, row in [(axes[0], imp_1, 'Model 1: 12-35 months', summary.iloc[0]),
                            (axes[1], imp_2, 'Model 2: 12-23 months, + pregnancy care', summary.iloc[1])]:
    t = imp.iloc[::-1]
    ax.barh(t['indicator'], t['importance (AUC drop)'].clip(lower=0), color=ACCENT, height=0.6)
    ax.set_title(f"{title}  (test AUC {row['ML test AUC']:.2f})", loc='left')
    ax.set_xlabel('Drop in AUC when the indicator is shuffled')
    ax.tick_params(axis='y', labelsize=8.5)
fig.suptitle('Which indicators help most to predict zero-dose (gradient boosting)', x=0.01, ha='left',
             fontweight='bold')
fig.tight_layout()
fig.savefig('figures/3_ml_importance.png', dpi=200, bbox_inches='tight')
plt.show()

print("Charts saved in the 'figures' folder. Model summary:")
try:
    from IPython.display import display
    display(summary)
except ImportError:
    print(summary.to_string())