"""Zero-dose pipeline for MICS6 surveys: outcome, models, charts, and a two-country comparison.

Run in your notebook after loading each survey with pyreadstat (data/meta dicts of DataFrames
and metadata, keyed 'ch', 'wm', 'hh', ...):

    %run -i zero_dose_pipeline.py
    sindh = run_country('Sindh', data, meta)
    nepal = run_country('Nepal', data_np, meta_np)
    comparison = compare(sindh, nepal)
    comparison_penta = compare(sindh, nepal, outcome='zero_dose_penta')

Then open the app (Step 1) with:  %run -i zero_dose_app.py

A new country = a new entry in SETTINGS. Nothing else in the file is country-specific.
"""
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import NullFormatter
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
import warnings
warnings.filterwarnings('ignore', message='.*sklearn.utils.parallel.delayed.*')   # harmless, floods the output

try:
    from IPython.display import display
except ImportError:
    display = print

# =============================================================================
# 1. Country settings - the only part that differs between surveys
# =============================================================================
SETTINGS = {
    'Sindh': {
        'survey': 'Sindh MICS 2018-19',
        'card_vaccines': ['B', 'P0', 'P1', 'P2', 'P3', 'I', 'PENTA1', 'PENTA2', 'PENTA3',
                          'PCV1', 'PCV2', 'PCV3', 'M1', 'M2'],
        'recall_vaccines': ['IM14', 'IM20', 'IM22', 'IM26'],          # BCG, Penta, PCV, Measles
        'region': 'division', 'region_name': 'division',
        'mother_education': ('ch', 'melevel'),
        'head_education': 'helevel',
        'skilled_attendants': ['MN19A', 'MN19B', 'MN19C', 'MN19D'],   # doctor, nurse/midwife, LHV, CMW
    },
    'Punjab': {
        'survey': 'Punjab MICS 2017-18',
        'card_vaccines': ['B', 'P0', 'P1', 'P2', 'P3', 'I', 'PENTA1', 'PENTA2', 'PENTA3', 'PCV1', 'PCV2', 'PCV3',
                          'M1', 'M2'],
        'recall_vaccines': ['IM14', 'IM20', 'IM22', 'IM26'],          # BCG, Penta, PCV, measles (no rotavirus)
        'region': 'division', 'region_name': 'division',
        'mother_education': ('ch', 'melevel'),
        'head_education': 'helevel',
        'skilled_attendants': ['MN19A', 'MN19B', 'MN19C', 'MN19D'],  # doctor, nurse/midwife, LHV, CMW
    },
    'Nepal': {
        'survey': 'Nepal MICS 2019',
        'card_vaccines': ['B', 'P1', 'P2', 'P3', 'FIPV1', 'FIPV2', 'PENTA1', 'PENTA2', 'PENTA3',
                          'PCV1', 'PCV2', 'PCV3', 'R1', 'R2', 'M1', 'M2', 'JE'],
        'recall_vaccines': ['IM14', 'IM20', 'IM22', 'IM24', 'IM26'],  # BCG, Penta, PCV, Rotavirus, MR
        'region': 'HH7', 'region_name': 'province',
        'mother_education': ('wm', 'welevel1'),                       # Nepal's name for the women's education variable
        'head_education': None,                                       # found by its label in the household file
        'skilled_attendants': ['MN19A', 'MN19B', 'MN19C'],            # doctor, staff nurse, ANM
    },
    'Zimbabwe': {
        'survey': 'Zimbabwe MICS 2019',
        'card_vaccines': ['B', 'P1', 'P2', 'P3', 'PENTA1', 'PENTA2', 'PENTA3', 'PCV1', 'PCV2', 'PCV3',
                          'R1', 'R2', 'M1', 'M2', 'DTP1', 'OPV1'],
        'recall_vaccines': ['IM14', 'IM20', 'IM22', 'IM24', 'IM26'],  # BCG, Penta, PCV, Rotavirus, MR
        'region': 'HH7', 'region_name': 'province',
        'mother_education': ('wm', 'welevel'),                        # ch.melevel has a "No information" code
        'head_education': 'helevel',
        'skilled_attendants': ['MN19A', 'MN19B'],                     # doctor, nurse/midwife
        'facility_codes': list(range(21, 50)) + [76],                 # public 2x, private 3x, mission 4x
    },
    'Afghanistan': {
        'survey': 'Afghanistan MICS 2022-23',
        'card_vaccines': ['B', 'H0', 'P0', 'P1', 'P2', 'P3', 'P4', 'I1', 'I2', 'PENTA1', 'PENTA2', 'PENTA3',
                          'PCV1', 'PCV2', 'PCV3', 'R1', 'R2', 'M1', 'M2'],
        'recall_vaccines': ['IM14', 'IM20', 'IM22', 'IM24', 'IM26'],  # BCG, Penta, PCV, Rotavirus, Measles
        'region': 'HH7', 'region_name': 'region',
        'region_groups': {                                            # 34 provinces -> 8 regions (HH7 codes)
            'Central': [1, 2, 3, 4, 5, 8], 'East': [6, 7, 15, 16], 'North-East': [9, 17, 18, 19],
            'North': [20, 21, 22, 28, 29], 'West': [31, 32, 33], 'West-Central': [10, 23, 24],
            'South-East': [11, 12, 13, 14], 'South-West': [25, 26, 27, 30, 34]},
        'mother_education': ('ch', 'melevel'),
        'head_education': 'helevel',
        'skilled_attendants': ['MN19A', 'MN19B'],                     # doctor, nurse/midwife
    },
}
FACILITY_CODES = list(range(21, 40)) + [76]                           # default: public and private facilities

# Same rules for every country
GIVEN_DAY = list(range(1, 33)) + [44, 66, 98]     # a date (Nepali months have up to 32 days), marked on card, mother reported, day unknown
MAIN_AGES, PENTA_AGES = (12, 35), (12, 23)        # months
DK_WORDS = r"\bDK\b|don.?t know|no response|missing|inconsistent"
CATEGORICAL = ['HL4', 'mother_edu', 'windex5', 'HH6', 'region', 'HHSEX', 'head_edu', 'WAGE']
BACKGROUND = ['HL4', 'CAGE', 'mother_edu', 'windex5', 'HH6', 'region', 'HH48', 'HHSEX', 'head_edu',
              'WAGE', 'media_weekly']
PREGNANCY = ['anc_4plus', 'tt_in_pregnancy', 'facility_birth', 'skilled_birth']
HARMONISED = ['windex5', 'mother_any_edu', 'media_weekly', 'rural', 'female_child', 'CAGE', 'HH48',
              'female_head']
NAMES = {'HL4': "Child's sex", 'CAGE': "Child's age (months)", 'mother_edu': "Mother's education",
         'windex5': 'Wealth quintile', 'HH6': 'Area', 'region': 'Region', 'HH48': 'Household size',
         'HHSEX': 'Sex of household head', 'head_edu': 'Education of household head', 'WAGE': "Mother's age",
         'media_weekly': 'Mother uses newspaper/radio/TV weekly', 'anc_4plus': '4+ antenatal visits',
         'tt_in_pregnancy': 'Tetanus toxoid in pregnancy', 'facility_birth': 'Born in a health facility',
         'skilled_birth': 'Skilled birth attendant', 'mother_any_edu': 'Mother has any education',
         'rural': 'Rural area', 'female_child': 'Child is a girl', 'female_head': 'Female household head'}
INK, GREY, BLUE, ORANGE = '#222222', '#9a9a9a', '#1f6fb4', '#d9781f'
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#888888', 'axes.titleweight': 'bold', 'axes.titlesize': 11})


# =============================================================================
# 2. Helpers
# =============================================================================
def _labels(meta, var):
    for f in ('ch', 'wm', 'hh'):
        if f in meta and var in meta[f].variable_value_labels:
            return meta[f].variable_value_labels[var]
    return {}


def _blank_dk(s, var, meta):
    bad = [c for c, lab in _labels(meta, var).items() if re.search(DK_WORDS, str(lab), re.I)]
    return s.where(~s.isin(bad))


def _flag(s, var, meta, pattern):
    """1 if the code's label matches pattern, 0 for other labelled codes, blank stays blank."""
    yes = [c for c, lab in _labels(meta, var).items() if re.search(pattern, str(lab), re.I)]
    return s.isin(yes).astype(float).where(s.notna())


def _find_by_label(meta, file, pattern):
    for var, lab in meta[file].column_names_to_labels.items():
        if lab and re.search(pattern, lab, re.I):
            return var
    return None


def _cluster_se_logit(X, y, w, clusters):
    """Weighted logistic regression with cluster-robust (design-based) standard errors."""
    lr = LogisticRegression(C=1e10, max_iter=10000, tol=1e-10).fit(X, y, sample_weight=w)
    beta = np.r_[lr.intercept_, lr.coef_[0]]
    Xc = np.column_stack([np.ones(len(X)), X.values])
    p = 1 / (1 + np.exp(-Xc @ beta))
    A_inv = np.linalg.inv((Xc * (w * p * (1 - p))[:, None]).T @ Xc)
    S = pd.DataFrame(Xc * (w * (y - p))[:, None]).groupby(clusters).sum().values
    G = len(S)
    B = G / (G - 1) * (S - S.mean(0)).T @ (S - S.mean(0))
    return beta, np.sqrt(np.diag(A_inv @ B @ A_inv)), G


def _weighted_pct(df, in_group, outcome='zero_dose'):
    y = df[outcome].astype(float).values
    w = df['chweight'].values * np.asarray(in_group, dtype=float)
    pct = (w * y).sum() / w.sum()
    z = pd.Series(w * (y - pct) / w.sum()).groupby(df['HH1'].values).sum()
    G = len(z)
    se = np.sqrt(G / (G - 1) * ((z - z.mean()) ** 2).sum())
    return 100 * pct, 100 * 1.96 * se, int(np.asarray(in_group).sum())


# =============================================================================
# 3. Outcome and analysis table
# =============================================================================
def make_outcome(data, S):
    ch = data['ch']
    ch = ch[ch['chweight'] > 0].copy()                          # completed interviews

    def on_card(v):
        col = f'IM6{v}D'
        return ch[col].isin(GIVEN_DAY) if col in ch.columns else pd.Series(False, index=ch.index)

    missing = [v for v in S['card_vaccines'] if f'IM6{v}D' not in ch.columns]
    missing += [v for v in S['recall_vaccines'] if v not in ch.columns]
    if missing:
        print("  Note - vaccine variables not found, left out:", missing)
    any_card = pd.concat([on_card(v) for v in S['card_vaccines']], axis=1).any(axis=1)
    recall = [v for v in S['recall_vaccines'] if v in ch.columns]
    any_recall = (ch[recall] == 1).any(axis=1)
    ch['zero_dose'] = (~any_card & ~any_recall).astype(int)
    ch['zero_dose_penta'] = (~on_card('PENTA1') & ~(ch['IM20'] == 1)).astype(int)
    return ch


def build_table(data, meta, ch, S):
    wm, hh = data['wm'], data['hh']
    keys = ['HH1', 'HH2']
    edu_file, edu_var = S['mother_education']
    head_edu = S['head_education'] or _find_by_label(meta, 'hh', r"education.*head|head.*education")

    mcols = ['WAGE', 'MT1', 'MT2', 'MT3', 'MN2', 'MN5', 'MN8', 'MN20'] + S['skilled_attendants']
    if edu_file == 'wm':
        mcols.append(edu_var)
    mcols = [c for c in mcols if c in wm.columns and c not in ch.columns]
    mother = wm.loc[wm['WM17'] == 1, keys + ['LN'] + mcols].rename(columns={'LN': 'UF4'})
    hcols = [c for c in ['HH48', 'HHSEX', head_edu] if c and c in hh.columns and c not in ch.columns]
    d = (ch.merge(mother, on=keys + ['UF4'], how='left', validate='m:1')
           .merge(hh[keys + hcols], on=keys, how='left', validate='m:1'))

    sources = {'mother_edu': edu_var, 'head_edu': head_edu, 'region': S['region']}
    for new, old in sources.items():
        d[new] = d[old] if old and old in d.columns else np.nan
        if old and old not in d.columns:
            print(f"  Note - {old} not found, '{NAMES[new]}' left out")
    groups = S.get('region_groups')
    if groups:                                     # e.g. Afghanistan: provinces grouped into regions
        to_group = {code: i for i, codes in enumerate(groups.values(), 1) for code in codes}
        d['region'] = d[S['region']].map(to_group)
        meta['ch'].variable_value_labels['region_group'] = {float(i): g for i, g in enumerate(groups, 1)}
        sources['region'] = 'region_group'
    for c in ['HL4', 'windex5', 'HH6', 'HHSEX', 'WAGE', 'MT1', 'MT2', 'MT3', 'MN2', 'MN5', 'MN8',
              'mother_edu', 'head_edu', 'region']:
        if c in d.columns:
            d[c] = _blank_dk(d[c], sources.get(c, c), meta)

    media = d[[c for c in ['MT1', 'MT2', 'MT3'] if c in d.columns]]
    d['media_weekly'] = (media >= 2).any(axis=1).astype(float).where(media.notna().any(axis=1))
    d['anc_4plus'] = np.select([d['MN2'] == 2, d['MN5'].between(0, 3), d['MN5'].between(4, 90)], [0, 0, 1], np.nan)
    d['tt_in_pregnancy'] = d['MN8'].map({1: 1.0, 2: 0.0})
    d['facility_birth'] = np.select([d['MN20'].isin([11, 12]), d['MN20'].isin(S.get('facility_codes', FACILITY_CODES))],
                                    [0, 1], np.nan)
    att = d[[c for c in S['skilled_attendants'] if c in d.columns]]
    d['skilled_birth'] = (att.notna() & (att.astype(str).apply(lambda s: s.str.strip()) != '')).any(axis=1)
    d['skilled_birth'] = d['skilled_birth'].astype(float).where(d['MN20'].notna())

    # harmonised yes/no indicators, defined the same way in every country
    d['rural'] = _flag(d['HH6'], 'HH6', meta, r'rural')
    d['female_child'] = _flag(d['HL4'], 'HL4', meta, r'female')
    d['female_head'] = _flag(d['HHSEX'], 'HHSEX', meta, r'female')
    d['mother_any_edu'] = 1 - _flag(d['mother_edu'], edu_var, meta, r'none|no education|pre.?primary')
    return d, sources


# =============================================================================
# 4. Models
# =============================================================================
def svy_logit(df, outcome, predictors, meta, sources, categorical=CATEGORICAL):
    x = df[[outcome, 'chweight', 'HH1'] + predictors].dropna()
    cats = [c for c in predictors if c in categorical]
    X = pd.get_dummies(x[predictors], columns=cats, drop_first=True, dtype=float)
    X = X.loc[:, X.std() > 0]
    y = x[outcome].astype(float).values
    w = (x['chweight'] / x['chweight'].mean()).values
    beta, se, G = _cluster_se_logit(X, y, w, x['HH1'].values)
    q = stats.t.ppf(0.975, G - 1)

    def readable(term):
        if term in NAMES:
            return NAMES[term]
        var, code = term.rsplit('_', 1)
        lab = _labels(meta, sources.get(var, var)).get(float(code), code)
        return f"{NAMES.get(var, var)}: {str(lab).title()}"

    events = [int(y[X[c].values == 1].sum()) if set(X[c].unique()) <= {0, 1} else None for c in X.columns]
    out = pd.DataFrame({'indicator': [readable(t) for t in X.columns], 'term': X.columns,
                        'odds_ratio': np.exp(beta[1:]), 'ci_low': np.exp(beta[1:] - q * se[1:]),
                        'ci_high': np.exp(beta[1:] + q * se[1:]),
                        'p_value': 2 * stats.t.sf(np.abs(beta[1:] / se[1:]), G - 1)}).round(3)
    out['note'] = ['fewer than 10 zero-dose cases' if e is not None and e < 10 else '' for e in events]
    out.attrs.update(n=len(x), events=int(y.sum()), clusters=G, parameters=X.shape[1])
    return out


def ml_model(df, outcome, predictors, categorical=CATEGORICAL, importance=True):
    x = df[[outcome, 'HH1'] + predictors].dropna(subset=[outcome])
    X, y = x[predictors].astype(float), x[outcome].astype(int)
    train, test = next(GroupShuffleSplit(test_size=0.25, random_state=42).split(X, y, x['HH1']))
    model = HistGradientBoostingClassifier(categorical_features=[p in categorical for p in predictors],
                                           class_weight='balanced', random_state=42)
    model.fit(X.iloc[train], y.iloc[train])
    prob = model.predict_proba(X.iloc[test])[:, 1]
    result = {'children': len(x), 'zero-dose': int(y.sum()),
              'AUC': roc_auc_score(y.iloc[test], prob),
              'recall': recall_score(y.iloc[test], (prob >= 0.5).astype(int))}
    if importance:
        pi = permutation_importance(model, X.iloc[test], y.iloc[test], scoring='roc_auc',
                                    n_repeats=10, random_state=42)
        result['importance'] = (pd.DataFrame({'indicator': [NAMES.get(p, p) for p in predictors],
                                              'importance (AUC drop)': pi.importances_mean})
                                .sort_values('importance (AUC drop)', ascending=False).round(4)
                                .reset_index(drop=True))
    return result


# =============================================================================
# 5. Charts
# =============================================================================
def _forest(ax, table, title, colour=BLUE):
    t = table.iloc[::-1].reset_index(drop=True)
    sig = (t['ci_low'] > 1) | (t['ci_high'] < 1)
    for i, r in t.iterrows():
        c = colour if sig[i] else GREY
        ax.plot([r.ci_low, r.ci_high], [i, i], color=c, linewidth=1.4)
        ax.plot(r.odds_ratio, i, 'o', color=c, markersize=5)
    _log_axis(ax, t['ci_low'].min(), t['ci_high'].max())
    ax.set_yticks(range(len(t)), t['indicator'], fontsize=8.5)
    ax.set_ylim(-0.7, len(t) - 0.3)
    ax.set_title(title, loc='left')


def _log_axis(ax, low, high):
    ax.axvline(1, color=INK, linewidth=0.8)
    ax.set_xscale('log')
    lo, hi = max(min(low, 0.9) * 0.8, 0.02), min(max(high, 1.1) * 1.25, 50)
    ax.set_xlim(lo, hi)
    ticks = [v for v in [0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16] if lo <= v <= hi]
    ax.set_xticks(ticks, [f'{v:g}' for v in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel('Odds ratio (log scale): < 1 less likely, > 1 more likely to be zero-dose')


RISK, PROTECT, CAP = '#c8553d', BLUE, 300          # colours for direction; bars longer than +300% are cut


def _direction(ax, table, title):
    """Diverging bars: % change in the odds of zero-dose. Right/red = raises, left/blue = lowers."""
    t = table.dropna(subset=['odds_ratio']).copy()
    t['change'] = (t['odds_ratio'] - 1) * 100
    t = t.sort_values('change').reset_index(drop=True)          # most protective at the bottom
    sig = (t['ci_low'] > 1) | (t['ci_high'] < 1)
    yy = np.arange(len(t))
    for i, r in t.iterrows():
        colour = RISK if r.change > 0 else PROTECT
        ax.barh(i, min(r.change, CAP), color=colour, alpha=1 if sig[i] else 0.3, height=0.65)
        v = round(r.change)
        label = ("0%" if v == 0 else f"{v:+d}%") + (" >" if r.change > CAP else "")
        ax.text(min(r.change, CAP) + (4 if r.change >= 0 else -4), i, label, va='center', fontsize=8,
                ha='left' if r.change >= 0 else 'right', color=INK if sig[i] else GREY)
    ax.axvline(0, color=INK, linewidth=0.8)
    lo, hi = min(t['change'].min(), -10), min(max(t['change'].max(), 10), CAP)
    pad = 0.18 * (hi - lo)                                       # room for the % labels
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_yticks(yy, t['indicator'], fontsize=8.5)
    ax.set_ylim(-0.7, len(t) - 0.3)
    ax.set_title(title, loc='left', pad=18)
    ax.set_xlabel('Change in the odds of being zero-dose (%)')
    ax.text(0.0, 1.005, '\u2190 lowers the odds (protective)', transform=ax.transAxes, fontsize=8.5, color=PROTECT)
    ax.text(1.0, 1.005, 'raises the odds (risk) \u2192', transform=ax.transAxes, fontsize=8.5, color=RISK, ha='right')


CORR_VARS = ['windex5', 'mother_edu', 'head_edu', 'media_weekly', 'rural', 'female_child', 'female_head',
             'CAGE', 'HH48', 'WAGE'] + PREGNANCY
CORR_NAMES = {'zero_dose': 'ZERO-DOSE (no routine vaccine)', 'windex5': 'Wealth (poorest to richest)',
              'mother_edu': "Mother's education (level)", 'head_edu': "Head's education (level)",
              'WAGE': "Mother's age", 'CAGE': "Child's age (months)", 'HH48': 'Household size'}


def _weighted_corr(df, cols):
    """Survey-weighted correlation for each pair of columns (pairs with data in both)."""
    w = df['chweight'].values
    out = pd.DataFrame(np.nan, index=cols, columns=cols)
    for i, a in enumerate(cols):
        for b in cols[i:]:
            ok = df[a].notna().values & df[b].notna().values
            if ok.sum() < 50:
                continue
            x, y, ww = df[a].values[ok].astype(float), df[b].values[ok].astype(float), w[ok]
            dx, dy = x - np.average(x, weights=ww), y - np.average(y, weights=ww)
            sx, sy = np.sqrt(np.average(dx ** 2, weights=ww)), np.sqrt(np.average(dy ** 2, weights=ww))
            if sx > 0 and sy > 0:
                out.loc[a, b] = out.loc[b, a] = np.average(dx * dy, weights=ww) / (sx * sy)
    return out


def _correlation_chart(res, folder):
    m = res['m1']
    cols = [c for c in CORR_VARS if c in m.columns and m[c].notna().any()]
    r = _weighted_corr(m, ['zero_dose'] + cols)
    order = ['zero_dose'] + list(r.loc[cols, 'zero_dose'].sort_values().index)    # sorted by link with zero-dose
    r = r.loc[order, order]
    n = len(order)
    shown = np.where(np.tril(np.ones((n, n)), k=-1) == 1, r.values, np.nan)[1:, :-1]   # lower triangle only
    fig, ax = plt.subplots(figsize=(0.62 * n + 3.5, 0.55 * n + 1.2))
    im = ax.imshow(shown, cmap='RdBu_r', vmin=-0.3, vmax=0.3)
    for i in range(n - 1):
        for j in range(i + 1):
            v = shown[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha='center', va='center', fontsize=7.5,
                        color='white' if abs(v) > 0.2 else INK, fontweight='bold' if j == 0 else 'normal')
    labels = [CORR_NAMES.get(c, NAMES.get(c, c)) for c in order]
    ax.set_xticks(range(n - 1), labels[:-1], rotation=45, ha='right', fontsize=8.5)
    ax.set_yticks(range(n - 1), labels[1:], fontsize=8.5)
    ax.get_xticklabels()[0].set_fontweight('bold')
    ax.add_patch(plt.Rectangle((-0.5, -0.5), 1, n - 1, fill=False, edgecolor=INK, linewidth=1.5))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    bar = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
    bar.set_label('blue = move in opposite directions,  red = move together', fontsize=8)
    ax.set_title(f"How the indicators relate to zero-dose and to each other - {res['settings']['survey']}",
                 loc='left', fontweight='bold')
    fig.text(0.01, -0.02, "Boxed column: correlation of each indicator with being zero-dose (sorted from most protective "
             "to most risky). Survey-weighted, children 12-35 months; pregnancy and delivery care cover the last birth "
             "only. For a yes/no outcome, +/-0.1 is already a meaningful link. Raw, not adjusted for other indicators "
             "(adjusted effects: the direction chart). Region has no natural order: see the first chart.",
             fontsize=8, color=GREY, wrap=True)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, '5_correlation.png'), dpi=200, bbox_inches='tight')
    plt.show()


def country_charts(res):
    name, S, m1 = res['name'], res['settings'], res['m1']
    folder = os.path.join('figures', name)
    os.makedirs(folder, exist_ok=True)
    pct, ci, _ = _weighted_pct(m1, np.ones(len(m1)))

    def breakdown(var, src):
        rows = []
        for code in sorted(m1[var].dropna().unique()):
            p, c, n = _weighted_pct(m1, (m1[var] == code).values)
            rows.append({'group': str(_labels(res['meta'], src).get(code, code)).title(), 'pct': p, 'ci': c})
        return pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True)
    for ax, tab, title in [(axes[0], breakdown('windex5', 'windex5'), 'By wealth quintile'),
                           (axes[1], breakdown('region', res['sources']['region']).sort_values('pct'),
                            f"By {S['region_name']}")]:
        yy = np.arange(len(tab))
        ax.barh(yy, tab['pct'], color=BLUE, height=0.6)
        ax.errorbar(tab['pct'], yy, xerr=tab['ci'], fmt='none', ecolor=INK, elinewidth=1, capsize=3)
        for i, r in enumerate(tab.itertuples()):
            ax.text(r.pct + r.ci + 0.5, i, f"{r.pct:.1f}%", va='center', fontsize=9)
        ax.axvline(pct, color=GREY, linestyle='--', linewidth=1)
        ax.set_yticks(yy, tab['group'])
        ax.set_title(title, loc='left')
        ax.set_xlabel('Zero-dose children (%)')
    fig.suptitle(f"{pct:.1f}% of children aged 12-35 months had no routine vaccine "
                 f"(95% CI {pct - ci:.1f}-{pct + ci:.1f}%) - {S['survey']}", x=0.01, ha='left', fontweight='bold')
    fig.text(0.01, -0.02, "Survey-weighted; bars show 95% confidence intervals; dashed line = overall.",
             fontsize=8, color=GREY)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, '1_zero_dose_by_wealth_region.png'), dpi=200, bbox_inches='tight')
    plt.show()

    _correlation_chart(res, folder)

    fig, axes = plt.subplots(1, 2, figsize=(14, 0.27 * max(len(res['or_1']), len(res['or_2'])) + 1.6))
    _forest(axes[0], res['or_1'], 'Model 1: 12-35 months')
    _forest(axes[1], res['or_2'], 'Model 2: 12-23 months, + pregnancy and delivery care')
    fig.suptitle(f"Indicators associated with zero-dose children - {S['survey']} "
                 "(blue = 95% CI does not cross 1)", x=0.01, ha='left', fontweight='bold')
    fig.tight_layout()
    fig.savefig(os.path.join(folder, '2_odds_ratios.png'), dpi=200, bbox_inches='tight')
    plt.show()

    fig, axes = plt.subplots(1, 2, figsize=(14, 0.3 * max(len(res['or_1']), len(res['or_2'])) + 2.2))
    _direction(axes[0], res['or_1'], 'Model 1: 12-35 months')
    _direction(axes[1], res['or_2'], 'Model 2: 12-23 months, + pregnancy and delivery care')
    fig.suptitle(f"Does each indicator raise or lower the chance of being zero-dose? - {S['survey']}",
                 x=0.01, ha='left', fontweight='bold')
    fig.text(0.01, -0.03, "Red = raises the odds, blue = lowers them; faded = 95% CI crosses 1 (could be chance). "
             "Categories are compared with their reference group (e.g. richest vs poorest); numbers are per one unit "
             "(age per month, household size per person). Adjusted for all other indicators.", fontsize=8, color=GREY,
             wrap=True)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, '4_direction.png'), dpi=200, bbox_inches='tight')
    plt.show()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, ml, title in [(axes[0], res['ml_1'], 'Model 1: 12-35 months'),
                          (axes[1], res['ml_2'], 'Model 2: 12-23 months, + pregnancy care')]:
        t = ml['importance'].iloc[::-1]
        ax.barh(t['indicator'], t['importance (AUC drop)'].clip(lower=0), color=BLUE, height=0.6)
        ax.set_title(f"{title}  (test AUC {ml['AUC']:.2f})", loc='left')
        ax.set_xlabel('Drop in AUC when the indicator is shuffled')
        ax.tick_params(axis='y', labelsize=8.5)
    fig.suptitle(f"Which indicators help most to predict zero-dose - {S['survey']}", x=0.01, ha='left',
                 fontweight='bold')
    fig.tight_layout()
    fig.savefig(os.path.join(folder, '3_ml_importance.png'), dpi=200, bbox_inches='tight')
    plt.show()
    print(f"  Charts saved in {folder}/")


# =============================================================================
# 6. Run one country
# =============================================================================
def run_country(name, data, meta, charts=True):
    S = SETTINGS[name]
    print(f"===== {S['survey']} =====")
    ch = make_outcome(data, S)
    d, sources = build_table(data, meta, ch, S)
    m1, m2 = d[d['CAGE'].between(*MAIN_AGES)], d[d['CAGE'].between(*PENTA_AGES)]
    pct, ci, n = _weighted_pct(m1, np.ones(len(m1)))
    pen, pen_ci, _ = _weighted_pct(m2, np.ones(len(m2)), 'zero_dose_penta')
    print(f"  Zero-dose (no routine vaccine), 12-35 months: {pct:.1f}% (95% CI {pct - ci:.1f}-{pct + ci:.1f}) | "
          f"{int(m1['zero_dose'].sum()):,} of {n:,} children")
    print(f"  No Penta1 (standard), 12-23 months: {pen:.1f}% (95% CI {pen - pen_ci:.1f}-{pen + pen_ci:.1f})")

    bg = [p for p in BACKGROUND if d[p].notna().any()]
    res = {'name': name, 'settings': S, 'meta': meta, 'sources': sources, 'd': d, 'm1': m1, 'm2': m2,
           'prevalence': pct}
    res['or_1'] = svy_logit(m1, 'zero_dose', bg, meta, sources)
    res['or_2'] = svy_logit(m2, 'zero_dose', bg + PREGNANCY, meta, sources)
    res['ml_1'] = ml_model(m1, 'zero_dose', bg)
    res['ml_2'] = ml_model(m2, 'zero_dose', bg + PREGNANCY)
    rows = []
    for label, o, ml in [('Model 1: 12-35 months', res['or_1'], res['ml_1']),
                         ('Model 2: 12-23 months, + pregnancy care', res['or_2'], res['ml_2'])]:
        rows.append({'model': label, 'children (regression)': o.attrs['n'], 'zero-dose (regression)': o.attrs['events'],
                     'zero-dose per parameter': round(o.attrs['events'] / o.attrs['parameters'], 1),
                     'ML test AUC': round(ml['AUC'], 3), 'ML test recall': round(ml['recall'], 3)})
    res['summary'] = pd.DataFrame(rows).set_index('model')
    if (res['summary']['zero-dose per parameter'] < 10).any():
        print("  Caution: fewer than 10 zero-dose cases per parameter in a model - odds ratios may be unstable.")
    display(res['summary'])
    if charts:
        country_charts(res)
    return res


# =============================================================================
# 7. Compare two countries on the same harmonised indicators
# =============================================================================
def compare(a, b, outcome='zero_dose'):
    """Same indicators, same definitions, in both surveys; plus a transfer test.

    outcome='zero_dose'       : no routine vaccine (Model 1 = 12-35 months, Model 2 = 12-23 months)
    outcome='zero_dose_penta' : no Penta1, the standard definition (both models 12-23 months);
                                more cases where zero-dose is rare
    """
    penta = outcome == 'zero_dose_penta'
    what = 'no Penta1 (standard)' if penta else 'no routine vaccine'
    print(f"===== {a['settings']['survey']} vs {b['settings']['survey']} - outcome: {what} =====")
    specs = ([('Model 1: 12-23 months', 'm2', HARMONISED), ('Model 2: 12-23 months, + pregnancy care', 'm2', HARMONISED + PREGNANCY)]
             if penta else
             [('Model 1: 12-35 months', 'm1', HARMONISED), ('Model 2: 12-23 months, + pregnancy care', 'm2', HARMONISED + PREGNANCY)])
    tables, shorts, cases = {}, {}, []
    for model, ages, preds in specs:
        parts = []
        for r in (a, b):
            t = svy_logit(r[ages], outcome, preds, r['meta'], r['sources'], categorical=['windex5'])
            per = round(t.attrs['events'] / t.attrs['parameters'], 1)
            cases.append({'model': model, 'country': r['name'], 'zero-dose cases': t.attrs['events'],
                          'cases per parameter': per, 'enough (10+ per parameter)': 'yes' if per >= 10 else 'no'})
            print(f"  {r['name']} {model}: {t.attrs['events']} cases, {per:.1f} per parameter")
            t = t.set_index('indicator')[['odds_ratio', 'ci_low', 'ci_high', 'p_value', 'note']]
            parts.append(t.add_prefix(f"{r['name']} "))
        tab = pd.concat(parts, axis=1)
        oa, ob = tab[f"{a['name']} odds_ratio"], tab[f"{b['name']} odds_ratio"]
        sig_a = (tab[f"{a['name']} ci_low"] > 1) | (tab[f"{a['name']} ci_high"] < 1)
        sig_b = (tab[f"{b['name']} ci_low"] > 1) | (tab[f"{b['name']} ci_high"] < 1)
        same = (oa < 1) == (ob < 1)
        # direction only counts where the 95% CI excludes 1 (0.99 vs 0.55 is not "same direction")
        tab['verdict'] = np.select([sig_a & sig_b & same, sig_a & sig_b, sig_a, sig_b],
                                   ['applies in both', 'opposite directions',
                                    f"{a['name']} only", f"{b['name']} only"], 'no clear link in either')
        tables[model] = tab
        short = pd.DataFrame(index=tab.index)
        for r in (a, b):
            n = r['name']
            short[f"{n} OR (95% CI)"] = [f"{o:.2f} ({lo:.2f}-{hi:.2f})" for o, lo, hi in
                                         zip(tab[f"{n} odds_ratio"], tab[f"{n} ci_low"], tab[f"{n} ci_high"])]
        short['verdict'] = tab['verdict']
        short['caution'] = [", ".join(f"{r['name']}: few cases" for r in (a, b) if tab.loc[i, f"{r['name']} note"])
                            for i in tab.index]
        shorts[model] = short
        print(f"\n{model}")
        display(short)

    # forest plot: both countries on the same axis
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
    for ax, (model, tab) in zip(axes, tables.items()):
        t = tab.iloc[::-1]
        yy = np.arange(len(t))
        for off, r, colour in [(0.15, a, BLUE), (-0.15, b, ORANGE)]:
            n = r['name']
            ax.errorbar(t[f"{n} odds_ratio"], yy + off,
                        xerr=[t[f"{n} odds_ratio"] - t[f"{n} ci_low"], t[f"{n} ci_high"] - t[f"{n} odds_ratio"]],
                        fmt='o', color=colour, markersize=5, elinewidth=1.3, label=n)
        low = min(t[f"{a['name']} ci_low"].min(), t[f"{b['name']} ci_low"].min())
        high = max(t[f"{a['name']} ci_high"].max(), t[f"{b['name']} ci_high"].max())
        _log_axis(ax, low, high)
        ax.set_yticks(yy, t.index, fontsize=8.5)
        ax.set_title(model, loc='left')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper right', ncol=2, frameon=False)
    fig.suptitle(f"Do the same indicators matter? {a['settings']['survey']} vs {b['settings']['survey']} ({what})",
                 x=0.01, ha='left', fontweight='bold')
    fig.tight_layout()
    os.makedirs(os.path.join('figures', 'comparison'), exist_ok=True)
    fig.savefig(os.path.join('figures', 'comparison', f"odds_ratios_{a['name']}_vs_{b['name']}_{outcome}.png"), dpi=200, bbox_inches='tight')
    plt.show()

    # transfer test: does a model trained in one country predict in the other?
    preds, ages = HARMONISED, ('m2' if penta else 'm1')
    rows = []
    for test_r, train_r in [(b, a), (a, b)]:
        own = test_r[ages].dropna(subset=[outcome])
        X_own, y_own = own[preds].astype(float), own[outcome].astype(int)
        tr, te = next(GroupShuffleSplit(test_size=0.25, random_state=42).split(X_own, y_own, own['HH1']))
        other = train_r[ages].dropna(subset=[outcome])
        for label, Xtr, ytr in [(f"trained on {test_r['name']}", X_own.iloc[tr], y_own.iloc[tr]),
                                (f"trained on {train_r['name']}", other[preds].astype(float),
                                 other[outcome].astype(int))]:
            model = HistGradientBoostingClassifier(class_weight='balanced', random_state=42).fit(Xtr, ytr)
            prob = model.predict_proba(X_own.iloc[te])[:, 1]
            rows.append({'tested on': test_r['name'], 'model': label,
                         'AUC': round(roc_auc_score(y_own.iloc[te], prob), 3),
                         'cases in test set': int(y_own.iloc[te].sum())})
    transfer = pd.DataFrame(rows)
    print(f"\nTransfer test ({'12-23' if penta else '12-35'} months, harmonised indicators; same test children in each pair):")
    display(transfer)
    print("If 'trained on the other country' scores close to 'trained on the same country', the indicators transfer.")
    print("Charts saved in figures/comparison/")
    return {'outcome': outcome, 'what': what, 'countries': (a['name'], b['name']), 'tables': tables,
            'short': shorts, 'cases': pd.DataFrame(cases), 'transfer': transfer}
