"""MICS analysis agent: retrieval across files + analysis tools + a library of standard indicators.

Run it inside your notebook AFTER loading `data`, `meta`, `vector_store` and choosing `llm`:
    %run -i agent_tool.py
Then ask questions (follow-up questions remember the conversation):
    ask("What share of children born in the last 5 years have died, by wealth quintile?")
    ask("and by division?")
    new_conversation()          # start a fresh conversation
Standard indicators are defined in indicator_definitions.csv (edit it to add more).
"""
for _name in ('data', 'meta', 'vector_store', 'llm'):
    if _name not in globals():
        raise NameError(f"'{_name}' is not defined. Run the earlier cells first, then: %run -i agent_tool.py")

# ---- tables, weights and joins ----
import os
import re
import numpy as np
import pandas as pd
from scipy import stats

from survey_dictionary import WEIGHT, JOINS, FILE_INFO     # MICS file structure, shared with the dictionary

MISSING_WORDS = re.compile(r"missing|no response|don.?t know|\bdk\b", re.I)


def get_table(file, add_files=()):
    """One file, optionally joined with others. Added columns get a prefix: wm_welevel."""
    df = data[file]
    for other in add_files:
        if other == file:                         # joining a file to itself: nothing to add
            continue
        if (file, other) not in JOINS:
            options = [o for f, o in JOINS if f == file]
            raise ValueError(f"Cannot join {other} to {file}. Possible: {options}")
        keys, other_keys = JOINS[(file, other)]
        right = data[other].rename(columns={c: f'{other}_{c}' for c in data[other].columns if c not in other_keys})
        right = right.rename(columns=dict(zip(other_keys, keys)))
        df = df.merge(right, on=keys, how='left', validate='m:1')
    w = WEIGHT[file]
    if w not in df.columns:                       # e.g. bh: the weight is in the women's file
        src = 'wm' if w == 'wmweight' else 'hh'
        keys, other_keys = JOINS[(file, src)]
        right = data[src][other_keys + [w]].rename(columns=dict(zip(other_keys, keys)))
        df = df.merge(right, on=keys, how='left', validate='m:1')
    return df[df[w] > 0], w                       # weight > 0 = completed interviews


def value_labels(column):
    for file, m in meta.items():
        for name in (column, column.split('_', 1)[-1]):
            if name in m.variable_value_labels:
                return m.variable_value_labels[name]
    return {}


def prepare(file, filter, add_files):
    df, w = get_table(file, add_files)
    if filter:
        df = df.query(filter)
    return df, w


def label(column, code):
    return value_labels(column).get(code, code)


# ---- the tools the LLM can use ----
from langchain_core.tools import tool
import difflib
from functools import wraps

ALL_COLUMNS = {}
for _f, _df in data.items():
    for _c in _df.columns:
        ALL_COLUMNS.setdefault(_c, []).append(_f)


_failed_calls = {}      # how often each exact tool call has failed (cleared for each question)


def _column_hint(bad, kwargs):
    """Tell the model exactly how to write a column, given the call's file and add_files."""
    base = bad.replace('.', '_', 1)              # wm.melevel -> wm_melevel
    for f in data:
        if base.startswith(f + "_"):
            base = base[len(f) + 1:]
    main, added = kwargs.get('file'), kwargs.get('add_files') or []
    files = ALL_COLUMNS.get(base, [])
    if main in files:
        return f"Use {base} (columns of the main file '{main}' have no prefix)."
    for f in added:
        if f in files:
            return f"Use {f}_{base} (it comes from the added file '{f}')."
    joinable = [f for f in files if (main, f) in JOINS]
    if joinable:
        return f"{base} is in the {joinable[0]} file: add '{joinable[0]}' to add_files and use {joinable[0]}_{base}."
    if files:
        return (f"{base} is only in the {'/'.join(files)} file, which cannot be joined to '{main}'. "
                "Use that file as the main file instead.")
    close = difflib.get_close_matches(base, list(ALL_COLUMNS), n=6, cutoff=0.5)
    hint = ", ".join(f"{c} (in {'/'.join(ALL_COLUMNS[c])})" for c in close) or "none"
    return f"There is no column called {base}. Similar names: {hint}. Use search_variables to find the right one."


def friendly_errors(func):
    """Send a tool's error back to the LLM as text, so it can fix the call and retry."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        key = (func.__name__, repr(sorted(kwargs.items())))
        if _failed_calls.get(key, 0) >= 2:
            return ("ERROR: this exact call has already failed twice. Do not repeat it. Change the "
                    "arguments, or stop and tell the user what is missing or unclear in the question.")
        try:
            return func(*args, **kwargs)
        except Exception as e:
            _failed_calls[key] = _failed_calls.get(key, 0) + 1
            if isinstance(e, KeyError):
                bad = str(e).strip("'\"")
                return f"ERROR: column '{bad}' is not in that table. " + _column_hint(bad, kwargs)
            undefined = re.search(r"name '(\w+)' is not defined", str(e))   # bad column in a filter
            if undefined:
                return (f"ERROR: the filter uses '{undefined.group(1)}', which is not a column. "
                        + _column_hint(undefined.group(1), kwargs) + " Fix the filter and try again.")
            return f"ERROR: {type(e).__name__}: {e}. Fix the arguments and try again."
    return wrapper


@tool
@friendly_errors
def search_variables(query: str) -> str:
    """Find MICS variables in ANY file by meaning, e.g. 'child still alive', 'wealth quintile'.
    Returns file, variable name, label and codes."""
    out = []
    for d in vector_store.similarity_search(query, k=8):
        lines = d.page_content.splitlines()
        if d.metadata['file'] == 'indicator':
            out.append(f"STANDARD INDICATOR: call compute_indicator(indicator='{d.metadata['variable']}') | {lines[3]}")
        else:
            asked = f" | {lines[5]}" if len(lines) > 5 else ""
            out.append(f"file: {d.metadata['file']} | variable: {d.metadata['variable']} | {lines[3]} | "
                       f"{lines[4][:200]}{asked}")
    return "\n".join(out)


@tool
@friendly_errors
def show_values(file: str, variable: str) -> str:
    """Show the codes, labels and counts of one variable (completed interviews)."""
    df, w = get_table(file)
    counts = df[variable].value_counts(dropna=False).sort_index()
    return "\n".join(f"{c} = {label(variable, c)}: {n:,} rows" for c, n in counts.items())


@tool
@friendly_errors
def weighted_percent(file: str, variable: str, codes: list[float], by: str = '', filter: str = '',
                     add_files: list[str] = []) -> str:
    """Weighted % of rows whose `variable` is one of `codes`, among rows where it is not blank.
    by: optional column to break down by. filter: pandas query, e.g. "HH6 == 2 and WAGE >= 3".
    add_files: other files to join first (their columns get a prefix, e.g. wm_welevel)."""
    df, w = prepare(file, filter, add_files)
    df = df[df[variable].notna()]
    df = df.assign(_yes=df[variable].isin(codes).astype(float))
    groups = [('Total', df)] + ([(label(by, g), d) for g, d in df.groupby(by)] if by else [])
    rows = [f"{name}: {100 * np.average(d['_yes'], weights=d[w]):.1f}% (unweighted n = {len(d):,}"
            + (", too few cases)" if len(d) < 25 else ")") for name, d in groups if len(d)]
    return f"Weighted % with {variable} in {codes} (weight {w}):\n" + "\n".join(rows)


@tool
@friendly_errors
def weighted_mean(file: str, variable: str, by: str = '', filter: str = '', add_files: list[str] = []) -> str:
    """Weighted mean of a numeric variable (codes labelled DK/missing are left out)."""
    df, w = prepare(file, filter, add_files)
    bad = [c for c, lab in value_labels(variable).items() if MISSING_WORDS.search(str(lab))]
    df = df[df[variable].notna() & ~df[variable].isin(bad)]
    groups = [('Total', df)] + ([(label(by, g), d) for g, d in df.groupby(by)] if by else [])
    rows = [f"{name}: {np.average(d[variable], weights=d[w]):.2f} (unweighted n = {len(d):,})"
            for name, d in groups if len(d)]
    return f"Weighted mean of {variable} (weight {w}):\n" + "\n".join(rows)


@tool
@friendly_errors
def crosstab(file: str, row: str, column: str, filter: str = '', add_files: list[str] = []) -> str:
    """Weighted cross-tabulation: % of each `column` category within each `row` category."""
    df, w = prepare(file, filter, add_files)
    df = df[df[row].notna() & df[column].notna()]
    table = pd.crosstab(df[row], df[column], values=df[w], aggfunc='sum', normalize='index') * 100
    table.index = [label(row, i) for i in table.index]
    table.columns = [label(column, c) for c in table.columns]
    table['unweighted n'] = df.groupby(row).size().values
    return table.round(1).to_string()


@tool
@friendly_errors
def compare_models(file: str, outcome: str, outcome_codes: list[float], predictors: list[str],
                   filter: str = '', add_files: list[str] = []) -> str:
    """Predict a yes/no outcome (outcome in outcome_codes = yes) with logistic regression, random
    forest and gradient boosting. Test set = 20% of clusters. Reports AUC, accuracy, precision, recall, F1."""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    df, w = prepare(file, filter, add_files)
    df = df[df[outcome].notna()]
    y = df[outcome].isin(outcome_codes).astype(int)
    X = df[predictors]
    categorical = [p for p in predictors if value_labels(p)]
    numeric = [p for p in predictors if p not in categorical]
    prep = ColumnTransformer([
        ('num', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), numeric),
        ('cat', make_pipeline(SimpleImputer(strategy='most_frequent'),
                              OneHotEncoder(handle_unknown='ignore', sparse_output=False)), categorical)])
    train, test = next(GroupShuffleSplit(test_size=0.2, random_state=42).split(X, y, df['HH1']))
    models = {'logistic regression': LogisticRegression(max_iter=2000),
              'random forest': RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=42),
              'gradient boosting': HistGradientBoostingClassifier(random_state=42)}
    rows = []
    for name, model in models.items():
        pipe = make_pipeline(prep, model)
        pipe.fit(X.iloc[train], y.iloc[train])
        pred = pipe.predict(X.iloc[test])
        prob = pipe.predict_proba(X.iloc[test])[:, 1]
        yt = y.iloc[test]
        rows.append({'model': name, 'AUC': roc_auc_score(yt, prob), 'accuracy': accuracy_score(yt, pred),
                     'precision': precision_score(yt, pred, zero_division=0),
                     'recall': recall_score(yt, pred, zero_division=0), 'F1': f1_score(yt, pred, zero_division=0)})
    result = pd.DataFrame(rows).set_index('model').round(3)
    return (f"{len(df):,} rows (unweighted counts; these models do not use survey weights), {y.mean() * 100:.1f}% yes. Test set: {len(test):,} rows.\n"
            + result.to_string())


# ---- standard indicators (indicator_definitions.csv) ----
GIVEN_DAY = list(range(1, 33)) + [44, 66, 98]     # card day codes that mean "vaccine given"
_here = os.path.dirname(os.path.abspath(globals().get('__file__', 'x')))
DEFINITIONS_FILE = next((p for p in ('indicator_definitions.csv', os.path.join(_here, 'indicator_definitions.csv'),
                                     os.path.join(os.path.dirname(_here), 'indicator_definitions.csv'))
                         if os.path.exists(p)), 'indicator_definitions.csv')   # here, next to the code, or one up
DEFINITIONS = (pd.read_csv(DEFINITIONS_FILE, dtype=str, keep_default_na=False)
               if os.path.exists(DEFINITIONS_FILE) else pd.DataFrame())
UNIT = {'hh': 'households', 'hl': 'household members', 'wm': 'women', 'mn': 'men', 'bh': 'births',
        'mm': 'siblings', 'ch': 'children', 'fs': 'children 5-17', 'tn': 'nets'}


def _find_definition(name):
    """Indicator by id, name or one of its other names (close spellings allowed)."""
    names = {}
    for _, d in DEFINITIONS.iterrows():
        for alias in [d['id'], d['name']] + d['also_called'].split(';'):
            names[alias.strip().lower()] = d
    key = name.strip().lower()
    if key in names:
        return names[key]
    close = difflib.get_close_matches(key, list(names), n=1, cutoff=0.6)
    if close:
        return names[close[0]]
    raise ValueError(f"There is no standard indicator called '{name}'. Available: {', '.join(DEFINITIONS['id'])}. "
                     "If none fits, use search_variables and weighted_percent instead.")


def _breakdown_column(file, add, by):
    """Where the breakdown variable is: the main file, an added file, or the household/women's file."""
    if not by or by in data[file].columns:
        return add, by
    base = by.split('_', 1)[1] if by.split('_', 1)[0] in data else by
    for f in add + [f for f in ('hh', 'wm', 'hl') if (file, f) in JOINS and f not in add]:
        if f in data and base in data[f].columns:
            return (add if f in add else add + [f]), f'{f}_{base}'
    raise KeyError(by)


def _pct_ci(yes, w, cluster):
    """Weighted % with a 95% CI that allows for clustering (children in the same cluster are alike)."""
    p = np.average(yes, weights=w)
    z = pd.Series(w * (yes - p) / w.sum()).groupby(np.asarray(cluster)).sum()
    G = len(z)
    if G < 2:
        return 100 * p, np.nan
    se = np.sqrt(G / (G - 1) * ((z - z.mean()) ** 2).sum())
    return 100 * p, 100 * stats.t.ppf(0.975, G - 1) * se


def _result_line(name, d, yes, w, unit):
    n = len(d)
    if n < 25:
        return f"- {name}: too few {unit} to show (n = {n})"
    p, ci = _pct_ci(yes[d.index].astype(float).values, d[w].values, d['HH1'].values)
    text = f"{p:.1f}% (95% CI {max(p - ci, 0):.1f}-{min(p + ci, 100):.1f}), n = {n:,} {unit}"
    return f"- {name}: " + (f"({text}; based on 25-49 {unit}, read with caution)" if n < 50 else text)


@tool
@friendly_errors
def compute_indicator(indicator: str, by: str = '', filter: str = '') -> str:
    """Calculate a STANDARD indicator from the indicator library, correctly defined and weighted.
    indicator: its id (listed in your instructions), e.g. 'child_deaths_recent_births'.
    by: optional breakdown, e.g. 'windex5' (wealth), 'HH6' (urban/rural), 'division'.
    filter: optional pandas query to restrict the group further, e.g. "HH6 == 2"."""
    d = _find_definition(indicator)
    add, by_col = _breakdown_column(d['file'], d['add_files'].split(), by)
    df, w = get_table(d['file'], add)
    env = {'GIVEN_DAY': GIVEN_DAY}
    expressions = re.sub(r"'[^']*'", '', ' '.join([d['universe'], d['denominator'], d['numerator']]))
    missing = [c for c in re.findall(r"\b[A-Za-z_]\w*\b", expressions)
               if c not in df.columns and c not in env and c not in ('and', 'or', 'not', 'in')]
    if missing:
        return (f"ERROR: this survey does not have {', '.join(sorted(set(missing)))}, which '{d['id']}' needs. "
                "Tell the user this indicator cannot be calculated from these files.")
    if d['universe']:
        u = df[d['universe']]
        df = df[u.notna() & (u.astype(str).str.strip() != '')]
    if d['denominator']:
        df = df.query(d['denominator'], local_dict=env, engine='python')
    if filter:
        df = df.query(filter, local_dict=env, engine='python')
    yes = df.eval(d['numerator'], local_dict=env, engine='python').astype(bool)
    unit = UNIT.get(d['file'], 'records')
    lines = [f"Indicator: {d['name']}", _result_line('Total', df, yes, w, unit).replace('- Total: ', 'Result: ')]
    if by_col:
        lines.append(f"By {by}:")
        for g, part in df[df[by_col].notna()].groupby(by_col):
            lines.append(_result_line(label(by_col, g), part, yes, w, unit))
    group = d['denominator'] or (f"all who answered {d['universe']}" if d['universe'] else 'all')
    lines.append(f"How calculated: {FILE_INFO.get(d['file'], (d['file'],))[0].lower()} records (file {d['file']}), "
                 f"weight {w}; group: {group}{'; extra filter: ' + filter if filter else ''}; "
                 f"counted: {d['numerator'][:150]}")
    if d['note']:
        lines.append(f"Note: {d['note']}")
    return "\n".join(lines)


tools = [compute_indicator, search_variables, show_values, weighted_percent, weighted_mean, crosstab, compare_models]

# ---- the agent ----
from langchain.agents import create_agent

INDICATOR_LIST = "\n".join(f"- {d['id']}: {d['name']} (also: {d['also_called']})" for _, d in DEFINITIONS.iterrows())

# the survey's name and region variable come from survey_settings.csv (via SETTINGS) when available
_S = globals().get('SETTINGS', {}).get(globals().get('SURVEY_NAME', 'Sindh'), {})
SURVEY_LABEL = _S.get('survey', 'Pakistan (Sindh) MICS 2018-19')
REGION_VAR, REGION_WORD = _S.get('region', 'division'), _S.get('region_name', 'division')
_edu_file, _edu_var = _S.get('mother_education', ('ch', 'melevel'))
MOTHER_EDU = _edu_var if _edu_file == 'ch' else f"wm_{_edu_var} (add_files=['wm'] on ch)"
WOMAN_EDU = next((c for c in ('welevel', 'welevel1') if c in data.get('wm', pd.DataFrame()).columns), 'welevel')

SYSTEM_PROMPT = f"""You answer questions about the {SURVEY_LABEL} survey for people who are
not statisticians.
FIRST: if the question is about one of these standard indicators, call compute_indicator with its id
(and `by` for a breakdown). It is correctly defined and weighted, so prefer it to building your own:
""" + INDICATOR_LIST + """
For anything else, find the variables yourself as described below.
"""
SYSTEM_PROMPT += f"""About the data:
Files (one row is): hh = household, hl = household member, wm = woman 15-49, mn = man 15-49,
bh = one birth reported by a woman, mm = one sibling of a woman, ch = child under 5,
fs = child 5-17, tn = mosquito net.
Files you can join with add_files: hh onto any file; hl onto wm, mn, ch, fs; wm onto bh and mm;
wm onto ch (mother via UF4) and fs (via FS4); ch onto bh (via BH8).
Columns from an added file get its prefix, e.g. wm_welevel or hh_HH6.
How to work:
1. Use search_variables to find the variables you need. They can be in any file.
2. Use show_values to check a variable's codes before using them.
3. Use the analysis tools for every number. Never make up numbers.
4. Only use variable names that search_variables or show_values returned. If a tool answers
   with ERROR, read it, fix the file or variable name, and call the tool again.
5. Never guess names. MICS names are not DHS names (there is no V012, V12MEAN, etc.).
Common variables (exact names):
- child's age in months: CAGE (ch) | child's sex: HL4 (1 male, 2 female)
- wealth quintile: windex5 (1 poorest ... 5 richest) | area: HH6 (1 urban, 2 rural) | {REGION_WORD}: {REGION_VAR}
- child ever received any vaccination: IM11 (ch; 1 yes, 2 no)
- mother's education: {MOTHER_EDU} | woman's education: {WOMAN_EDU} (wm)
- tetanus toxoid in last pregnancy: MN8 (wm; 1 yes, 2 no) | household size: HH48 (hh)
Filters are pandas queries using column names exactly as in the table, e.g. "CAGE >= 12 and CAGE <= 23"
or "HH6 == 2". Columns of the main file have no prefix; only columns from add_files have one (hh_HH48).
Survey weights are applied automatically.
6. If a call fails twice, do not keep retrying: tell the user what is missing or unclear in the
   question (for example, which variable or group they mean).
7. Report only what the tool output shows. Do not add conclusions the tools did not calculate
   (for example, which indicator matters most) and do not do your own arithmetic on the results.
   compare_models uses unweighted rows: call its numbers rows or children, never weighted.
8. Use exactly the breakdown the user asked for (by {REGION_WORD} means the variable {REGION_VAR}).
   If the question does not say which measure it means, ask the user instead of guessing.
9. When you need a tool, call it. Never just write that you are going to call it.
10. Follow-up questions continue the conversation: "and by {REGION_WORD}?" means repeat the last
    calculation with the new breakdown.
HOW TO WRITE THE ANSWER (for a non-technical reader):
- Start with one plain sentence that answers the question with the main number,
  e.g. "About 6 in every 100 children born in the last 5 years have died (6.1%)."
- Then the breakdown as a short list of group: percentage.
- Point out the clearest pattern in one sentence only if the numbers show it (e.g. highest vs lowest group).
- End with "How this was calculated:" in one plain sentence (who was counted, weighted survey estimate, n),
  and repeat any Note from the tool.
- Do not show variable names or codes unless the user asks. Results from fewer than 25 cases are not shown."""

agent = create_agent(llm, tools=tools, system_prompt=SYSTEM_PROMPT)

CONVERSATION = []        # earlier questions and answers, so follow-up questions work
MEMORY_TURNS = 3         # how many earlier question-answer pairs the agent sees


def new_conversation():
    """Forget earlier questions: the next question starts fresh."""
    CONVERSATION.clear()
    print("New conversation started.")


def remember(question, answer):
    CONVERSATION.extend([{"role": "user", "content": question}, {"role": "assistant", "content": answer}])
    del CONVERSATION[:-2 * MEMORY_TURNS]


def ask(question, max_steps=20):
    """Ask a question. Prints each step as it happens; stops after max_steps steps."""
    import time
    from langgraph.errors import GraphRecursionError
    start = last = time.time()
    _failed_calls.clear()
    answer = ''
    try:
        for update in agent.stream({"messages": CONVERSATION + [{"role": "user", "content": question}]},
                                   config={"recursion_limit": max_steps}, stream_mode="updates"):
            for node, change in update.items():
                for m in (change or {}).get("messages", []) if isinstance(change, dict) else []:
                    took = f"[{time.time() - last:.0f}s]"
                    last = time.time()
                    if getattr(m, "tool_calls", None):
                        for call in m.tool_calls:
                            print(f"{took} LLM calls {call['name']}({call['args']})")
                    elif m.type == "tool":
                        print(f"{took} result: {m.content[:300]}")
                    elif m.type == "ai" and m.text:
                        answer = m.text
                        print(f"{took} answer:\n{answer}")
    except GraphRecursionError:
        print(f"Stopped after {max_steps} steps without an answer. Try a simpler question, "
              "or use a stronger model.")
    if answer:
        remember(question, answer)
    print(f"(total {time.time() - start:.0f}s)")