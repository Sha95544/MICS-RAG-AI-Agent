"""MICS analysis agent: retrieval across files + analysis tools.

Run it inside your notebook AFTER loading `data`, `meta`, `vector_store` and choosing `llm`:
    %run -i agent_tool.py
Then ask questions:
    ask("What share of currently married women use a modern method, by area?")
"""
for _name in ('data', 'meta', 'vector_store', 'llm'):
    if _name not in globals():
        raise NameError(f"'{_name}' is not defined. Run the earlier cells first, then: %run -i agent_tool.py")

# ---- tables, weights and joins ----
import re
import numpy as np
import pandas as pd

WEIGHT = {'hh': 'hhweight', 'hl': 'hhweight', 'tn': 'hhweight', 'wm': 'wmweight', 'bh': 'wmweight',
          'mm': 'wmweight', 'mn': 'mnweight', 'ch': 'chweight', 'fs': 'fsweight'}

HH = ['HH1', 'HH2']
W = ['HH1', 'HH2', 'LN']
JOINS = {  # (file, file to add): (keys in file, matching keys in the added file)
    ('wm', 'hh'): (HH, HH), ('mn', 'hh'): (HH, HH), ('ch', 'hh'): (HH, HH), ('fs', 'hh'): (HH, HH),
    ('hl', 'hh'): (HH, HH), ('bh', 'hh'): (HH, HH), ('mm', 'hh'): (HH, HH), ('tn', 'hh'): (HH, HH),
    ('wm', 'hl'): (W, ['HH1', 'HH2', 'HL1']), ('mn', 'hl'): (W, ['HH1', 'HH2', 'HL1']),
    ('ch', 'hl'): (W, ['HH1', 'HH2', 'HL1']), ('fs', 'hl'): (W, ['HH1', 'HH2', 'HL1']),
    ('bh', 'wm'): (W, W), ('mm', 'wm'): (W, W),
    ('ch', 'wm'): (['HH1', 'HH2', 'UF4'], W),     # child -> mother/caretaker's interview
    ('fs', 'wm'): (['HH1', 'HH2', 'FS4'], W),
    ('bh', 'ch'): (['HH1', 'HH2', 'BH8'], W),     # birth -> that child's under-5 record
}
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
        out.append(f"file: {d.metadata['file']} | variable: {d.metadata['variable']} | {lines[3]} | {lines[4][:200]}")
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
    return (f"{len(df):,} rows, {y.mean() * 100:.1f}% yes. Test set: {len(test):,} rows.\n"
            + result.to_string())


tools = [search_variables, show_values, weighted_percent, weighted_mean, crosstab, compare_models]

# ---- the agent ----
from langchain.agents import create_agent

SYSTEM_PROMPT = """You analyse the Pakistan (Sindh) MICS 2018-19 survey data.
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
- wealth quintile: windex5 (1 poorest ... 5 richest) | area: HH6 (1 urban, 2 rural) | division: division
- child ever received any vaccination: IM11 (ch; 1 yes, 2 no)
- mother's education: melevel (ch) | woman's education: welevel (wm)
- tetanus toxoid in last pregnancy: MN8 (wm; 1 yes, 2 no) | household size: HH48 (hh)
Filters are pandas queries using column names exactly as in the table, e.g. "CAGE >= 12 and CAGE <= 23"
or "HH6 == 2". Columns of the main file have no prefix; only columns from add_files have one (hh_HH48).
Survey weights are applied automatically.
6. If a call fails twice, do not keep retrying: tell the user what is missing or unclear in the
   question (for example, which variable or group they mean).
7. Report only what the tool output shows. Do not add conclusions the tools did not calculate
   (for example, which indicator matters most) and do not do your own arithmetic on the results.
   compare_models uses unweighted rows: call its numbers rows or children, never weighted.
8. Use exactly the breakdown the user asked for (by division means the variable division).
   If the question does not say which measure it means, ask the user instead of guessing.
9. When you need a tool, call it. Never just write that you are going to call it.
In your answer give the weighted result and the unweighted n, and say which file, variables,
codes and filter you used. Results based on fewer than 25 cases are not reliable."""

agent = create_agent(llm, tools=tools, system_prompt=SYSTEM_PROMPT)


def ask(question, max_steps=16):
    """Ask a question. Prints each step as it happens; stops after max_steps steps."""
    import time
    from langgraph.errors import GraphRecursionError
    start = last = time.time()
    _failed_calls.clear()
    try:
        for update in agent.stream({"messages": [{"role": "user", "content": question}]},
                                   config={"recursion_limit": max_steps}, stream_mode="updates"):
            for node, change in update.items():
                for m in (change or {}).get("messages", []):
                    took = f"[{time.time() - last:.0f}s]"
                    last = time.time()
                    if getattr(m, "tool_calls", None):
                        for call in m.tool_calls:
                            print(f"{took} LLM calls {call['name']}({call['args']})")
                    elif m.type == "tool":
                        print(f"{took} result: {m.content[:300]}")
                    elif m.type == "ai":
                        print(f"{took} answer:\n{m.text}")
    except GraphRecursionError:
        print(f"Stopped after {max_steps} steps without an answer. Try a simpler question, "
              "or use a stronger model.")
    print(f"(total {time.time() - start:.0f}s)")
