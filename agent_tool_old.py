"""MICS 2018-19 analysis agent for use inside ingestion.ipynb.

Prerequisites: the notebook must already define:
    data          dict[str, pandas.DataFrame] loaded from the MICS .sav files
    meta          dict of pyreadstat metadata objects
    vector_store  FAISS index with file/variable metadata
    llm           LangChain chat model (e.g. ChatOllama)

Then run:
    %run -i agent_tool.py
    ask('What share of births were children who died, by wealth quintile?')
    # Optional: configure_agent(advanced=True) for weighted_mean/crosstab/ML.

This file does NOT reload your data, rebuild FAISS, or change your model.
"""

for _required in ("data", "meta", "vector_store", "llm"):
    if _required not in globals():
        raise NameError(
            f"{_required!r} is missing. Run the data/metadata/FAISS/model setup "
            "cells first, then %run -i agent_tool.py."
        )

import difflib
import re
from functools import wraps

import numpy as np
import pandas as pd
from langchain.agents import create_agent
from langchain_core.tools import tool
from langgraph.errors import GraphRecursionError


# ---------------------------------------------------------------------------
# Data definitions: preserve the joins and survey weights used in your project
# ---------------------------------------------------------------------------
WEIGHT = {
    "hh": "hhweight", "hl": "hhweight", "tn": "hhweight",
    "wm": "wmweight", "bh": "wmweight", "mm": "wmweight",
    "mn": "mnweight", "ch": "chweight", "fs": "fsweight",
}
HH = ["HH1", "HH2"]
W = ["HH1", "HH2", "LN"]
JOINS = {
    ("wm", "hh"): (HH, HH), ("mn", "hh"): (HH, HH),
    ("ch", "hh"): (HH, HH), ("fs", "hh"): (HH, HH),
    ("hl", "hh"): (HH, HH), ("bh", "hh"): (HH, HH),
    ("mm", "hh"): (HH, HH), ("tn", "hh"): (HH, HH),
    ("wm", "hl"): (W, ["HH1", "HH2", "HL1"]),
    ("mn", "hl"): (W, ["HH1", "HH2", "HL1"]),
    ("ch", "hl"): (W, ["HH1", "HH2", "HL1"]),
    ("fs", "hl"): (W, ["HH1", "HH2", "HL1"]),
    ("bh", "wm"): (W, W), ("mm", "wm"): (W, W),
    ("ch", "wm"): (["HH1", "HH2", "UF4"], W),
    ("fs", "wm"): (["HH1", "HH2", "FS4"], W),
    ("bh", "ch"): (["HH1", "HH2", "BH8"], W),
}
MISSING_WORDS = re.compile(r"missing|no response|don't know|don.t know|\bdk\b|not stated", re.I)
ALL_COLUMNS = {}
for _file, _df in data.items():
    for _column in _df.columns:
        ALL_COLUMNS.setdefault(_column, []).append(_file)


def _dataset(file):
    if file not in data:
        raise ValueError(f"Unknown file {file!r}; available: {', '.join(sorted(data))}")
    return data[file]


def _column_name(source, name):
    """Allow 'BH5', 'bh.BH5', or 'bh_BH5' without confusing prefixes."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Variable must be a nonempty string")
    name = name.strip()
    for sep in (".", "_"):
        prefix = source + sep
        if name.startswith(prefix):
            return name[len(prefix):]
    if "." in name:
        raise ValueError(f"Use the raw column name from file={source!r}, not {name!r}")
    return name


def _source_and_column(file, column):
    """Recover source metadata for a column from a joined dataframe."""
    if "." in column:
        source, raw = column.split(".", 1)
        return source, raw
    for source in sorted(data, key=len, reverse=True):
        if column.startswith(source + "_"):
            return source, column[len(source) + 1:]
    return file, column


def value_labels(column, file=None):
    """Fetch SPSS value labels from the CORRECT file, not an unrelated survey file."""
    if file is None:
        # Backward-compatible lookup for notebook usage, but callers should pass file.
        for source in data:
            if column in data[source].columns:
                file = source
                break
        if file is None:
            return {}
    source, raw = _source_and_column(file, column)
    if source not in meta:
        return {}
    return dict(getattr(meta[source], "variable_value_labels", {}).get(raw, {}) or {})


def label(column, code, file=None):
    return value_labels(column, file).get(code, code)


def _missing_codes(column, file):
    return [
        code for code, meaning in value_labels(column, file).items()
        if MISSING_WORDS.search(str(meaning))
    ]


def get_table(file, add_files=()):
    """Return eligible records and the file's predefined survey weight.

    A requested merge MUST be many-to-one. This prevents accidentally
    multiplying respondents/births and silently corrupting estimates.
    """
    _dataset(file)
    df = data[file]
    added = set()
    for other in add_files:
        if other == file or other in added:
            continue
        _dataset(other)
        if (file, other) not in JOINS:
            choices = [right for left, right in JOINS if left == file]
            raise ValueError(f"Cannot join {file} to {other}; available: {choices}")
        keys, other_keys = JOINS[(file, other)]
        right = data[other].rename(
            columns={c: f"{other}_{c}" for c in data[other].columns if c not in other_keys}
        ).rename(columns=dict(zip(other_keys, keys)))
        df = df.merge(right, on=keys, how="left", validate="m:1")
        added.add(other)

    w = WEIGHT[file]
    if w not in df.columns:
        weight_file = "wm" if w == "wmweight" else "hh"
        if (file, weight_file) not in JOINS:
            raise ValueError(f"Missing {w} for {file}; no supported source join")
        keys, other_keys = JOINS[(file, weight_file)]
        right = data[weight_file][other_keys + [w]].rename(
            columns=dict(zip(other_keys, keys))
        )
        df = df.merge(right, on=keys, how="left", validate="m:1")

    weights = pd.to_numeric(df[w], errors="coerce")
    return df.loc[weights.gt(0)].copy(), w


def prepare(file, filter="", add_files=()):
    df, w = get_table(file, add_files)
    if filter:
        # Keep existing pandas query behavior. Do not accept untrusted filter
        # expressions from unknown users without reviewing/sandboxing them.
        if any(token in filter for token in ("@", "__", "`", ";")):
            raise ValueError("Filter contains unsupported syntax (@, __, backticks, ;)")
        df = df.query(filter)
    return df, w


def _check_column(df, name):
    if name not in df.columns:
        close = difflib.get_close_matches(name, list(df.columns), n=5, cutoff=0.5)
        raise KeyError(f"Column {name!r} not found. Similar columns: {close}")


def friendly_errors(func):
    """Give recoverable, explicit tool errors to a small language model."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as exc:
            return f"ERROR ({type(exc).__name__}): {exc}. Correct the tool arguments; do not repeat them unchanged."
    return wrapper


# ---------------------------------------------------------------------------
# Tool 1: discover the survey variables
# ---------------------------------------------------------------------------
@tool
@friendly_errors
def search_variables(query: str, file: str = "") -> str:
    """Find MICS variables by meaning; optionally restrict to one file.

    Required: query='child still alive'. Optional: file='bh'.
    Results show separate file and variable arguments to use in other tools.
    """
    if file:
        _dataset(file)
        docs = vector_store.similarity_search(query, k=8, filter={"file": file})
    else:
        docs = vector_store.similarity_search(query, k=8)
    out = []
    for d in docs:
        source = d.metadata.get("file", "")
        variable = d.metadata.get("variable", "")
        text = d.page_content
        match_label = re.search(r"^label:\s*(.*)$", text, flags=re.M | re.I)
        match_values = re.search(r"^values:\s*(.*)$", text, flags=re.M | re.I)
        desc = match_label.group(1).strip() if match_label else "(no label)"
        values = match_values.group(1).strip()[:160] if match_values else ""
        out.append(f"file={source!r}; variable={variable!r}; label={desc!r}; values={values}")
    return "\n".join(out) if out else "No matching variables. Try different keywords."


# ---------------------------------------------------------------------------
# Tool 2: inspect codes before calculating
# ---------------------------------------------------------------------------
@tool
@friendly_errors
def show_values(file: str, variable: str) -> str:
    """Show actual value codes, SPSS labels and unweighted counts.

    Example: show_values(file='bh', variable='BH5'). Do not supply 'bh.BH5'
    unless you mean the same file; the prefix is removed automatically.
    """
    variable = _column_name(file, variable)
    df, _ = get_table(file)
    _check_column(df, variable)
    counts = df[variable].value_counts(dropna=False)
    title = f"file={file}; variable={variable}; unweighted n={len(df):,}"
    if len(counts) > 35:
        # Don't overload a 1.7B model with hundreds of distinct dates/ages.
        coded = value_labels(variable, file)
        if coded:
            entries = [f"{c} = {meaning}: {counts.get(c, 0):,} rows" for c, meaning in coded.items()]
            return title + "\n" + "\n".join(entries[:40]) + f"\nDistinct observed values: {len(counts)}"
        return title + f"\nNumeric/continuous variable with {len(counts)} distinct values; " \
            f"non-null n={df[variable].notna().sum():,}. Check its definition before filtering."
    return title + "\n" + "\n".join(
        f"{code} = {label(variable, code, file)}: {count:,} rows"
        for code, count in counts.sort_index().items()
    )


def _percent_result(file, variable, codes, by="", filter="", add_files=()):
    """Shared deterministic calculator for agent and notebook use."""
    variable = _column_name(file, variable)
    df, weight = prepare(file, filter, add_files)
    _check_column(df, variable)
    if not codes:
        raise ValueError("codes must contain at least one confirmed value code")
    missing_codes = _missing_codes(variable, file)
    if any(c in missing_codes for c in codes):
        raise ValueError(f"Outcome codes {codes} include missing/DK response codes {missing_codes}")
    df = df.loc[df[variable].notna() & ~df[variable].isin(missing_codes)].copy()
    if df.empty:
        raise ValueError("No valid records remain after weights, filter and missing-code exclusions")
    if not df[variable].isin(codes).any():
        actual = list(df[variable].dropna().unique()[:15])
        raise ValueError(f"No records match codes={codes}. Available examples: {actual}")
    df["_outcome_flag"] = df[variable].isin(codes).astype(float)

    meanings = [f"{code}={label(variable, code, file)}" for code in codes]
    header = (f"Weighted % for file={file}, variable={variable}, "
              f"selected codes {codes} ({', '.join(meanings)}), weight={weight}"
              f"; filter={filter or '(none)'}")
    groups = [("Total", df)]
    if by:
        _check_column(df, by)
        grouped = df[df[by].notna()]
        groups += [(str(label(by, g, file)), subset)
                   for g, subset in grouped.groupby(by, sort=True)]
        missing_group = len(df) - len(grouped)
        if missing_group:
            header += f"\nNote: {missing_group:,} records have missing group values; included in Total only."
    rows = []
    for name, subset in groups:
        if subset.empty:
            continue
        pct = 100 * np.average(subset["_outcome_flag"], weights=subset[weight])
        warning = "; fewer than 25 records" if len(subset) < 25 else ""
        rows.append(f"{name}: {pct:.1f}% (unweighted n={len(subset):,}{warning})")
    if not rows:
        raise ValueError("No nonempty groups available")
    return header + "\n" + "\n".join(rows)


# Keep your original tool callable directly from the notebook for debugging.
@tool
@friendly_errors
def weighted_percent(file: str, variable: str, codes: list[float], by: str = "",
                     filter: str = "", add_files: list[str] = []) -> str:
    """Weighted percentage with explicit joined-column syntax; notebook/advanced use.

    Example: file='bh', variable='BH5', codes=[2],
    by='wm_windex5', add_files=['wm'].
    """
    return _percent_result(file, variable, codes, by, filter, add_files)


# Tool 3: same calculation, but the model needn't construct joins/prefixed names.
@tool
@friendly_errors
def analyze_percentage(file: str, variable: str, codes: list[float],
                       group_file: str = "", group_variable: str = "", filter: str = "") -> str:
    """Calculate a survey-weighted percentage, optionally grouped by another file.

    Required: file='bh', variable='BH5', codes=[2]. For wealth quintile:
    group_file='wm', group_variable='windex5'. Joins and weights are automatic.
    Provide RAW variable names (no hh. or wm_ prefix). Verify codes first.
    """
    variable = _column_name(file, variable)
    if bool(group_file) != bool(group_variable):
        raise ValueError("Provide BOTH group_file and group_variable, or neither")
    if group_file:
        _dataset(group_file)
        group_variable = _column_name(group_file, group_variable)
        if group_file == file:
            by, add_files = group_variable, []
        else:
            if (file, group_file) not in JOINS:
                raise ValueError(f"No supported join from {file} to {group_file}")
            by, add_files = f"{group_file}_{group_variable}", [group_file]
    else:
        by, add_files = "", []
    return _percent_result(file, variable, codes, by, filter, add_files)


# Preserve your existing advanced analysis tools (not exposed to the small
# model by default because six complex tool schemas made it loop repeatedly).
@tool
@friendly_errors
def weighted_mean(file: str, variable: str, by: str = "", filter: str = "",
                  add_files: list[str] = []) -> str:
    """Survey-weighted mean of a numeric variable, optionally by another column."""
    variable = _column_name(file, variable)
    df, w = prepare(file, filter, add_files)
    _check_column(df, variable)
    missing = _missing_codes(variable, file)
    df = df.loc[df[variable].notna() & ~df[variable].isin(missing)]
    if df.empty:
        raise ValueError("No valid values for weighted mean")
    groups = [("Total", df)]
    if by:
        _check_column(df, by)
        groups += [(str(label(by, group, file)), subset)
                   for group, subset in df.groupby(by)]
    result = [f"Weighted mean: file={file}, variable={variable}, weight={w}"]
    for name, subset in groups:
        result.append(f"{name}: {np.average(pd.to_numeric(subset[variable]), weights=subset[w]):.2f} "
                      f"(unweighted n={len(subset):,})")
    return "\n".join(result)


@tool
@friendly_errors
def crosstab(file: str, row: str, column: str, filter: str = "",
             add_files: list[str] = []) -> str:
    """Survey-weighted row-percentage crosstabulation of two categorical columns."""
    df, w = prepare(file, filter, add_files)
    _check_column(df, row)
    _check_column(df, column)
    df = df.loc[df[row].notna() & df[column].notna()]
    if df.empty:
        raise ValueError("No valid records for crosstab")
    tab = pd.crosstab(df[row], df[column], values=df[w], aggfunc="sum", normalize="index") * 100
    tab["unweighted n"] = df.groupby(row).size().reindex(tab.index)
    tab.index = [label(row, i, file) for i in tab.index]
    tab.columns = [label(column, i, file) if i != "unweighted n" else i for i in tab.columns]
    return tab.round(1).to_string()


@tool
@friendly_errors
def compare_models(file: str, outcome: str, outcome_codes: list[float],
                   predictors: list[str], filter: str = "", add_files: list[str] = []) -> str:
    """Exploratory predictive models (unweighted), comparing AUC/recall and other metrics.

    NOT a survey-design-valid prevalence or inference analysis.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    outcome = _column_name(file, outcome)
    df, _ = prepare(file, filter, add_files)
    _check_column(df, outcome)
    for feature in predictors:
        _check_column(df, feature)
    df = df.loc[df[outcome].notna() & ~df[outcome].isin(_missing_codes(outcome, file))]
    if df.empty:
        raise ValueError("No labeled outcome rows")
    y = df[outcome].isin(outcome_codes).astype(int)
    if y.nunique() != 2:
        raise ValueError("Outcome has only one class after filtering")
    X = df[predictors]
    categorical = [col for col in predictors if value_labels(col, file)]
    numeric = [col for col in predictors if col not in categorical]
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore", sparse_output=False)), categorical),
    ])
    train, test = next(GroupShuffleSplit(test_size=0.2, random_state=42).split(X, y, df["HH1"]))
    models = {
        "logistic regression": LogisticRegression(max_iter=2000),
        "random forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=42),
        "gradient boosting": HistGradientBoostingClassifier(random_state=42),
    }
    rows = []
    for name, estimator in models.items():
        fitted = make_pipeline(prep, estimator)
        fitted.fit(X.iloc[train], y.iloc[train])
        predicted = fitted.predict(X.iloc[test])
        scores = fitted.predict_proba(X.iloc[test])[:, 1]
        true = y.iloc[test]
        rows.append({
            "model": name,
            "AUC": roc_auc_score(true, scores),
            "accuracy": accuracy_score(true, predicted),
            "precision": precision_score(true, predicted, zero_division=0),
            "recall": recall_score(true, predicted, zero_division=0),
            "F1": f1_score(true, predicted, zero_division=0),
        })
    return (f"Exploratory, unweighted models on {len(df):,} rows, positive outcome "
            f"{y.mean() * 100:.1f}%. Test n={len(test):,}.\n" +
            pd.DataFrame(rows).set_index("model").round(3).to_string())


# Restrict the autonomous 1.7B agent to three focused tools.
# Advanced tools are still directly available from the notebook with .invoke.
# To enable them for a larger/more reliable model, append them to this list.
tools = [search_variables, show_values, analyze_percentage]

SYSTEM_PROMPT = """You are a cautious analyst of Pakistan (Sindh) MICS 2018-19 microdata.
Use survey data and tool outputs, NEVER guessed variables or numerical results.

File codes: bh=birth history (one row per birth); wm=woman aged 15-49;
hh=household; hl=household member; mn=man; ch=under-5 child;
fs=child 5-17; mm=woman's sibling; tn=mosquito net.

You have ONLY THREE TOOLS:
1. search_variables(query, file=''): find variables. Always supply 'query'.
   For a named file, use file='bh' or file='wm' to narrow results.
   Each result gives separate file and variable fields; do not confuse them.
2. show_values(file, variable): inspect actual SPSS code meanings and counts.
   Correct example: show_values(file='bh', variable='BH5').
   Never put 'bh.' or 'hh.' into the variable argument.
3. analyze_percentage(file, variable, codes, group_file='', group_variable='', filter=''):
   Python automatically selects weight and joins a grouping file.
   Example: analyze_percentage(file='bh', variable='BH5', codes=[2],
                               group_file='wm', group_variable='windex5').
   Do not pass 'by', 'add_files', 'hhweight' or any weight name.

MANDATORY WORKFLOW:
- Search variables for the requested outcome and grouping/time period if needed.
- FIRST call show_values for each categorical variable you will use; READ response.
- WAIT until the codes are known BEFORE calling analyze_percentage. Do not call
  show_values and analyze_percentage in the same batch.
- Confirm meaning of each code: for BH5 (Still alive), 1=YES/alive, 2=NO/died.
- Check that grouping values come from the correct file, not a similarly named variable.
- If the question specifies a period (e.g. births in the 5 years before survey),
  discover and VERIFY the correct date/age/period variable and filter. NEVER silently
  answer for all births instead. If uncertain, ask for clarification or say so.
- If a tool returns ERROR, correct its arguments once; do not repeat identical calls.
- Report EXACT weighted percentages and unweighted n from analysis tool, no mental math.
- The proportion of births whose children had died is NOT the standard under-five
  mortality rate. Do not equate them.
- Describe sources, filters, joins, and any limitation. Values based on <25 rows
  are unreliable. Missing values and nonresponse should not be assumed to mean NO.
- For a numerical question, do not answer until a calculation tool has returned data.
  If no calculation succeeds, state that no verified numeric answer is available.
Keep the final answer brief, faithful to the returned tool data and honest.
"""

ADVANCED_PROMPT = """
Additional advanced tools are available in this mode:
- weighted_mean(file, variable, by='', filter='', add_files=[]): weighted mean.
- crosstab(file, row, column, filter='', add_files=[]): weighted row percentages.
- compare_models(file, outcome, outcome_codes, predictors, filter='', add_files=[]):
  exploratory unweighted prediction; report AUC/recall. Not a population estimate.
For these tools, joined columns are named otherfile_variable, e.g. wm_windex5;
add_files=['wm'] joins women to birth history. Confirm variables before use.
Do not mistake the mean, percentage or classifier metrics for a causal effect.
"""


# ---------------------------------------------------------------------------
# Deterministic question-scope guard for time-limited birth-history questions
# ---------------------------------------------------------------------------
_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
_TIME_NUMBER = r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten)"


def _recent_birth_months(question: str):
    """Recognize explicit birth periods relative to survey/interview.

    Returns months (int) or None. Only handles recent *birth* windows, never
    general dates or unrelated questions. The check is intentionally narrow:
    other time-qualified analyses need their own validated time logic.
    """
    q = " ".join(question.lower().split())
    if not re.search(r"\b(?:born|birth|births)\b", q):
        return None

    pattern = re.compile(
        rf"\b(?P<modifier>last|past|previous|preceding)?\s*"
        rf"(?P<number>{_TIME_NUMBER})\s*"
        rf"(?P<unit>years?|months?)\b"
    )
    for hit in pattern.finditer(q):
        before = q[max(0, hit.start() - 35):hit.start()]
        after = q[hit.end():hit.end() + 80]
        # Require a clear relative period, not merely an age mentioned in a
        # question (such as 'children aged 5 years').
        relative = bool(hit.group("modifier")) or bool(
            re.search(r"\b(?:before|preceding|prior to)\s+(?:the\s+)?(?:survey|interview)\b", after)
        ) or bool(re.search(r"\b(?:last|past|previous|preceding|within)\s+(?:the\s+)?$", before))
        if not relative:
            continue
        raw_number = hit.group("number")
        amount = int(raw_number) if raw_number.isdigit() else _NUMBER_WORDS[raw_number]
        months = amount * 12 if hit.group("unit").startswith("year") else amount
        if 0 < months <= 600:
            return months
    return None


def _birth_period_predicate(months: int) -> str:
    """CMC: difference between interview and child birth dates, in months."""
    if not isinstance(months, int) or not (0 < months <= 600):
        raise ValueError("Birth lookback must be 1..600 months")
    return f"WDOI - BH4C >= 0 and WDOI - BH4C < {months}"


def _combine_required_filter(proposed_filter: str, required_filter: str) -> str:
    """Enforce the verified CMC birth window independently of an LLM filter.

    The LLM sometimes invents expressions like
        bh.WDOI >= 0 and bh.BH4C <= 5
    Both the dataset prefix and the logic are wrong. If the model-supplied
    filter refers *only* to CMC date fields, discard it and use the verified
    Python-generated 0..N-1 month window. This is intentional: appending the
    verified condition would still leave its invalid condition in place.

    Other, non-date restrictions are preserved (and joined with AND). If the
    model mixes date and non-date logic, fail closed: do not silently drop a
    genuine additional condition such as the child's sex or residence.
    """
    proposed = (proposed_filter or "").strip()
    if not proposed:
        return required_filter

    # Pandas .query() uses bare columns for the primary dataframe, not bh.X.
    proposed = re.sub(r"\bbh\.(?=[A-Za-z_]\w*\b)", "", proposed)
    if proposed == required_filter or required_filter in proposed:
        # Still reject extra model-invented date logic alongside the correct
        # window; using the exact canonical predicate is safest.
        if proposed == required_filter:
            return required_filter

    identifiers = re.findall(r"\b[A-Za-z_]\w*\b", proposed)
    date_fields = {"WDOI", "BH4C"}
    if date_fields.intersection(identifiers):
        if all(identifier in date_fields | {"and", "or", "not"}
               for identifier in identifiers):
            return required_filter
        raise ValueError(
            "Cannot safely combine a model-proposed date filter with other "
            "conditions. Leave the filter blank for the verified birth "
            "period, or provide ONLY independent non-date conditions."
        )

    # Do not send dotted dataframe prefixes to pandas query: they are not
    # column names, and can silently lead the model into repeated tool errors.
    if re.search(r"\b[A-Za-z_]\w*\.[A-Za-z_]\w*", proposed):
        raise ValueError("Use raw columns (e.g. HH6), not file.column in filters")

    return f"({proposed}) and ({required_filter})"


def _agent_with_birth_scope(months: int):
    """Create a per-question agent with a guarded calculation tool.

    The scoped tool keeps the same public name/schema as analyze_percentage,
    but Python (not the LLM) adds the mandatory birth-period filter. It is
    local to this invocation; ordinary and later questions are unaffected.
    """
    required_filter = _birth_period_predicate(months)

    @tool("analyze_percentage")
    @friendly_errors
    def scoped_analyze_percentage(
        file: str,
        variable: str,
        codes: list[float],
        group_file: str = "",
        group_variable: str = "",
        filter: str = "",
    ) -> str:
        """Survey-weighted percentage, optionally grouped by a second file.

        Required: file, variable, codes; optional group_file, group_variable,
        filter. The birth lookback is enforced automatically in Python.
        Leave filter='' unless there is a separate non-date restriction.
        DO NOT try to calculate months or include WDOI/BH4C in a filter.
        Example: file='bh', variable='BH5', codes=[2], group_file='wm',
        group_variable='windex5'.
        """
        if file != "bh":
            raise ValueError(
                "This question refers to births before the survey. Use file='bh' "
                "(one row per birth) so the verified date variables can be used."
            )
        needed = {"WDOI", "BH4C"}
        missing = needed.difference(data["bh"].columns)
        if missing:
            raise ValueError(f"Cannot enforce the requested birth period; missing {sorted(missing)}")
        return analyze_percentage.invoke({
            "file": file,
            "variable": variable,
            "codes": codes,
            "group_file": group_file,
            "group_variable": group_variable,
            "filter": _combine_required_filter(filter, required_filter),
        })

    scoped_tools = [scoped_analyze_percentage if t.name == "analyze_percentage" else t for t in tools]
    context = (
        f"\nMANDATORY QUESTION SCOPE: The question limits births to the "
        f"{months} months before each woman's interview. This is enforced "
        f"by the Python analyze_percentage tool using WDOI and BH4C. "
        f"Leave the tool's filter argument EMPTY for the birth window; "
        f"do not generate a birth-date filter yourself. "
        f"You must use file='bh' and report ONLY the filtered results. "
        f"Never use an all-birth percentage.\n"
    )
    advanced_mode = any(t.name == "compare_models" for t in tools)
    prompt = SYSTEM_PROMPT + context + (ADVANCED_PROMPT if advanced_mode else "")
    return create_agent(llm, tools=scoped_tools, system_prompt=prompt)


def configure_agent(advanced: bool = False):
    """Rebuild the agent. Basic mode is recommended for Qwen 3:1.7b.

    Set advanced=True only for means, crosstabs or prediction questions;
    these extra tool choices make a small model less reliable.
    """
    global agent, tools
    tools = [search_variables, show_values, analyze_percentage]
    if advanced:
        tools += [weighted_mean, crosstab, compare_models]
    prompt = SYSTEM_PROMPT + (ADVANCED_PROMPT if advanced else "")
    agent = create_agent(llm, tools=tools, system_prompt=prompt)
    return agent


configure_agent(advanced=False)


def ask(question: str, recursion_limit: int = 16):
    """Run the agent, display tool traces, and enforce explicit recent-birth scope.

    For recognizable questions like 'children born in the 5 years before the
    survey', Python ensures every calculation uses the birth CMC window, even
    if the small language model forgets to pass a filter. This guard covers
    recent birth-history questions only; other date/scope constraints still
    require human review. Returns tool results and answer.
    """
    measurements = []
    last_answer = ""
    months = _recent_birth_months(question)
    active_agent = agent
    if months is not None:
        required_filter = _birth_period_predicate(months)
        print(f"Enforcing birth-period filter: {required_filter}", flush=True)
        active_agent = _agent_with_birth_scope(months)
    try:
        for update in active_agent.stream(
            {"messages": [{"role": "user", "content": question}]},
            stream_mode="updates",
            config={"recursion_limit": recursion_limit},
        ):
            for output in update.values():
                for message in output.get("messages", []):
                    calls = getattr(message, "tool_calls", None) or []
                    for call in calls:
                        print(f"-> {call['name']}({call['args']})", flush=True)
                    if getattr(message, "type", "") == "tool":
                        content = str(message.content)
                        print(f"<- {message.name}: {content}", flush=True)
                        if message.name == "analyze_percentage" and not content.startswith("ERROR"):
                            measurements.append(content)
                    elif getattr(message, "type", "") == "ai" and message.content:
                        last_answer = str(message.content)
    except GraphRecursionError:
        print("Agent reached its step limit. Check the tool trace above; "
              "don't treat an unfinished response as a result.")

    print("\n--- Actual calculation tool outputs (check analytical scope) ---")
    if measurements:
        for result in measurements:
            print(result)
    else:
        print("No successful analyze_percentage call in this run.")
    print("\n--- Model summary (verify against tool outputs) ---")
    if not measurements:
        print("No verified numerical answer: the calculation tool did not complete.")
    else:
        print(last_answer or "No completed model answer.")
    return {"verified_calculations": measurements, "model_summary": last_answer,
            "enforced_birth_months": months}
