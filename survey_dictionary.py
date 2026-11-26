"""Structure workbook for a MICS survey: files, joins and every variable with who answered it.

In your notebook, after loading a survey's files into `data` and `meta` (dicts by file name):

    from survey_dictionary import survey_dictionary
    variables = survey_dictionary('Sindh', data, meta)

It saves `dictionaries/Sindh_structure.xlsx` (sheets: README, Files, Relationships, Variables) and
returns the Variables table. build_index.py uses that table so the agent knows who was asked each
question. Only counts, names and labels are written: no survey records.
"""
import os

import pandas as pd

# ---- MICS file structure (shared with agent_tool.py) ----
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
    ('fs', 'wm'): (['HH1', 'HH2', 'FS4'], W),     # child 5-17 -> mother/caretaker's interview
    ('bh', 'ch'): (['HH1', 'HH2', 'BH8'], W),     # birth -> that child's under-5 record
}
FILE_INFO = {  # file: (one row is, unique key, who is in it)
    'hh': ('Household', 'HH1 + HH2', 'All sampled households'),
    'hl': ('Household member', 'HH1 + HH2 + HL1', 'All members of completed households'),
    'wm': ('Woman age 15-49', 'HH1 + HH2 + LN', 'Women 15-49 listed in the household'),
    'mn': ('Man age 15-49', 'HH1 + HH2 + LN', 'Men 15-49 in households selected for the men\'s questionnaire'),
    'bh': ('Live birth (to a woman 15-49)', 'HH1 + HH2 + LN + BHLN',
           'All live births reported by interviewed women, including children who have died'),
    'mm': ('Sibling of a woman 15-49', 'HH1 + HH2 + LN + MMLN', 'Siblings reported by interviewed women'),
    'ch': ('Child under 5', 'HH1 + HH2 + LN', 'Children 0-4 listed in the household'),
    'fs': ('Child age 5-17', 'HH1 + HH2 + LN', 'One randomly selected child 5-17 per household'),
    'tn': ('Mosquito net', 'HH1 + HH2 + TNLN', 'Nets in completed households'),
}
KEYS = {'HH1', 'HH2', 'HL1', 'LN', 'BHLN', 'MMLN', 'TNLN', 'UF4', 'FS4', 'BH8', 'HL14', 'HL18', 'HL20'}
DESIGN = {'PSU', 'stratum', 'HH1'}


def completed(df, file):
    """Rows with a completed interview (weight > 0). Files without their own weight: all rows."""
    w = WEIGHT.get(file)
    return df[df[w] > 0] if w in df.columns else df


def _answered(s):
    """Non-missing; for text columns an empty string counts as missing."""
    ok = s.notna()
    if s.dtype == object:
        ok &= s.astype(str).str.strip() != ''
    return ok


def _codes(labels, limit=300):
    text = '; '.join(f"{k:g}={v}" if isinstance(k, float) else f"{k}={v}" for k, v in labels.items())
    return text if len(text) <= limit else text[:limit] + ' ...'


def survey_dictionary(name, data, meta, folder='dictionaries'):
    """Write the structure workbook for one survey and return its Variables table."""
    files, links, variables = [], [], []
    for f, df in data.items():
        done = completed(df, f)
        unit, key, who = FILE_INFO.get(f, (f, '', ''))
        w = WEIGHT.get(f, '')
        files.append({'File': f'{f}.sav', 'One row is': unit, 'Records': len(df),
                      'Completed interviews': len(done), 'Unique key': key,
                      'Weight to use': w + ('' if w in df.columns else ' (from the women\'s file)' if w == 'wmweight'
                                            else ' (from the household file)'),
                      'Who is in it': who, 'Variables': df.shape[1]})
        labels, codes = meta[f].column_names_to_labels, meta[f].variable_value_labels
        for c in df.columns:
            ok = _answered(done[c])
            role = ('Weight' if c.lower().endswith('weight') else 'Key' if c in KEYS
                    else 'Survey design' if c in DESIGN else 'Data')
            variables.append({'File': f, 'Variable': c, 'Label': labels.get(c) or '', 'Role': role,
                              'Answered': int(ok.sum()), 'Out of': len(done),
                              'Answered %': round(100 * ok.mean(), 1) if len(done) else 0,
                              'Distinct values': int(done[c][ok].nunique()),
                              'Value labels': _codes(codes.get(c, {}))})
    for (f, other), (keys, other_keys) in JOINS.items():
        if f in data and other in data and set(keys) <= set(data[f].columns) \
                and set(other_keys) <= set(data[other].columns):
            right = data[other][other_keys].drop_duplicates().rename(columns=dict(zip(other_keys, keys)))
            matched = data[f][keys].merge(right, on=keys, how='inner').shape[0]
            links.append({'File': f'{f}.sav', 'Add': f'{other}.sav',
                          'Join keys': ' + '.join(k if k == o else f'{k} = {other}.{o}' for k, o in zip(keys, other_keys)),
                          'Records matched': f"{matched:,} of {len(data[f]):,}",
                          'In the agent': f"add_files=['{other}'] on file '{f}' (columns get the prefix {other}_)"})
    readme = pd.DataFrame({name: [
        f'{name}: data structure and relationships',
        'Files - one row per data file: what one record is, key, weight, who is in it.',
        'Relationships - how files join (the same joins the agent uses), checked against the data.',
        'Variables - every variable with label, codes, and how many completed records answered it.',
        '"Answered" shows who was asked: a low % usually means the question was only asked of a subgroup.',
        'Built from the survey files; contains no survey records. MICS data must not be redistributed.']})
    variables = pd.DataFrame(variables)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f'{name}_structure.xlsx')
    with pd.ExcelWriter(path, engine='openpyxl') as xl:
        for sheet, table in [('README', readme), ('Files', pd.DataFrame(files)),
                             ('Relationships', pd.DataFrame(links)), ('Variables', variables)]:
            table.to_excel(xl, sheet_name=sheet, index=False)
            ws = xl.sheets[sheet]
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col[:200])
                ws.column_dimensions[col[0].column_letter].width = min(max(width + 2, 8), 70)
            ws.freeze_panes = 'A2'
    print(f"Saved {path}: {len(files)} files, {len(links)} joins, {len(variables):,} variables")
    return variables