"""Word report for one survey's zero-dose analysis (and any comparisons that include it).

In the app: the "Report" tab. In a notebook, after run_country(...):

    from report import make_report
    make_report(sindh)                                   # -> reports/Sindh_zero_dose_report_<date>.docx
    make_report(sindh, comparisons=[comparison_af])      # + the Sindh vs Afghanistan comparison

The report holds percentages, model results, charts and plain-language summaries: no survey records.
"""
import os
import re
from datetime import date

try:
    from docx import Document  # type: ignore[import-not-found]
    from docx.shared import Inches, Pt, RGBColor  # type: ignore[import-not-found]
except ImportError as exc:
    raise ImportError("Word report support requires the 'python-docx' package. Install it with 'pip install python-docx'.") from exc

import zero_dose_pipeline as zp

GREY = RGBColor(0x66, 0x66, 0x66)


def _text(doc, markdown):
    """Paragraphs and '- ' bullets with **bold**, from the summaries' simple markdown."""
    for line in markdown.split('\n'):
        line = line.strip()
        if not line:
            continue
        bullet = line.startswith('- ')
        p = doc.add_paragraph(style='List Bullet' if bullet else None)
        for i, part in enumerate(re.split(r'\*\*', line[2:] if bullet else line)):
            p.add_run(part).bold = i % 2 == 1


def _note(doc, text):
    run = doc.add_paragraph().add_run(text)
    run.italic, run.font.size, run.font.color.rgb = True, Pt(8.5), GREY


def _chart(doc, path, guide):
    if os.path.exists(path):
        doc.add_picture(path, width=Inches(6.5))
        _note(doc, f"How to read: {guide}")


def _table(doc, df):
    df = df.reset_index() if df.index.name else df
    t = doc.add_table(rows=1, cols=len(df.columns))
    t.style = 'Light Grid Accent 1'
    for cell, name in zip(t.rows[0].cells, df.columns):
        cell.text = str(name)
    for row in df.itertuples(index=False):
        cells = t.add_row().cells
        for cell, v in zip(cells, row):
            cell.text = (f"{v:,}" if isinstance(v, int) else f"{v:.3f}" if isinstance(v, float) else str(v))
    for row in t.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(8.5)
    doc.add_paragraph()


def _odds_table(t):
    import pandas as pd
    return pd.DataFrame({'Indicator': t['indicator'],
                         'Odds ratio (95% CI)': [zp.odds_text(o, lo, hi)
                                                 for o, lo, hi in zip(t['odds_ratio'], t['ci_low'], t['ci_high'])],
                         'p-value': [f"{p:.3f}" for p in t['p_value']], 'Note': t['note']})


def make_report(res, comparisons=(), folder='reports'):
    """Write the Word report for one survey; returns the file's path."""
    S, name = res['settings'], res['name']
    text = res.get('text') or zp.summaries(res)
    charts = os.path.join('figures', name)
    if not os.path.exists(os.path.join(charts, '4_direction.png')):      # run without charts: make them now
        show, zp.SHOW_CHARTS = zp.SHOW_CHARTS, False
        zp.country_charts(res)
        zp.SHOW_CHARTS = show

    doc = Document()
    doc.styles['Normal'].font.name = 'Calibri'
    doc.styles['Normal'].font.size = Pt(10.5)
    for section in doc.sections:
        section.left_margin = section.right_margin = Inches(0.9)

    doc.add_heading(f"Zero-dose children: {S['survey']}", 0)
    _note(doc, f"Analysis of MICS microdata, {date.today():%d %B %Y}. Survey-weighted estimates.")
    doc.add_heading('Key findings', 1)
    _text(doc, text['headline'])
    _text(doc, text['where'])
    _note(doc, text['caution'])

    doc.add_heading('1. Where are the zero-dose children?', 1)
    _chart(doc, os.path.join(charts, '1_zero_dose_by_wealth_region.png'), zp.CHART_GUIDE['1'])
    _text(doc, text['where'])

    doc.add_heading('2. Which indicators raise or lower the chance of being zero-dose?', 1)
    _chart(doc, os.path.join(charts, '4_direction.png'), zp.CHART_GUIDE['4'])
    _text(doc, text['models'])

    doc.add_heading('3. How the indicators relate to zero-dose and to each other', 1)
    _chart(doc, os.path.join(charts, '5_correlation.png'), zp.CHART_GUIDE['5'])
    _text(doc, text['correlation'])

    doc.add_heading('4. Which indicators help most to spot zero-dose children?', 1)
    _chart(doc, os.path.join(charts, '3_ml_importance.png'), zp.CHART_GUIDE['3'])
    _text(doc, text['ml'])

    doc.add_heading('5. Detailed results', 1)
    _chart(doc, os.path.join(charts, '2_odds_ratios.png'), zp.CHART_GUIDE['2'])
    doc.add_heading('Model size and performance', 2)
    _table(doc, res['summary'])
    doc.add_heading('Model 1: children 12-35 months, background indicators', 2)
    _table(doc, _odds_table(res['or_1']))
    doc.add_heading('Model 2: children 12-23 months, + pregnancy and delivery care', 2)
    _table(doc, _odds_table(res['or_2']))

    for c in comparisons:
        a, b = c['countries']
        doc.add_heading(f"Comparison: {a} vs {b} ({c['what']})", 1)
        _chart(doc, os.path.join('figures', 'comparison', f"odds_ratios_{a}_vs_{b}_{c['outcome']}.png"),
               zp.CHART_GUIDE['compare'])
        _text(doc, c.get('text') or zp.compare_summary(c))
        doc.add_heading('Zero-dose cases in each model', 2)
        _table(doc, c['cases'])
        doc.add_heading('Transfer test', 2)
        _table(doc, c['transfer'])

    doc.add_heading('About this analysis', 1)
    _text(doc, "\n".join([
        "- **Zero-dose (main measure)**: a child aged 12-35 months with no routine vaccine recorded on the "
        "vaccination card and none reported by the mother (BCG, pentavalent, pneumococcal, measles and, where "
        "asked, rotavirus). Polio and campaign doses are not counted.",
        "- **Standard zero-dose measure**: no first dose of the pentavalent (DTP-containing) vaccine, children "
        "12-23 months, by card or mother's report.",
        "- **Estimates** are survey-weighted; 95% confidence intervals allow for the cluster sample design.",
        "- **Models**: survey-weighted logistic regression (odds ratios) and gradient boosting (a machine-learning "
        "model tested on households it had not seen). Both use the same indicators.",
        "- **Pregnancy and delivery care** (antenatal visits, tetanus toxoid, place and attendant at birth) refer to "
        "the mother's last birth, so Model 2 covers children 12-23 months.",
        f"- **Data**: UNICEF MICS, {S['survey']}. The microdata are used under the MICS terms of use and are not "
        "included in this report.",
    ]))
    _note(doc, "Survey settings used: " + '; '.join(f"{k}: {v}" for k, v in zp._settings_row(name, S).items()
                                                      if k not in ('country', 'folder') and v))

    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{name}_zero_dose_report_{date.today():%Y-%m-%d}.docx")
    doc.save(path)
    print(f"Report saved: {path}")
    return path