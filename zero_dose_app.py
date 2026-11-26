"""The zero-dose app: run the analysis, compare surveys, download a Word report, add a survey. No code needed.

Practitioners: double-click Start.bat (Windows). The app opens in your browser at http://127.0.0.1:7860.
From a terminal:  python zero_dose_app.py
From a notebook:  %run -i zero_dose_app.py   (also shows results already computed in the notebook)
The code can sit in the project folder or in a subfolder such as src/ (then:  %run -i src/zero_dose_app.py).

Everything runs on this computer. Survey records are never sent anywhere.
"""
import json
import os
import sys
import time
import urllib.request

IN_NOTEBOOK = 'get_ipython' in globals()        # True when started with %run -i from a notebook
CODE_DIR = os.path.dirname(os.path.abspath(globals().get('__file__', 'zero_dose_app.py')))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)                 # so the imports below work when the code is in src/
if not IN_NOTEBOOK:
    import matplotlib
    matplotlib.use('Agg')                        # save charts without opening windows

import gradio as gr
import pandas as pd

import zero_dose_pipeline as zp
from report import make_report

if not IN_NOTEBOOK:
    os.chdir(zp.PROJECT_DIR)                     # the project folder (above src/): figures and reports go here

zp.SHOW_CHARTS = False
ALL_FILES = ('ch', 'wm', 'hh', 'hl', 'bh', 'fs', 'mn', 'mm', 'tn')
QA_MODEL = 'qwen2.5:7b'          # the local model for "Ask the data" (Ollama)
MAX_STEPS = 20                   # the Q&A agent stops after this many steps
OUTCOMES = {'Standard: no Penta1 (children 12-23 months)': 'zero_dose_penta',
            'No routine vaccine at all (children 12-35 months)': 'zero_dose'}
FIELDS = {  # settings field: (label, help text)
    'survey': ("Survey name", "Shown on charts and reports, e.g. 'Nepal MICS 2019'"),
    'card_vaccines': ("Vaccines on the card", "Codes from the IM6...D columns, separated by spaces"),
    'recall_vaccines': ("Mother's recall questions", "Usually IM14 IM20 IM22 IM24 IM26 (never polio or campaigns)"),
    'region': ("Region variable", "e.g. HH7 or division"),
    'region_name': ("Region word", "How regions are called in this country: province, division, region..."),
    'region_groups': ("Region groups (optional)", "Only if there are many regions, e.g. 'North: 1 2 3; South: 4 5'"),
    'mother_education': ("Mother's education", "File and variable, e.g. 'ch melevel' or 'wm welevel'"),
    'head_education': ("Household head's education (optional)", "Usually helevel"),
    'skilled_attendants': ("Skilled birth attendants", "MN19 columns for doctor, nurse, midwife..., e.g. MN19A MN19B"),
    'facility_codes': ("Health facility codes (optional)", "Place-of-delivery (MN20) codes, e.g. '21-39 76'. "
                                                           "Empty = 21-39 and 76"),
}

# ---- results of this session (in a notebook: also those already computed there) ----
RESULTS, COMPARISONS, AGENT_NS = {}, {}, None
if IN_NOTEBOOK:
    for _v in list(globals().values()):
        if isinstance(_v, dict) and {'name', 'or_1', 'summary'} <= _v.keys():
            RESULTS[_v['name']] = _v
        elif isinstance(_v, dict) and {'short', 'cases', 'transfer', 'countries'} <= _v.keys():
            COMPARISONS[(*_v['countries'], _v['outcome'])] = _v
    if 'agent' in globals():
        AGENT_NS = globals()


def _surveys():
    return list(dict.fromkeys(list(zp.SETTINGS) + list(RESULTS)))


def _result(name):
    """This session's results for a survey; runs the analysis the first time."""
    if name not in RESULTS:
        RESULTS[name] = zp.run_country(name)
    return RESULTS[name]


def _plain_error(e):
    return f"**Could not finish:** {e}" if str(e) else f"**Could not finish:** {type(e).__name__}"


# ---- tab: results for one survey ----
def _or_table(t):
    return pd.DataFrame({'indicator': t['indicator'],
                         'odds ratio (95% CI)': [zp.odds_text(o, lo, hi)
                                                 for o, lo, hi in zip(t['odds_ratio'], t['ci_low'], t['ci_high'])],
                         'p-value': t['p_value'], 'note': t['note']})


N_RESULT_OUTPUTS = 13


def show_results(name):
    if name not in RESULTS:
        return [f"**{name or 'No survey chosen'}** has not been analysed yet in this session. "
                "Click **Run analysis** (it takes 1-3 minutes)."] + [None] * (N_RESULT_OUTPUTS - 1)
    r = RESULTS[name]
    folder = os.path.join('figures', name)
    if not os.path.exists(os.path.join(folder, '4_direction.png')):
        zp.country_charts(r)
    text = r.get('text') or zp.summaries(r)

    def chart(file):
        path = os.path.join(folder, file)
        return path if os.path.exists(path) else None
    return [f"## {r['settings']['survey']}\n\n{text['headline']}\n\n*{text['caution']}*",
            chart('1_zero_dose_by_wealth_region.png'), text['where'],
            chart('4_direction.png'), text['models'],
            chart('5_correlation.png'), text['correlation'],
            chart('3_ml_importance.png'), text['ml'],
            chart('2_odds_ratios.png'), r['summary'].reset_index(), _or_table(r['or_1']), _or_table(r['or_2'])]


def app_run(name):
    if not name:
        return ["Choose a survey first."] + [gr.update()] * (N_RESULT_OUTPUTS - 1)
    try:
        RESULTS.pop(name, None)
        start = time.time()
        _result(name)
        for key in [k for k in COMPARISONS if name in k[:2]]:      # comparisons with the old run are out of date
            COMPARISONS.pop(key)
        print(f"{name}: done in {time.time() - start:.0f}s")
    except Exception as e:
        return [_plain_error(e)] + [gr.update()] * (N_RESULT_OUTPUTS - 1)
    return show_results(name)


# ---- tab: compare two surveys ----
def app_compare(a, b, outcome_label):
    if not a or not b or a == b:
        return ["Choose two different surveys."] + [None] * 5
    outcome = OUTCOMES[outcome_label]
    try:
        key = (a, b, outcome)
        if key not in COMPARISONS:
            COMPARISONS[key] = zp.compare(_result(a), _result(b), outcome=outcome)
        c = COMPARISONS[key]
    except Exception as e:
        return [_plain_error(e)] + [None] * 5
    chart = os.path.join('figures', 'comparison', f"odds_ratios_{a}_vs_{b}_{outcome}.png")
    (m1, t1), (m2, t2) = list(c['short'].items())
    return [f"## {a} vs {b}\n\n" + (c.get('text') or zp.compare_summary(c)),
            chart if os.path.exists(chart) else None, c['cases'],
            t1.reset_index().rename(columns={'indicator': m1}), t2.reset_index().rename(columns={'indicator': m2}),
            c['transfer']]


# ---- tab: Word report ----
def app_report(name, with_comparisons):
    if not name:
        return "Choose a survey first.", None
    try:
        res = _result(name)
        comps = [c for k, c in COMPARISONS.items() if name in k[:2]] if with_comparisons else []
        path = make_report(res, comps)
    except Exception as e:
        return _plain_error(e), None
    return (f"Report ready: **{os.path.basename(path)}** (also saved in the *reports* folder)"
            + (f", with {len(comps)} comparison(s)." if comps else ".")), path


# ---- tab: add or edit a survey ----
def app_folders():
    return gr.update(choices=zp.survey_folders())


def app_detect(name, folder):
    name, folder = (name or '').strip(), (folder or '').strip()
    if not name or not folder:
        return ["Type a short name and choose the folder first."] + [gr.update()] * len(FIELDS)
    try:
        data, meta = zp.load_survey(folder)
        S, notes = zp.detect_settings(name, data, meta, folder)
    except Exception as e:
        return [f"**Could not read the survey files:** {e}"] + [gr.update()] * len(FIELDS)
    row = zp._settings_row(name, S)
    notes = [n.replace('Problem:', '**Problem:**').replace('Check:', '**Check:**') for n in notes]
    return (["### Suggested settings for " + name + "\nCheck the notes and the boxes below, then click **Save**.\n\n"
             + "\n".join(f"- {n}" for n in notes)] + [row[f] for f in FIELDS])


def app_load_saved(name):
    if name not in zp.SETTINGS:
        return [gr.update()] * (3 + len(FIELDS))
    row = zp._settings_row(name, zp.SETTINGS[name])
    return [name, row['folder'], f"Editing the saved settings for **{name}**. Change a box, then click **Save**."] + \
        [row[f] for f in FIELDS]


def app_save(name, folder, *values):
    name, folder = (name or '').strip(), (folder or '').strip()
    keep = [gr.update()] * 6
    if not name:
        return ["**Not saved:** type a short name for the survey."] + keep
    try:
        S = zp._parse_settings(dict(zip(FIELDS, values), country=name, folder=folder))
    except ValueError as e:
        return [f"**Not saved:** {e}"] + keep
    zp.save_settings(name, S)
    RESULTS.pop(name, None)                     # settings changed: the analysis must be run again
    warn = "" if os.path.isdir(zp.find_file(folder)) else f"\n\n**Check:** the folder '{folder}' was not found on this computer."
    lists = [gr.update(choices=_surveys(), value=name)] + [gr.update(choices=_surveys())] * 4 + \
        [gr.update(choices=list(zp.SETTINGS))]
    return [f"Saved. **{name}** is now in the survey lists: open **Results** and click **Run analysis**.{warn}"] + lists


# ---- tab: ask the data (optional; needs Ollama and the Q&A packages) ----
QA_HELP = ("Q&A is optional and needs two things on this computer:\n"
           "1. The Q&A packages: double-click **Install_QA.bat** in the project folder (once).\n"
           "2. Ollama (https://ollama.com): install it, then run `ollama pull {model}` once in a terminal.\n\n"
           "Then restart the app.")


def app_start_qa(name, model):
    global AGENT_NS
    try:
        from langchain.chat_models import init_chat_model
        import faiss, langchain_community, langchain_huggingface  # noqa: F401  (checks they are installed)
    except ImportError:
        return QA_HELP.format(model=model)
    try:
        tags = json.load(urllib.request.urlopen('http://127.0.0.1:11434/api/tags', timeout=3))
    except Exception:
        return "**Ollama is not running.** Open the Ollama app (or install it from https://ollama.com) and try again."
    if not any(m['name'] in (model, f"{model}:latest") for m in tags.get('models', [])):
        return f"**The model {model} is not on this computer.** Run `ollama pull {model}` once in a terminal, then try again."
    try:
        S = zp.SETTINGS[name]
        present = {f.lower() for f in os.listdir(zp.find_file(S['folder']))}
        data, meta = zp.load_survey(S['folder'], [f for f in ALL_FILES if f'{f}.sav' in present])
        ns = {'__name__': 'qa', 'data': data, 'meta': meta, 'SURVEY_NAME': name, 'SETTINGS': zp.SETTINGS,
              'llm': init_chat_model(f"ollama:{model}", temperature=0)}
        for script in ('build_index.py', 'agent_tool.py'):
            path = os.path.join(CODE_DIR, script)
            ns['__file__'] = path
            exec(compile(open(path, encoding='utf-8').read(), path, 'exec'), ns)
    except Exception as e:
        return _plain_error(e)
    AGENT_NS = ns
    return f"Q&A is ready for **{S['survey']}** ({len(data)} files). Ask a question below."


def ask_app(question):
    if AGENT_NS is None:
        yield "Start Q&A first (above)."
        return
    from langgraph.errors import GraphRecursionError
    steps, answer, start = [], '', time.time()
    AGENT_NS.get('_failed_calls', {}).clear()       # fresh retry counts for each question
    yield "Working on it... a local model on a laptop can take a few minutes."
    try:
        history = AGENT_NS.get('CONVERSATION', [])  # earlier questions, so follow-ups work
        for update in AGENT_NS['agent'].stream({"messages": history + [{"role": "user", "content": question}]},
                                               config={"recursion_limit": MAX_STEPS}, stream_mode="updates"):
            for change in update.values():
                for m in (change or {}).get("messages", []) if isinstance(change, dict) else []:
                    if getattr(m, "tool_calls", None):
                        steps += [f"- `{c['name']}` {str(c['args'])[:150]}" for c in m.tool_calls]
                    elif m.type == "tool" and str(m.content).startswith("ERROR"):
                        steps.append("  - that step failed; the model is trying again")
                    elif m.type == "ai" and m.text:
                        answer = m.text
            yield f"Working on it... ({time.time() - start:.0f}s)\n\n**Steps so far**\n" + "\n".join(steps)
        if answer and 'remember' in AGENT_NS:
            AGENT_NS['remember'](question, answer)
    except GraphRecursionError:
        answer = f"Stopped after {MAX_STEPS} steps without an answer. Try a simpler or more specific question."
    except Exception as e:
        answer = f"Something went wrong: {e}"
    yield (f"{answer or 'No answer was returned.'}\n\n---\n**How the answer was found** "
           f"({time.time() - start:.0f}s)\n" + ("\n".join(steps) or "- no tools were used"))


def app_new_conversation():
    if AGENT_NS is not None:
        AGENT_NS.get('CONVERSATION', []).clear()
    return '', ''


# ---- the app ----
if IN_NOTEBOOK and 'demo' in globals() and hasattr(demo, 'close'):
    try:
        demo.close()          # close the previous run so the port is free
    except Exception:
        pass

_first = (list(RESULTS) or _surveys() or [None])[0]
with gr.Blocks(title='Zero-dose children: MICS analysis') as demo:
    gr.Markdown("# Zero-dose children: MICS analysis\n"
                "How many children have had no vaccine at all, where are they, and which household and "
                "pregnancy-care indicators go with it? Survey-weighted results from MICS microdata, "
                "computed on this computer.\n\n"
                "**Results**: choose a survey and click *Run analysis* · **Compare**: two surveys side by side · "
                "**Report**: download a Word report · **Add a survey**: set up a new country's files")

    with gr.Tab("Results"):
        with gr.Row():
            survey = gr.Dropdown(_surveys(), value=_first, label="Survey", scale=3)
            run_button = gr.Button("Run analysis", variant="primary", scale=1)
        headline = gr.Markdown()
        gr.Markdown("### Where are the zero-dose children?")
        chart_1 = gr.Image(type="filepath", show_label=False)
        gr.Markdown(f"<small>How to read: {zp.CHART_GUIDE['1']}</small>")
        where = gr.Markdown()
        gr.Markdown("### Which indicators raise or lower the chance of being zero-dose?")
        chart_4 = gr.Image(type="filepath", show_label=False)
        gr.Markdown(f"<small>How to read: {zp.CHART_GUIDE['4']}</small>")
        models = gr.Markdown()
        gr.Markdown("### How do the indicators relate to zero-dose and to each other?")
        chart_5 = gr.Image(type="filepath", show_label=False)
        gr.Markdown(f"<small>How to read: {zp.CHART_GUIDE['5']}</small>")
        correlation = gr.Markdown()
        gr.Markdown("### Which indicators help most to spot zero-dose children?")
        chart_3 = gr.Image(type="filepath", show_label=False)
        gr.Markdown(f"<small>How to read: {zp.CHART_GUIDE['3']}</small>")
        ml = gr.Markdown()
        with gr.Accordion("Detailed results: odds ratios and model tables", open=False):
            chart_2 = gr.Image(type="filepath", show_label=False)
            gr.Markdown(f"<small>How to read: {zp.CHART_GUIDE['2']}</small>")
            summary = gr.Dataframe(label="Model size and performance")
            or_1 = gr.Dataframe(label="Model 1: 12-35 months, background indicators", wrap=True)
            or_2 = gr.Dataframe(label="Model 2: 12-23 months, + pregnancy and delivery care", wrap=True)
        result_outputs = [headline, chart_1, where, chart_4, models, chart_5, correlation, chart_3, ml,
                          chart_2, summary, or_1, or_2]
        run_button.click(lambda: "Running the analysis: reading the files, fitting the models and drawing the "
                                 "charts. This takes 1-3 minutes...", None, headline) \
            .then(app_run, survey, result_outputs, concurrency_id='analysis')
        survey.change(show_results, survey, result_outputs)
        demo.load(show_results, survey, result_outputs)

    with gr.Tab("Compare"):
        gr.Markdown("Do the same indicators matter in two surveys? Both use indicators defined the same way. "
                    "Surveys not yet analysed in this session are run first (a few minutes).")
        with gr.Row():
            survey_a = gr.Dropdown(_surveys(), value=(_surveys() + [None])[0], label="Survey 1")
            survey_b = gr.Dropdown(_surveys(), value=(_surveys() + [None, None])[1], label="Survey 2")
        outcome = gr.Radio(list(OUTCOMES), value=list(OUTCOMES)[0], label="Zero-dose measure")
        compare_button = gr.Button("Compare", variant="primary")
        compare_text = gr.Markdown()
        compare_chart = gr.Image(type="filepath", show_label=False)
        gr.Markdown(f"<small>How to read: {zp.CHART_GUIDE['compare']}</small>")
        cases = gr.Dataframe(label="Zero-dose cases in each model (10+ per estimate is safer)")
        with gr.Accordion("Tables: odds ratios and the transfer test", open=False):
            table_1 = gr.Dataframe(label="Model 1", wrap=True)
            table_2 = gr.Dataframe(label="Model 2", wrap=True)
            transfer = gr.Dataframe(label="Transfer test: does a model trained on one survey predict the other? "
                                          "(close AUCs = the indicators transfer)")
        compare_button.click(lambda: "Comparing... (a few minutes if a survey still has to be analysed)", None,
                             compare_text) \
            .then(app_compare, [survey_a, survey_b, outcome],
                  [compare_text, compare_chart, cases, table_1, table_2, transfer], concurrency_id='analysis')

    with gr.Tab("Report"):
        gr.Markdown("A Word report with the charts, plain-language findings, tables and definitions, "
                    "ready to edit and share. It contains no survey records.")
        report_survey = gr.Dropdown(_surveys(), value=_first, label="Survey")
        with_comparisons = gr.Checkbox(value=True, label="Include comparisons with this survey made in this session")
        report_button = gr.Button("Make the Word report", variant="primary")
        report_status = gr.Markdown()
        report_file = gr.File(label="Download")
        report_button.click(lambda: ("Writing the report...", None), None, [report_status, report_file]) \
            .then(app_report, [report_survey, with_comparisons], [report_status, report_file],
                  concurrency_id='analysis')

    with gr.Tab("Add a survey"):
        gr.Markdown("**New survey:** download its SPSS files from mics.unicef.org and put the folder "
                    "(with ch.sav, wm.sav and hh.sav) inside this project folder, for example *data/Bhutan*. "
                    "Type a short name, choose the folder and click **Detect settings**. The app reads the "
                    "survey's own labels and suggests the settings; check them and click **Save**.\n\n"
                    "**Fix a saved survey:** choose it below, change a box and click **Save**.")
        with gr.Row():
            saved = gr.Dropdown(list(zp.SETTINGS), value=None, label="Edit a saved survey (optional)")
        with gr.Row():
            new_name = gr.Textbox(label="Short name", placeholder="e.g. Bhutan")
            folder = gr.Dropdown(zp.survey_folders(), value=None, allow_custom_value=True,
                                 label="Folder with the survey files", info="Folders found here with a ch.sav file")
            refresh = gr.Button("Refresh folder list", scale=0)
        detect_button = gr.Button("Detect settings", variant="primary")
        detect_notes = gr.Markdown()
        boxes = [gr.Textbox(label=label, info=info) for label, info in FIELDS.values()]
        save_button = gr.Button("Save", variant="primary")
        save_status = gr.Markdown()
        refresh.click(app_folders, None, folder)
        detect_button.click(lambda: "Reading the survey files...", None, detect_notes) \
            .then(app_detect, [new_name, folder], [detect_notes] + boxes)
        saved.change(app_load_saved, saved, [new_name, folder, detect_notes] + boxes)

    with gr.Tab("Ask the data"):
        gr.Markdown("Ask a question in your own words, and follow-ups such as *\"and by region?\"*. Every number "
                    "comes from a weighted calculation on the data, not from the language model's memory. "
                    "Optional: it needs a local language model (Ollama) and is slow on a laptop "
                    "(1-4 minutes per question).")
        with gr.Accordion("Start Q&A", open=AGENT_NS is None):
            with gr.Row():
                qa_survey = gr.Dropdown(_surveys(), value=_first, label="Survey")
                qa_model = gr.Textbox(QA_MODEL, label="Ollama model")
            qa_button = gr.Button("Start Q&A")
            qa_status = gr.Markdown("Q&A from the notebook is loaded." if AGENT_NS is not None else "")
        question = gr.Textbox(label="Your question", lines=2)
        with gr.Row():
            ask_button = gr.Button("Ask", variant="primary", scale=3)
            new_chat = gr.Button("New conversation", scale=1)
        gr.Examples(["What percentage of children aged 12-23 months received Penta1, by wealth quintile?",
                     "What percentage of women received tetanus toxoid during their last pregnancy, urban vs rural?",
                     "What share of children born in the 5 years before the survey had died, by wealth quintile?"],
                    inputs=question)
        answer = gr.Markdown()
        qa_button.click(lambda: "Starting: reading the files and the search index (the first time for a survey "
                                "takes a few minutes)...", None, qa_status) \
            .then(app_start_qa, [qa_survey, qa_model], qa_status)
        ask_button.click(ask_app, question, answer)
        question.submit(ask_app, question, answer)
        new_chat.click(app_new_conversation, None, [question, answer])

    save_button.click(app_save, [new_name, folder] + boxes,
                      [save_status, survey, survey_a, survey_b, report_survey, qa_survey, saved])

demo.launch(allowed_paths=[os.path.abspath('figures'), os.path.abspath('reports')], inbrowser=not IN_NOTEBOOK)