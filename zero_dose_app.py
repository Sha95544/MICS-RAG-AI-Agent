"""Step 1: a Gradio app for the zero-dose analysis.

Run in your notebook AFTER the pipeline (it shows results you have already computed):

    %run -i zero_dose_pipeline.py
    sindh = run_country('Sindh', data, meta)
    nepal = run_country('Nepal', data_np, meta_np)
    comparison = compare(sindh, nepal)
    comparison_penta = compare(sindh, nepal, outcome='zero_dose_penta')
    %run -i agent_tool.py            # optional: only the "Ask" tab needs it

    %run -i zero_dose_app.py

The app opens in the notebook and at http://127.0.0.1:7860. It runs on your computer only.
Stop it with:  demo.close()
"""
import os
import time

import gradio as gr
import numpy as np
import pandas as pd

MAX_STEPS = 16          # the agent stops after this many steps

# ---- find the results already in the notebook ----
_values = list(globals().values())
RESULTS = {v['name']: v for v in _values if isinstance(v, dict) and {'name', 'or_1', 'summary'} <= v.keys()}
COMPARISONS = {f"{' vs '.join(v['countries'])}: {v['what']}": v for v in _values
               if isinstance(v, dict) and {'short', 'cases', 'transfer'} <= v.keys()}
if not RESULTS:
    raise NameError("No country results found. Run run_country(...) first (see the top of this file).")
if not COMPARISONS:
    print("No comparison found (or it was made with the old pipeline). "
          "Re-run compare(...) with the updated zero_dose_pipeline.py to fill the comparison tab.")


# ---- tab 1: ask questions about the data (LLM agent) ----
def ask_app(question):
    if 'agent' not in globals():
        yield "The Q&A agent is not loaded. Run `%run -i agent_tool.py`, then `%run -i zero_dose_app.py` again."
        return
    from langgraph.errors import GraphRecursionError
    steps, answer, start = [], '', time.time()
    globals().get('_failed_calls', {}).clear()      # fresh retry counts for each question
    yield "Working on it... a local model on a laptop can take a few minutes."
    try:
        for update in agent.stream({"messages": [{"role": "user", "content": question}]},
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
    except GraphRecursionError:
        answer = f"Stopped after {MAX_STEPS} steps without an answer. Try a simpler or more specific question."
    except Exception as e:
        answer = f"Something went wrong: {e}"
    yield (f"{answer or 'No answer was returned.'}\n\n---\n**How the answer was found** "
           f"({time.time() - start:.0f}s)\n" + ("\n".join(steps) or "- no tools were used"))


# ---- tab 2: zero-dose results for one country ----
def _chart(folder, file):
    path = os.path.join('figures', folder, file)
    return path if os.path.exists(path) else None


def _or_table(t):
    return pd.DataFrame({'indicator': t['indicator'],
                         'odds ratio (95% CI)': [f"{o:.2f} ({lo:.2f}-{hi:.2f})"
                                                 for o, lo, hi in zip(t['odds_ratio'], t['ci_low'], t['ci_high'])],
                         'p-value': t['p_value'], 'note': t['note']})


def show_country(name):
    r = RESULTS[name]
    pct, ci, n = _weighted_pct(r['m1'], np.ones(len(r['m1'])))
    pen, pen_ci, n2 = _weighted_pct(r['m2'], np.ones(len(r['m2'])), 'zero_dose_penta')
    text = (f"### {r['settings']['survey']}\n"
            f"- **{pct:.1f}%** (95% CI {pct - ci:.1f}-{pct + ci:.1f}) of children aged 12-35 months had "
            f"no routine vaccine ({n:,} children)\n"
            f"- **{pen:.1f}%** (95% CI {pen - pen_ci:.1f}-{pen + pen_ci:.1f}) of children aged 12-23 months had "
            f"no Penta1, the standard zero-dose measure ({n2:,} children)\n\n"
            "Odds ratio below 1 = less likely to be zero-dose; above 1 = more likely. "
            "Models with fewer than 10 zero-dose cases per parameter are unstable.")
    return (text, _chart(name, '1_zero_dose_by_wealth_region.png'), _chart(name, '5_correlation.png'),
            r['summary'].reset_index(),
            _chart(name, '2_odds_ratios.png'), _chart(name, '4_direction.png'), _or_table(r['or_1']),
            _or_table(r['or_2']), _chart(name, '3_ml_importance.png'))


# ---- tab 3: do the indicators apply in another country? ----
def show_comparison(label):
    if label not in COMPARISONS:
        return "No comparison yet.", None, None, None, None, None
    c = COMPARISONS[label]
    (m1, t1), (m2, t2) = list(c['short'].items())
    text = (f"### {label}\n**Verdict** counts a direction only where the 95% CI excludes 1: "
            "*applies in both*, *one country only*, *opposite directions*, or *no clear link in either*. "
            "\"One country only\" means not shown in the other, not absent there: check the case counts.")
    chart = os.path.join('figures', 'comparison', f"odds_ratios_{c['countries'][0]}_vs_{c['countries'][1]}_{c['outcome']}.png")
    return (text, c['cases'], chart if os.path.exists(chart) else None,
            t1.reset_index().rename(columns={'indicator': m1}), t2.reset_index().rename(columns={'indicator': m2}),
            c['transfer'])


# ---- the app ----
if 'demo' in globals() and hasattr(demo, 'close'):
    try:
        demo.close()          # close the previous run so the port is free
    except Exception:
        pass

with gr.Blocks(title='Zero-dose children: MICS analysis') as demo:
    gr.Markdown("# Zero-dose children: MICS analysis\n"
                "Are there zero-dose children, and which indicators go with it? "
                "Survey-weighted results from MICS6 microdata, run on this computer.")

    with gr.Tab("Ask the data"):
        gr.Markdown("Ask a question about the survey loaded in the agent. Every number comes from a "
                    "weighted calculation on the data, not from the language model's memory.")
        question = gr.Textbox(label="Your question", lines=2)
        ask_button = gr.Button("Ask", variant="primary")
        gr.Examples(["What percentage of children aged 12-23 months received Penta1, by wealth quintile?",
                     "What percentage of women received tetanus toxoid during their last pregnancy, urban vs rural?",
                     "What percentage of children under 5 had a vaccination card seen by the interviewer, by division?"],
                    inputs=question)
        answer = gr.Markdown()
        ask_button.click(ask_app, question, answer)
        question.submit(ask_app, question, answer)

    with gr.Tab("Zero-dose results"):
        country = gr.Dropdown(list(RESULTS), value=list(RESULTS)[0], label="Survey")
        headline = gr.Markdown()
        chart_1 = gr.Image(label="Zero-dose by wealth and region", type="filepath", show_label=False)
        chart_5 = gr.Image(label="How the indicators relate to zero-dose", type="filepath", show_label=False)
        summary = gr.Dataframe(label="Model size and performance")
        chart_2 = gr.Image(label="Odds ratios", type="filepath", show_label=False)
        chart_4 = gr.Image(label="Direction: does each indicator raise or lower the odds?", type="filepath",
                           show_label=False)
        with gr.Row():
            or_1 = gr.Dataframe(label="Model 1: 12-35 months, background indicators", wrap=True)
            or_2 = gr.Dataframe(label="Model 2: 12-23 months, + pregnancy and delivery care", wrap=True)
        chart_3 = gr.Image(label="ML: which indicators help most to predict zero-dose", type="filepath", show_label=False)
        country_outputs = [headline, chart_1, chart_5, summary, chart_2, chart_4, or_1, or_2, chart_3]
        country.change(show_country, country, country_outputs)
        demo.load(show_country, country, country_outputs)

    with gr.Tab("Compare countries"):
        choice = gr.Dropdown(list(COMPARISONS), value=(list(COMPARISONS) or [None])[0], label="Comparison")
        compare_text = gr.Markdown()
        cases = gr.Dataframe(label="Zero-dose cases in each model")
        compare_chart = gr.Image(label="Odds ratios side by side", type="filepath", show_label=False)
        table_1 = gr.Dataframe(label="Model 1", wrap=True)
        table_2 = gr.Dataframe(label="Model 2", wrap=True)
        transfer = gr.Dataframe(label="Transfer test: does a model trained in one country predict the other? "
                                      "(close AUCs = the indicators transfer)")
        compare_outputs = [compare_text, cases, compare_chart, table_1, table_2, transfer]
        choice.change(show_comparison, choice, compare_outputs)
        demo.load(show_comparison, choice, compare_outputs)

demo.launch(allowed_paths=[os.path.abspath('figures')])
