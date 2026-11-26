"""Search index for the Q&A agent: every variable (with who answered it) + the standard indicators.

Run in your notebook AFTER loading `data` and `meta` for the survey the agent uses (all its files):

    SURVEY_NAME = 'Sindh'          # optional; used for the file names
    %run -i build_index.py

It makes `vector_store` and, on the way, the survey's structure workbook
(dictionaries/<SURVEY_NAME>_structure.xlsx). The first run builds the index (a few minutes) and saves
it to mics_index_<SURVEY_NAME>/. Later runs load the saved copy. Delete that folder to rebuild it,
for example after editing indicator_definitions.csv.

Only variable names, labels, codes and counts go into the index. No survey records.
"""
import os

import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from survey_dictionary import FILE_INFO, survey_dictionary

for _name in ('data', 'meta'):
    if _name not in globals():
        raise NameError(f"'{_name}' is not defined. Load the survey files first, then: %run -i build_index.py")

_here = os.path.dirname(os.path.abspath(globals().get('__file__', 'x')))
DEFINITIONS_FILE = next((p for p in ('indicator_definitions.csv', os.path.join(_here, 'indicator_definitions.csv'),
                                     os.path.join(os.path.dirname(_here), 'indicator_definitions.csv'))
                         if os.path.exists(p)), 'indicator_definitions.csv')   # here, next to the code, or one up
SURVEY_NAME = globals().get('SURVEY_NAME', 'Sindh')
INDEX_FOLDER = f'mics_index_{SURVEY_NAME}'
embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')

if os.path.exists(INDEX_FOLDER):
    vector_store = FAISS.load_local(INDEX_FOLDER, embeddings, allow_dangerous_deserialization=True)
    print(f"Loaded the saved index: {vector_store.index.ntotal:,} entries")
else:
    variables = survey_dictionary(SURVEY_NAME, data, meta)
    docs = []
    for v in variables.to_dict('records'):
        unit = FILE_INFO.get(v['File'], (v['File'],))[0].lower()
        subgroup = " - asked only of a subgroup" if v['Answered %'] < 90 else ""
        # the agent's search tool reads these lines by position: keep this order
        text = (f"file: {v['File']}\nfile_description: {unit}\nvariable: {v['Variable']}\nlabel: {v['Label']}\n"
                f"values: {v['Value labels']}\n"
                f"answered: {v['Answered']:,} of {v['Out of']:,} {unit} records ({v['Answered %']}%){subgroup}")
        docs.append(Document(page_content=text, metadata={'file': v['File'], 'variable': v['Variable']}))
    if os.path.exists(DEFINITIONS_FILE):
        for d in pd.read_csv(DEFINITIONS_FILE, dtype=str, keep_default_na=False).itertuples():
            text = (f"file: indicator\nfile_description: standard indicator (use compute_indicator)\n"
                    f"variable: {d.id}\nlabel: {d.name}; also called: {d.also_called}\nvalues: {d.note}")
            docs.append(Document(page_content=text, metadata={'file': 'indicator', 'variable': d.id}))
    vector_store = FAISS.from_documents(docs, embeddings)
    vector_store.save_local(INDEX_FOLDER)
    print(f"Built and saved the index: {vector_store.index.ntotal:,} entries")