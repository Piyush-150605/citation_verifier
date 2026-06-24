# Citation Verifier

A web app for verifying in-text citations against the reference list of academic theses. Built as part of an MSc Business Analytics thesis at the University of Amsterdam.

The app extracts in-text citations and the reference list from a PDF thesis, checks them against each other, and presents the results using a traffic-light classification:

- 🟢 **Matched** — citation and reference align on author and year
- 🟡 **Year mismatch** — author matches but year differs
- 🔴 **Missing** — citation has no matching reference
- ⚪ **Uncited** — reference is never cited in the body

## Live App

The app is deployed and accessible at: https://citation-verifier.streamlit.app/

No installation required — just open the link in a browser.

## Usage

1. Drag and drop one or more thesis PDFs into the upload zone (or click to browse).
2. Click "Run Verification".
3. Wait for processing — each thesis takes around 2–3 minutes due to LLM calls, with a 10-second pause between theses.
4. Results appear as cards per thesis with traffic-light counts and an expandable list of flagged citations.
5. Click "Show annotated PDF" to view the annotated thesis inline, or "Download annotated PDF" to save it.


The API key is managed through Streamlit Cloud secrets and is not exposed in this repository.
