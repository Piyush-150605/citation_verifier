"""
Citation Verifier — Streamlit version
Run: streamlit run streamlit_app.py
"""

from dotenv import load_dotenv
load_dotenv()

import streamlit as st
from streamlit_pdf_viewer import pdf_viewer
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
import fitz  # PyMuPDF
import re, json, time, os, base64, tempfile

# Configuration
API_ENDPOINT = "https://llmproxy.uva.nl"
api_key = os.environ.get("API_KEY")
if not api_key:
    st.error("API_KEY not found. Make sure the .env file is present in the same folder.")
    st.stop()

client = OpenAI(api_key=api_key, base_url=API_ENDPOINT)
MODEL_STEP1 = "gpt-5.1"
MODEL_STEP2 = "gpt-5.1"

# Token tracking
token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

def track_tokens(response):
    u = response.usage
    if u:
        token_usage["prompt_tokens"]     += u.prompt_tokens
        token_usage["completion_tokens"] += u.completion_tokens
        token_usage["total_tokens"]      += u.total_tokens

def safe_json_parse(raw_content, context=""):
    if not raw_content or not raw_content.strip():
        return None, "empty response"
    clean = raw_content.strip()
    if clean.startswith("```"):
        clean = re.sub(r'^```(?:json)?\s*', '', clean)
        clean = re.sub(r'\s*```$', '', clean).strip()
    try:
        return json.loads(clean), None
    except json.JSONDecodeError as e:
        return None, f"JSONDecodeError: {e}"

def llm_call_with_retry(model, messages, max_tokens, retries=3, response_format=None):
    kwargs = dict(model=model, max_tokens=max_tokens, messages=messages, temperature=0)
    if response_format:
        kwargs["response_format"] = response_format
    for attempt in range(retries):
        try:
            response = client.chat.completions.create(**kwargs)
            track_tokens(response)
            raw = response.choices[0].message.content
            finish_reason = response.choices[0].finish_reason
            if not raw or not raw.strip():
                time.sleep(2 ** attempt)
                continue
            return raw, finish_reason
        except Exception as e:
            time.sleep(2 ** attempt)
    return None, "max_retries_exceeded"


# PDF text extraction
def extract_full_text(file_path):
    doc = fitz.open(file_path)
    full_text = ''
    for page in doc:
        raw = page.get_text()
        lines = raw.split('\n')
        full_text += '\n'.join([l.strip() for l in lines if l.strip()]) + '\n'
    doc.close()
    return full_text

def segment_document(full_text):
    all_lines = full_text.split('\n')
    total_lines = len(all_lines)
    ref_keywords = ["references", "bibliography", "reference list", "referrences", "reference"]
    search_from = int(total_lines * 0.6)
    ref_start_index = None
    for i, line in enumerate(all_lines):
        if i < search_from:
            continue
        stripped = line.strip().lower()
        if any(kw in stripped for kw in ref_keywords):
            if len(stripped) < 40:
                ref_start_index = i
    body_text = ' '.join(all_lines[:ref_start_index]) if ref_start_index else full_text
    return body_text


# STEP 1: In-text citation extraction
def extract_intext_citations_llm(body_text):
    prompt = """You are an academic citation extractor specialising in thesis documents.

Extract ALL in-text citations from the text below. Be thorough — do not miss any.

Include ALL citation formats:
- Bracketed single: (Smith, 2020)
- Bracketed multiple authors: (Smith & Jones, 2020), (Smith and Jones, 2020)
- Bracketed et al.: (Smith et al., 2020)
- Bracketed multiple citations: (Smith, 2020; Jones, 2021)
- Bracketed comma-separated: (Smith, 2020, Jones, 2021, Brown, 2019)
- Narrative single: Smith (2020)
- Narrative et al.: Smith et al. (2020)
- Narrative multiple: Smith and Jones (2020)
- With page number: (Smith, 2020, p. 127)
- No date: (Smith, n.d.), Smith (n.d.)
- Organisational: (WHO, 2021), (World Health Organization, 2021)
- Preceded by e.g. or see: (e.g., Smith, 2020), (see Smith, 2020)
- Year only after author already mentioned in sentence: Smith (2020) argued...
- Ampersand-separated multi-citations: (Lane et al., 2017 & Livingston et al., 2024) — treat each author-year pair separated by & as a separate citation entry, not as co-authors
- Distinguishing rule: if & appears BETWEEN two year-bearing segments (e.g. "Author, YEAR & Author, YEAR"), split into separate citations. If & appears within a single author group before the year (e.g. "Smith & Jones, 2020"), treat as co-authors of one citation.

For each citation extract:
- author: the author name(s) as they appear in the citation, normalised (use & instead of and)
- year: the year as a string, or "n.d." if no date
- raw: the exact text as it appears in the document
- type: "bracketed" or "narrative"

Return ONLY a valid JSON object with a single key 'citations' containing an array.
If no citations found return {"citations": []}.
"""
    CHUNK_SIZE = 20000
    chunks = []
    remaining = body_text
    while len(remaining) > CHUNK_SIZE:
        split_at = remaining.rfind(' ', 0, CHUNK_SIZE)
        if split_at == -1:
            split_at = CHUNK_SIZE
        chunks.append(remaining[:split_at])
        remaining = remaining[split_at:]
    chunks.append(remaining)

    def process_chunk(args):
        i, chunk = args
        raw, _ = llm_call_with_retry(
            model=MODEL_STEP1, max_tokens=8000,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": "Text to analyse:\n" + chunk}
            ]
        )
        if raw is None:
            return i, []
        parsed, err = safe_json_parse(raw)
        if err:
            return i, []
        citations = parsed.get("citations", [])
        for c in citations:
            c['author'] = str(c.get('author', '')).strip()
            c['year']   = str(c.get('year', '')).strip()
            c['raw']    = str(c.get('raw', '')).strip()
            c['type']   = str(c.get('type', '')).strip()
        return i, citations

    results = [None] * len(chunks)
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(process_chunk, (i, chunk)): i for i, chunk in enumerate(chunks)}
        for future in as_completed(futures):
            i, citations = future.result()
            results[i] = citations

    all_citations = []
    for chunk_citations in results:
        if chunk_citations:
            all_citations.extend(chunk_citations)
    return all_citations


def deduplicate_citations(citations):
    seen = set()
    unique = []
    for c in citations:
        key = (c['author'].lower(), c['year'])
        if key not in seen:
            seen.add(key)
            unique.append(c)
    final = []
    for i, c in enumerate(unique):
        is_substring = any(
            c['year'] == other['year'] and
            c['author'].lower() in other['author'].lower() and
            c['author'].lower() != other['author'].lower()
            for j, other in enumerate(unique) if i != j
        )
        if not is_substring:
            final.append(c)
    return final


def get_intext_citations(file_path):
    full_text = extract_full_text(file_path)
    body_text = segment_document(full_text)
    all_citations = extract_intext_citations_llm(body_text)
    unique = deduplicate_citations(all_citations)
    unique = sorted(unique, key=lambda x: x['author'].lower())
    return unique, len(all_citations)


# STEP 2: Reference list extraction
def get_reference_list(file_path):
    full_text = extract_full_text(file_path)
    tail_text = full_text[int(len(full_text) * 0.4):]

    ref_pattern = (
        r'(References|Reference|Bibliography|Works Cited|Works cited|'
        r'Reference List|Reference list|List of references|List of References|REFFERENCES)'
    )
    all_matches = list(re.finditer(rf'{ref_pattern}\s*:?\s*', tail_text, re.IGNORECASE))
    if not all_matches:
        return []

    real_matches = []
    for m in all_matches:
        line_start = tail_text.rfind('\n', 0, m.start()) + 1
        line_end = tail_text.find('\n', m.end())
        line = tail_text[line_start:line_end].strip()
        first_segment = line.split('\n')[0].strip()

        patterns = [
            r'^(References|Reference|Bibliography|Works Cited|Works cited|Reference List|Reference list|List of references|List of References|REFFERENCES)\s*$',
            r'^(References|Reference|Bibliography|Works Cited|Works cited|Reference List|Reference list|List of references|List of References|REFFERENCES)\s*:\s*$',
            r'^(References|Reference|Bibliography|Works Cited|Works cited|Reference List|Reference list|List of references|List of References|REFFERENCES)\s*:?\s+[A-Z][a-z]',
            r'^\d+\.?\s+(References|Reference|Bibliography|Works Cited|Works cited|Reference List|Reference list|List of references|List of References|REFFERENCES)\s*$',
            r'^\d+\.?\s+(References|Reference|Bibliography|Works Cited|Works cited|Reference List|Reference list|List of references|List of References|REFFERENCES)\s*:?\s+[A-Z][a-z]',
        ]
        if any(re.match(p, first_segment, re.IGNORECASE) for p in patterns):
            real_matches.append(m)

    if not real_matches:
        return []

    def looks_like_reference_list(candidate_text, min_chars=2000):
        if len(candidate_text) < min_chars:
            return False
        sample = candidate_text[:5000]
        doi_hits = len(re.findall(r'doi\.org|https?://doi', sample, re.IGNORECASE))
        if doi_hits >= 5:
            return True
        year_hits = len(re.findall(r'\(?\d{4}[a-z]?\)?', sample))
        avg = len(sample) / max(year_hits, 1)
        return year_hits >= 10 and avg >= 150

    selected_match = None
    for m in reversed(real_matches):
        if looks_like_reference_list(tail_text[m.end():]):
            selected_match = m
            break
    if selected_match is None:
        selected_match = real_matches[-1]

    references_text = tail_text[selected_match.end():].strip()
    if len(references_text) < 50:
        return []

    # Truncate appendix
    appendix_matches = list(re.finditer(r'(Appendix|Appendices|APPENDIX)', references_text, re.IGNORECASE))
    for am in appendix_matches:
        line_start = references_text.rfind('\n', 0, am.start()) + 1
        line_end = references_text.find('\n', am.end())
        line = references_text[line_start:line_end].strip()
        first_segment = line.split('\n')[0].strip()
        if (re.match(r'^(Appendix|Appendices|APPENDIX)\s*[A-Z]?\s*$', first_segment, re.IGNORECASE) or
            re.match(r'^(Appendix|Appendices|APPENDIX)\s+\S', first_segment, re.IGNORECASE)):
            references_text = references_text[:line_start]
            break

    prompt = """You are a bibliographic reference parser with deep knowledge of all academic citation formats including APA, MLA, IEEE, Harvard, Chicago, and Vancouver.

You will be given a block of raw text containing the references section of an academic thesis.
Extract the following fields from each reference and return ONLY a valid JSON object with a single key 'references' containing an array:

- id (unique integer, starting from 1)
- authors
- title
- year
- doi
- url
- reference_type (one of: journal_article, conference_paper, book, website, report, thesis, other)

Rules:
- Do not invent information. Preserve original text as much as possible.
- If a field is missing, use null.
- Only store DOI if it starts with "10." — store the DOI string, not the full URL.
- A valid reference must have at least a title AND either an author or a year. Discard entries missing both.
- Ignore section headings, page numbers, or other non-reference text.
"""

    def call_llm_for_refs(chunk_index, chunk):
        raw, _ = llm_call_with_retry(
            model=MODEL_STEP2, max_tokens=16000,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": "References:\n" + chunk}
            ]
        )
        if raw is None:
            return chunk_index, []
        parsed, err = safe_json_parse(raw)
        if err:
            return chunk_index, []
        return chunk_index, parsed.get("references", [])

    CHUNK_SIZE = 25000
    if len(references_text) <= CHUNK_SIZE:
        _, all_refs = call_llm_for_refs(0, references_text)
    else:
        chunks = []
        remaining = references_text
        while len(remaining) > CHUNK_SIZE:
            split_at = remaining.rfind('\n', 0, CHUNK_SIZE)
            if split_at == -1:
                split_at = CHUNK_SIZE
            chunks.append(remaining[:split_at])
            remaining = remaining[split_at:]
        chunks.append(remaining)

        results = [None] * len(chunks)
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = {executor.submit(call_llm_for_refs, idx, chunk): idx for idx, chunk in enumerate(chunks)}
            for future in as_completed(futures):
                idx, refs = future.result()
                results[idx] = refs

        all_refs = []
        next_id = 1
        for chunk_refs in results:
            for ref in chunk_refs:
                ref['id'] = next_id
                next_id += 1
                all_refs.append(ref)

    return all_refs


# STEP 3: Citation verification
def verify_citations_llm(intext_citations, reference_list):
    prompt = """You are an academic citation verifier.
You will be given:
1. A list of in-text citations extracted from a thesis body
2. A reference list extracted from the same thesis

For each in-text citation, classify it as:
- GREEN:  author AND year both match a reference entry
- YELLOW: author matches a reference but the year is different
- RED:    no matching reference found at all

Rules:
- Author matching should be flexible
- Year matching must be exact
- For n.d. citations: match references with no year
- Organisational authors: "WHO" should match "World Health Organization" and vice versa
- If multiple references match, pick the best one

Return ONLY a valid JSON object with key 'results' containing an array.
Each result must have:
- author: the citation author as given
- year: the citation year as given
- status: "GREEN", "YELLOW", or "RED"
- matched_ref_id: integer id of matched reference, or null if RED
"""

    ref_list_str = json.dumps([{
        "id": r.get("id"), "authors": r.get("authors"), "year": r.get("year"),
    } for r in reference_list], indent=None)

    BATCH_SIZE = 50
    citation_batches = [intext_citations[i:i+BATCH_SIZE] for i in range(0, len(intext_citations), BATCH_SIZE)]

    def verify_batch(batch_num, batch):
        citations_str = json.dumps([{"author": c.get("author"), "year": c.get("year")} for c in batch], indent=None)
        raw, _ = llm_call_with_retry(
            model=MODEL_STEP2, max_tokens=8000,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": f"In-text citations to verify:\n{citations_str}\n\nReference list:\n{ref_list_str}"}
            ]
        )

        batch_results = []
        if raw is None:
            for citation in batch:
                batch_results.append({**citation, "status": "RED", "matched_reference": None})
            return batch_num, batch_results

        parsed, err = safe_json_parse(raw)
        if err:
            for citation in batch:
                batch_results.append({**citation, "status": "RED", "matched_reference": None})
            return batch_num, batch_results

        results = parsed.get("results", [])
        for i, result in enumerate(results):
            if i < len(batch):
                original = batch[i]
                matched_ref = None
                if result.get("matched_ref_id") is not None:
                    matched_ref = next((r for r in reference_list if r.get("id") == result.get("matched_ref_id")), None)
                batch_results.append({
                    **original,
                    "status": result.get("status", "RED"),
                    "matched_reference": matched_ref
                })

        if len(results) < len(batch):
            for citation in batch[len(results):]:
                batch_results.append({**citation, "status": "RED", "matched_reference": None})

        return batch_num, batch_results

    results_by_batch = [None] * len(citation_batches)
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(verify_batch, idx, batch): idx for idx, batch in enumerate(citation_batches)}
        for future in as_completed(futures):
            idx, batch_results = future.result()
            results_by_batch[idx] = batch_results

    all_results = [r for batch_results in results_by_batch for r in batch_results]

    cited_ref_ids = set()
    for result in all_results:
        if result.get("matched_reference"):
            cited_ref_ids.add(result["matched_reference"].get("id"))

    uncited_references = [ref for ref in reference_list if ref.get("id") not in cited_ref_ids]
    return all_results, uncited_references


def annotate_pdf(pdf_path, citation_results, reference_list, uncited):
    """Generate annotated PDF bytes with colour margin markers."""
    COLOURS = {
        "GREEN":   (0.24, 0.81, 0.56),
        "YELLOW":  (0.96, 0.65, 0.14),
        "RED":     (0.88, 0.36, 0.36),
        "UNCITED": (0.55, 0.56, 0.66),
    }
    MARKER_W, MARKER_H, MARGIN_X = 8, 8, 6

    doc = fitz.open(pdf_path)

    # In-text citation highlights
    for cit in citation_results:
        status = cit.get("status", "RED")
        colour = COLOURS.get(status, COLOURS["RED"])
        search_text = cit.get("raw", "").strip()
        if not search_text or len(search_text) < 3:
            continue
        for page in doc:
            hits = page.search_for(search_text)
            for rect in hits:
                annot = page.add_highlight_annot(rect)
                annot.set_colors(stroke=colour)
                annot.set_opacity(0.45)
                annot.update()
                marker = fitz.Rect(
                    MARGIN_X,
                    rect.y0 + (rect.height - MARKER_H) / 2,
                    MARGIN_X + MARKER_W,
                    rect.y0 + (rect.height + MARKER_H) / 2,
                )
                page.draw_rect(marker, color=colour, fill=colour)

    # Reference list markers
    matched_ids = set()
    for cit in citation_results:
        if cit.get("matched_reference"):
            matched_ids.add(cit["matched_reference"].get("id"))
    uncited_ids = {r.get("id") for r in uncited}

    for ref in reference_list:
        ref_id = ref.get("id")
        authors = ref.get("authors") or ""
        title = ref.get("title") or ""

        if ref_id in uncited_ids:
            colour = COLOURS["UNCITED"]
        elif ref_id in matched_ids:
            matching_cits = [c for c in citation_results if c.get("matched_reference") and c["matched_reference"].get("id") == ref_id]
            statuses = {c["status"] for c in matching_cits}
            if "RED" in statuses:
                colour = COLOURS["RED"]
            elif "YELLOW" in statuses:
                colour = COLOURS["YELLOW"]
            else:
                colour = COLOURS["GREEN"]
        else:
            colour = COLOURS["UNCITED"]

        authors_str = authors if isinstance(authors, str) else ", ".join(str(a) for a in authors)
        first_author = authors_str.split(",")[0].strip()
        search_text = first_author if first_author else title[:30]

        for page in doc:
            hits = page.search_for(search_text)
            for rect in hits:
                marker = fitz.Rect(
                    MARGIN_X,
                    rect.y0 + (rect.height - MARKER_H) / 2,
                    MARGIN_X + MARKER_W,
                    rect.y0 + (rect.height + MARKER_H) / 2,
                )
                page.draw_rect(marker, color=colour, fill=colour)
                break
            else:
                continue
            break

    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def run_pipeline(file_path, filename):
    token_usage["prompt_tokens"] = token_usage["completion_tokens"] = token_usage["total_tokens"] = 0

    intext_citations, total_raw = get_intext_citations(file_path)
    reference_list = get_reference_list(file_path)
    citation_results, uncited = verify_citations_llm(intext_citations, reference_list)
    annotated_bytes = annotate_pdf(file_path, citation_results, reference_list, uncited)

    green  = [c for c in citation_results if c['status'] == 'GREEN']
    yellow = [c for c in citation_results if c['status'] == 'YELLOW']
    red    = [c for c in citation_results if c['status'] == 'RED']

    return {
        "filename":        filename,
        "total_raw":       total_raw,
        "unique":          len(intext_citations),
        "ref_count":       len(reference_list),
        "green":           len(green),
        "yellow":          len(yellow),
        "red":             len(red),
        "uncited":         len(uncited),
        "yellow_details":  [{"author": c['author'], "cited_year": c['year'],
                             "ref_year": c['matched_reference'].get('year','?') if c.get('matched_reference') else '?'}
                            for c in yellow],
        "red_details":     [{"author": c['author'], "year": c['year'], "raw": c['raw']} for c in red],
        "uncited_details": [{"authors": r.get('authors'), "year": r.get('year'), "title": r.get('title')} for r in uncited],
        "annotated_pdf":   annotated_bytes,
    }


# Streamlit UI
st.set_page_config(page_title="Citation Verifier", layout="wide", page_icon="📄")

st.markdown("""
<style>
    .block-container { padding-top: 2rem; max-width: 1100px; }
    h1 { font-size: 1.4rem !important; color: #2563eb; font-family: monospace; letter-spacing: 0.1em; text-transform: uppercase; }
    .stat-box {
        background: #f0f3f9; border-radius: 8px; padding: 1rem;
        border-top: 3px solid #ccc; text-align: center;
    }
    .stat-val { font-size: 1.8rem; font-weight: 600; font-family: monospace; }
    .stat-lbl { font-size: 0.7rem; color: #6b7280; text-transform: uppercase; letter-spacing: 0.07em; margin-top: 0.3rem; }
</style>
""", unsafe_allow_html=True)

st.title("Citation Verifier")

# Legend
cols = st.columns(4)
cols[0].markdown("🟢 **Matched**")
cols[1].markdown("🟡 **Year mismatch**")
cols[2].markdown("🔴 **Missing**")
cols[3].markdown("⚪ **Uncited**")

st.markdown("---")

if "results" not in st.session_state:
    st.session_state.results = []

uploaded_files = st.file_uploader(
    "Drop PDFs here or click to browse",
    type="pdf",
    accept_multiple_files=True,
    help="Maximum 10 theses per batch"
)

if uploaded_files:
    st.caption(f"{len(uploaded_files)} file(s) selected")

run_clicked = st.button("Run Verification", type="primary", disabled=not uploaded_files)

if run_clicked and uploaded_files:
    st.session_state.results = []
    files_to_process = uploaded_files[:10]
    progress_bar = st.progress(0, text="Starting...")

    for i, f in enumerate(files_to_process):
        progress_bar.progress(i / len(files_to_process), text=f"Processing {f.name} ({i+1}/{len(files_to_process)})")

        # Save uploaded file to temp
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(f.read())
            tmp_path = tmp.name

        try:
            result = run_pipeline(tmp_path, f.name)
            st.session_state.results.append(result)
        except Exception as e:
            st.session_state.results.append({"filename": f.name, "error": str(e)})
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        # Inter-thesis pause
        if i < len(files_to_process) - 1:
            time.sleep(10)

    progress_bar.progress(1.0, text="Complete")
    time.sleep(0.5)
    progress_bar.empty()

# Display results
if st.session_state.results:
    st.markdown("### Results")

    for r in st.session_state.results:
        if "error" in r:
            st.error(f"**{r['filename']}** — {r['error']}")
            continue

        with st.container():
            st.markdown(f"#### 📄 {r['filename']}")
            st.caption(f"{r['unique']} unique citations · {r['ref_count']} references")

            # Stats
            c1, c2, c3, c4 = st.columns(4)
            c1.markdown(f"<div class='stat-box' style='border-top-color:#16a34a'><div class='stat-val' style='color:#16a34a'>{r['green']}</div><div class='stat-lbl'>Matched</div></div>", unsafe_allow_html=True)
            c2.markdown(f"<div class='stat-box' style='border-top-color:#d97706'><div class='stat-val' style='color:#d97706'>{r['yellow']}</div><div class='stat-lbl'>Year mismatch</div></div>", unsafe_allow_html=True)
            c3.markdown(f"<div class='stat-box' style='border-top-color:#dc2626'><div class='stat-val' style='color:#dc2626'>{r['red']}</div><div class='stat-lbl'>Missing</div></div>", unsafe_allow_html=True)
            c4.markdown(f"<div class='stat-box' style='border-top-color:#6b7280'><div class='stat-val' style='color:#6b7280'>{r['uncited']}</div><div class='stat-lbl'>Uncited refs</div></div>", unsafe_allow_html=True)

            st.markdown("")

            # Details
            with st.expander("View flagged citations"):
                if r['yellow_details']:
                    st.markdown(f"**🟡 Year mismatches — {len(r['yellow_details'])}**")
                    for d in r['yellow_details']:
                        st.markdown(f"- **{d['author']}** — cited {d['cited_year']} · ref has {d['ref_year']}")
                    st.markdown("")

                if r['red_details']:
                    st.markdown(f"**🔴 Missing from reference list — {len(r['red_details'])}**")
                    for d in r['red_details']:
                        st.markdown(f"- **{d['author']} ({d['year']})** — `{d['raw']}`")
                    st.markdown("")

                if r['uncited_details']:
                    st.markdown(f"**⚪ In reference list but never cited — {len(r['uncited_details'])}**")
                    for d in r['uncited_details']:
                        st.markdown(f"- **{d['authors'] or 'Unknown'} ({d['year'] or 'n.d.'})** — {d['title'] or ''}")

                if not (r['yellow_details'] or r['red_details'] or r['uncited_details']):
                    st.success("All citations verified — no issues found.")

            # PDF preview + download
            col_a, col_b = st.columns([1, 1])
            with col_a:
                preview_key = f"preview_{r['filename']}"
                if preview_key not in st.session_state:
                    st.session_state[preview_key] = False
                if st.button(f"{'Hide' if st.session_state[preview_key] else 'Show'} annotated PDF", key=f"btn_{r['filename']}"):
                    st.session_state[preview_key] = not st.session_state[preview_key]
            with col_b:
                st.download_button(
                    "⬇ Download annotated PDF",
                    data=r['annotated_pdf'],
                    file_name=f"annotated_{r['filename']}",
                    mime="application/pdf",
                    key=f"dl_{r['filename']}"
                )

            # Inline PDF via streamlit-pdf-viewer (bypasses Chrome iframe block)
            if st.session_state.get(preview_key, False):
                pdf_viewer(
                    input=r['annotated_pdf'],
                    width=900,
                    height=700,
                    key=f"viewer_{r['filename']}"
                )

            st.markdown("---")
