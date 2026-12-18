# IAS 36 Connectivity Agent, CP1 version (prototype) - exported from the Colab notebook "IAS36_connectivity_agent_CP1.ipynb"
# The API key is not stored in this file: paste it into the placeholder GOOGLE_API_KEY in Step 0b.

# ==================================================================================================
# # IAS 36 Connectivity Agent, CP1: climate-related impairment indicators (prototype)
#
# **Course:** Generative AI for Business (Trinity College Dublin) · **Model:** Gemma (`gemma-4-26b-a4b-it`)
#
# ## Purpose
#
# Listed companies in the EU now publish two reports that should tell one consistent story: the **sustainability statement** (for example the climate transition plan and the physical risk assessment) and the **financial statements** (for example the impairment test under IAS 36). When the sustainability statement announces that a coal plant will close in 2030 while the impairment test still projects cash flows for that plant until 2038, the two reports are not *connected*. Finding such gaps by hand means reading hundreds of pages side by side and comparing them with the accounting standards.
#
# This notebook implements an **AI agent** that performs a first pass of that connectivity review. It retrieves evidence from both reports and from the relevant accounting standards, compares them, and writes structured findings with citations. A human reviewer makes the final judgement.
#
# ## Scope of this prototype
#
# This version of the notebook concentrates on **one review question (CP1, impairment indicators)**: do events, decisions or climate risks described in the sustainability statement appear in the impairment indicator assessment of the financial statements (IAS 36.9–17)?
#
# It is tested on a second, independent fictional company, **Corvane Power plc**, whose Sustainability Statement and Financial Statements 2025 were written for this purpose. Four items relevant to CP1 were planted in the two reports before the agent was run: three gaps (a physical climate risk, a regulatory change and a closure decision that are not treated as impairment indicators) and one example of good connectivity (storm damage that is identified as an indicator, tested and cross-referenced). They are recorded in an answer key that is used for scoring in Step 7.
#
# Compared with the earlier two-question version, the retrieval of the accounting guidance was improved, because the earlier runs found most planted items but often cited the wrong IAS 36 paragraph (low citation accuracy):
#
# * every guidance paragraph is tagged with the **section of the standard** it belongs to (e.g. "identifying an asset that may be impaired" or "reversing an impairment loss"), and the tag is used both in the search and in the results shown to the agent (Steps 2b and 3);
# * a guidance search returns **6 instead of 3 paragraphs**, and paragraph labels named in the query (e.g. "IAS 36.12") are looked up exactly (Step 3);
# * the instructions contain a short **map of IAS 36** (where indicators, measurement, reversals and disclosures are) and ask the agent to cite, for every finding, the paragraphs that support *that* finding instead of repeating one reference for all findings (Step 4a).
#
# ## Architecture
#
# | Step | What happens | Main technique |
# |---|---|---|
# | 0 | Libraries and the connection to Gemma | Google GenAI client, retry logic |
# | 1 | Downloading the documents from GitHub and taking each document's type from its file name | Public download, file-name rule |
# | 2 | Reading the company reports and cutting them into passages with metadata | PDF-to-text, rule-based chunking |
# | 2b | Reading the accounting standards and the ESMA guidance, one passage per numbered paragraph or page | Layout-based parsing |
# | 3 | Turning all passages into vectors and building two search tools | Sentence embeddings, cosine similarity (RAG) |
# | 4 | The review questions and the agent's instructions and loop | Thought, action, observation loop (ReAct pattern) |
# | 5 | Automatic checks of every finding for invented quotes or references | Rule-based verification |
# | 5b | Checking API access, prompt length and per-minute load before the run | Diagnostics |
# | 6 | Running the agent on review question CP1 | Gemma via API |
# | 7 | Scoring the findings against an answer key written in advance | Precision, recall, citation accuracy |
# | 8 | Download buttons for the result tables (CSV and Excel) | Colab file download |
#
# Each section below explains what its code cell does and why this design was chosen, and states the estimated run time on a standard (free, CPU-only) Colab runtime.
# ==================================================================================================

# ==================================================================================================
# **Student:** Nicolas Wolf  
# **Student number:** 26340887  
# **Module:** Generative AI for Business, Trinity College Dublin
#
# ==================================================================================================

# ==================================================================================================
# ## Step 0a: Installing the libraries
#
# **Estimated run time: about 1 minute.**
#
# Colab starts every runtime with a fresh virtual machine, so the libraries that are not pre-installed have to be installed each time. The notebook uses `google-genai` to call Gemma, `sentence-transformers` for the embeddings and `pymupdf4llm`, which extracts the text of PDF files page by page and marks headings. `pymupdf4llm` was chosen because it keeps the page structure, which the agent needs to cite page numbers, and because it runs locally without any further API.
# ==================================================================================================

# Install the three libraries that Colab does not provide by default.
# -q ("quiet") hides the long installation log; only errors would be shown.
# (Colab only) !pip install -q google-genai sentence-transformers pymupdf4llm

# ==================================================================================================
# ## Step 0b: Connection to Gemma
#
# **Estimated run time: 5 to 20 seconds** (one short test call to Gemma).
#
# This cell loads the general libraries and creates the client that sends prompts to Gemma through the Google AI Studio API. The API key must be pasted into the placeholder `PASTE_YOUR_API_KEY_HERE` at the top of the cell; if it is left unchanged, the cell stops with a clear message. The submitted notebook contains only the placeholder, never a real key.
#
# All model calls go through one function, `call_gemma()`. Centralising them has three advantages:
#
# * **Reproducibility:** the temperature is fixed at 0.1, so repeated runs give very similar answers. A low temperature also reduces "creative" answers, which matters for a review task where invented facts are the main risk.
# * **Clear error messages:** when the API returns an error, the function prints the HTTP status code, the error type and the API's own message at once (the API key is removed from any message). It then sorts the error into one of these categories: per-minute rate limit, daily quota exhausted, server error or overload, prompt too long for the context window, invalid request, authentication or permission, model not found, network or timeout, and unexpected errors that do not come from the API at all.
# * **Retries only where they help:** only temporary problems (per-minute rate limit, server error, network) are retried, with at most eight attempts per call. The waiting time is the one the server asks for in its error message where it gives one, otherwise 10, 20, 40, 80 seconds and then 2 minutes for each further attempt (exponential back-off, capped at 2 minutes). Problems that waiting cannot fix, such as a wrong key, an exhausted daily quota or a prompt that is too long, stop immediately with a `GemmaAPIError`.
# * **Pacing instead of being refused:** the API limits each project per model to a number of requests and input tokens per minute (`REQUESTS_PER_MINUTE`, `TOKENS_PER_MINUTE`; the current values for a key are shown at https://aistudio.google.com/rate-limit). The agent's prompts grow with every step, so several long prompts in quick succession can exceed the token limit. The function therefore keeps track of the calls of the last 60 seconds and waits *before* a call that would exceed a limit, instead of sending it and being refused with error 429.
#
# This error handling was added after a run in which every error was reported only as "API busy". The old version also retried errors that waiting cannot fix and waited up to five minutes per call, so the actual cause was never visible.
#
# The final line sends one test question, which confirms that the key and the model name work before any longer step starts.
# ==================================================================================================

# ---------------------------------------------------------------------------------------------
# Libraries used in this cell
# ---------------------------------------------------------------------------------------------
from google import genai            # Google's client library: sends prompts to Gemma and returns the answers
from google.genai import types      # lets us set generation options such as the temperature
from google.genai import errors     # the error types the library raises when the API answers with an error
import json                         # reads the JSON answers that Gemma returns
import re                           # "regular expressions": finds text patterns, e.g. numbers or paragraph labels
import time                         # pauses between API calls
import numpy as np                  # fast maths on vectors (used for the embeddings in Step 3)
import pandas as pd                 # tables (used to show and export results)
from IPython.display import display # shows pandas tables nicely formatted below a cell

# ---------------------------------------------------------------------------------------------
# API key
# ---------------------------------------------------------------------------------------------
# Paste your Google AI Studio API key between the quotes below before running this cell.
# Do not share or upload the notebook while your key is written here.
GOOGLE_API_KEY = "PASTE_YOUR_API_KEY_HERE"

# Stop with a clear message if the placeholder was not replaced by a real key
if GOOGLE_API_KEY == "PASTE_YOUR_API_KEY_HERE" or not GOOGLE_API_KEY.strip():
    raise ValueError("Please paste your Google AI Studio API key into GOOGLE_API_KEY at the top of this cell.")

# The connection object used for every call to Gemma. timeout is in milliseconds: a call that gets
# no answer within 3 minutes is stopped and treated as a network problem instead of hanging forever.
client = genai.Client(api_key=GOOGLE_API_KEY, http_options=types.HttpOptions(timeout=180_000))

# ---------------------------------------------------------------------------------------------
# Model settings (kept in one place so they are easy to document and change)
# ---------------------------------------------------------------------------------------------
MODEL_NAME = "gemma-4-26b-a4b-it"   # Gemma 4, 26B mixture-of-experts, instruction-tuned ("it")
TEMPERATURE = 0.1                    # low value = consistent, factual answers; high value = more varied text
PAUSE_SECONDS = 2                    # short pause after each successful call

# ---------------------------------------------------------------------------------------------
# Rate-limit settings. The API limits each Google Cloud project per model: requests per minute and
# input tokens per minute (a token is a word piece, roughly 4 characters of English text).
# Look up your own limits for this model at https://aistudio.google.com/rate-limit and enter them here.
# The defaults are slightly below the limits reported for Gemma on the free tier (30 requests and
# about 16,000 input tokens per minute), so the notebook waits BEFORE a call instead of being refused.
# ---------------------------------------------------------------------------------------------
REQUESTS_PER_MINUTE = 25
TOKENS_PER_MINUTE = 15_000
CHARS_PER_TOKEN = 4.0                # used to estimate the tokens of a prompt; Step 5b measures the real value
MAX_ATTEMPTS = 8                     # at most 8 attempts per API call (1 call + 7 retries)


# Message shown when Gemma is overloaded (instead of only a technical error). Every step that calls Gemma
# (Step 0b, Step 5b, Step 6) prints it with its own last sentence saying what re-running that step does.
BUSY_MESSAGE = ("We are sorry: the Gemma model is currently overloaded on Google's side and did not answer "
                "({attempts}). This is not a problem with the notebook, the documents or your API key. "
                "Please try again at another time, for example in 30 to 60 minutes.")


def print_busy_apology(attempts, what_rerunning_does):
    """Print the apology for an overloaded model, followed by the step-specific advice."""
    print("\n" + BUSY_MESSAGE.format(attempts=attempts) + " " + what_rerunning_does + "\n")


class GemmaAPIError(Exception):
    """An API error after it has been classified. 'category' says what kind of problem it is,
    'retryable' says whether waiting could solve it."""
    def __init__(self, category, text, retryable):
        super().__init__(f"[{category}] {text}")
        self.category = category
        self.retryable = retryable


def hide_key(text):
    """Remove the API key from a text before it is printed (Google API keys start with 'AIza')."""
    text = str(text)
    if len(GOOGLE_API_KEY) > 8:
        text = text.replace(GOOGLE_API_KEY, "***")
    return re.sub(r"AIza[0-9A-Za-z_\-]{20,}", "AIza***", text)


def classify_error(e):
    """Look at an error and decide what kind of problem it is.
    Returns (category, retryable, server_wait, text):
      category    = short name of the problem, e.g. "RATE LIMIT (per minute)"
      retryable   = True if waiting and trying again can solve it
      server_wait = seconds the server asked us to wait (None if it did not say)
      text        = HTTP status code, status and the API's own error message (API key removed)"""
    # 1. Errors returned by the API: they carry an HTTP status code (e.code) and a status word (e.status)
    if isinstance(e, errors.APIError):
        code, status, message = e.code, e.status, str(e.message or "")
        text = hide_key(f"HTTP {code} {status}: {message}")
        # The full error answer is a dictionary; its "details" list can name the exceeded quota
        # (e.g. "...PerMinute..." or "...PerDay...") and the waiting time the server recommends ("23s").
        body = e.details.get("error", e.details) if isinstance(e.details, dict) else {}
        details = body.get("details", []) if isinstance(body, dict) else []
        details = [d for d in details if isinstance(d, dict)]
        quota_ids = [v.get("quotaId", "") for d in details for v in d.get("violations", [])]
        delays = [d["retryDelay"] for d in details if "retryDelay" in d]          # e.g. ["23s"]
        server_wait = float(re.sub(r"[^\d.]", "", delays[0]) or 0) if delays else None
        if quota_ids:
            text += f" | exceeded quota: {', '.join(quota_ids)}"
        low = message.lower()

        if code == 429 and any("perday" in q.lower() for q in quota_ids):
            return "DAILY QUOTA EXHAUSTED", False, None, text      # resets at midnight Pacific time
        if code == 429:
            return "RATE LIMIT (per minute)", True, server_wait, text
        if code in (500, 502, 503, 504):
            return "SERVER ERROR / OVERLOAD", True, server_wait, text
        if code in (401, 403) or "api key" in low:
            return "AUTHENTICATION / PERMISSION", False, None, text
        if code == 404:
            return "MODEL NOT FOUND", False, None, text
        if code == 400 and "token" in low and any(w in low for w in ("exceed", "maximum", "too long", "limit")):
            return "PROMPT TOO LONG (context window)", False, None, text
        if code == 400:
            return "INVALID REQUEST", False, None, text
        return "OTHER API ERROR", False, None, text
    # 2. Network problems: no answer from the server at all (connection lost, timeout). The internet
    #    library behind google-genai (httpx, in newer versions httpx2) names these errors "...Timeout..."
    #    or "...Connect...", so they are recognised by their name and the library they come from.
    network_library = type(e).__module__.split(".")[0] in ("httpx", "httpx2", "httpcore", "requests", "urllib3")
    if isinstance(e, (ConnectionError, TimeoutError)) or (
            network_library and any(w in type(e).__name__ for w in ("Timeout", "Connect", "Network"))):
        return "NETWORK / TIMEOUT", True, None, hide_key(f"{type(e).__name__}: {e}")
    # 3. Anything else is not an API problem (e.g. a programming error) and is NOT retried
    return "UNEXPECTED ERROR (not from the API)", False, None, hide_key(f"{type(e).__name__}: {e}")


recent_calls = []   # (time, estimated input tokens) of the calls sent in the last 60 seconds


def estimate_tokens(text):
    """Rough number of tokens of a text (characters divided by CHARS_PER_TOKEN)."""
    return int(len(text) / CHARS_PER_TOKEN) + 1


def wait_for_rate_limit(tokens):
    """Wait (if needed) so that this call stays within REQUESTS_PER_MINUTE and TOKENS_PER_MINUTE.
    The agent's prompts grow with every step, so the token limit is usually reached first."""
    while True:
        now = time.time()
        recent_calls[:] = [(t, n) for t, n in recent_calls if now - t < 60]   # forget calls older than 60 s
        used = sum(n for _, n in recent_calls)                                # tokens sent in the last minute
        if not recent_calls:
            break   # nothing sent in the last minute: send now (even a prompt larger than the limit)
        if len(recent_calls) < REQUESTS_PER_MINUTE and used + tokens <= TOKENS_PER_MINUTE:
            break   # enough room left in this minute
        wait = 60 - (now - recent_calls[0][0]) + 1     # until the oldest call is more than a minute ago
        print(f"   (pacing: {used:,} of {TOKENS_PER_MINUTE:,} tokens used in the last minute, "
              f"next prompt about {tokens:,} tokens; waiting {wait:.0f}s)")
        time.sleep(wait)
    recent_calls.append((time.time(), tokens))      # failed calls also count against the limit


def call_gemma(prompt_text, max_attempts=MAX_ATTEMPTS):
    """Send one text prompt to Gemma and return its text answer.

    Before each attempt the function paces itself to stay under the per-minute limits. If the API
    answers with an error, the error is classified and printed immediately. Only temporary problems
    (per-minute rate limit, server overload, network) are retried, at most max_attempts times in total;
    the waiting time is the one the server asks for, otherwise 10, 20, 40, 80 s, then 120 s ("exponential back-off").
    Problems that waiting cannot solve stop at once with a GemmaAPIError."""
    tokens = estimate_tokens(prompt_text)
    for attempt in range(1, max_attempts + 1):            # attempt = 1, 2, ..., max_attempts
        wait_for_rate_limit(tokens)
        try:
            response = client.models.generate_content(    # the actual API call
                model=MODEL_NAME,                          # which model to use
                contents=prompt_text,                      # the prompt (plain text)
                config=types.GenerateContentConfig(temperature=TEMPERATURE),
            )
        except Exception as e:                             # something went wrong: find out what
            category, retryable, server_wait, text = classify_error(e)
            print(f"   API error (attempt {attempt} of {max_attempts}) [{category}] {type(e).__name__}: {text}")
            if not retryable:
                raise GemmaAPIError(category, text, retryable=False) from None   # waiting would not help
            if attempt == max_attempts:
                # (an overloaded model is explained politely by the step that called this function)
                raise GemmaAPIError(category, text, retryable=True) from None    # temporary, but still failing
            # Wait as long as the server asked (plus 1 s), otherwise 10, 20, 40, 80 s; never more than 2 minutes
            wait = min(server_wait + 1 if server_wait else 10 * 2 ** (attempt - 1), 120)
            print(f"   -> temporary problem, waiting {wait:.0f}s before attempt {attempt + 1}")
            time.sleep(wait)
            continue
        time.sleep(PAUSE_SECONDS)                          # short pause before the next call
        answer = response.text or ""                       # the answer text ("" if the model returned nothing)
        if not answer:
            # An empty answer is not an API error, but its reason helps: e.g. MAX_TOKENS or SAFETY
            reason = response.candidates[0].finish_reason if response.candidates else "no candidates returned"
            print(f"   WARNING: Gemma returned an empty answer (finish reason: {reason}).")
        return answer


# Connection test: a short answer here confirms that key and model name are correct.
# If the test fails, only the short explanation is shown, not a long technical traceback.
try:
    print(call_gemma("In one sentence: what does IAS 36 regulate?"))
except GemmaAPIError as e:
    if e.category == "SERVER ERROR / OVERLOAD":
        print_busy_apology(f"{MAX_ATTEMPTS} attempts", "Run this cell (Step 0b) again later; the later steps "
                           "that call Gemma need a working connection.")
    else:
        print(f"Connection test failed: {e}")

# ==================================================================================================
# ## Step 1a: Downloading the documents from GitHub
#
# **Estimated run time: 10 to 30 seconds** (one download of about 33 MB).
#
# All input documents are stored in the public GitHub repository [wolfn-blip/CP1](https://github.com/wolfn-blip/CP1). The cell downloads the repository as one ZIP file, which needs no sign-in, and copies its two folders into Colab's file area:
#
# * **`reports/` → `/content/reports`**: the company documents as PDF (here the fictional Corvane Power plc Sustainability Statement 2025 and Consolidated Financial Statements 2025) and the answer key (`answer_key.json`) used for scoring in Step 7.
# * **`standards/` → `/content/standards`**: the guidance texts as PDF: the accounting standards (`IAS_36.pdf`, `IAS_8.pdf`, `IAS_16.pdf`, `IAS_37.pdf`, `IFRIC_1.pdf`) and the ESMA document (any PDF whose file name starts with `ESMA`). Other files in this folder are not read.
#
# Loading the documents from a fixed repository makes every run repeatable: the same files always give the same input, nothing has to be uploaded by hand, and the only setup left for a reader is the Gemma API key in Step 0b. The standards are kept as separate input files rather than being copied into the notebook. The cell lists the downloaded files, so the printout documents exactly which files a run was based on.
#
# ==================================================================================================

import os        # operating-system functions: folders, file names and paths
import io        # lets Python treat downloaded bytes like a file on disk
import zipfile   # opens ZIP archives
import requests  # downloads files from the internet (pre-installed in Colab)

# Where the documents come from: a public GitHub repository and its branch
GITHUB_REPO = "wolfn-blip/CP1"
GITHUB_BRANCH = "main"
ZIP_URL = f"https://github.com/{GITHUB_REPO}/archive/refs/heads/{GITHUB_BRANCH}.zip"   # the whole repository as one ZIP

# The two input folders in Colab's file area (Colab's working directory is /content)
REPORTS_FOLDER = "/content/reports"        # company report PDFs + answer key (.json)
STANDARDS_FOLDER = "/content/standards"    # IAS/IFRIC PDFs + ESMA PDF
FOLDERS = {"reports": REPORTS_FOLDER, "standards": STANDARDS_FOLDER}   # repository folder -> Colab folder

# 1. Download the ZIP file into memory
print(f"Downloading {ZIP_URL} ...")
response = requests.get(ZIP_URL, timeout=300)
response.raise_for_status()                # stop with a clear error if the download failed (e.g. no internet)

# 2. Copy the files of the two folders out of the ZIP into the Colab folders
with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
    for entry in archive.namelist():       # e.g. "CP1-main/reports/answer_key.json"
        parts = entry.split("/")           # ["CP1-main", "reports", "answer_key.json"]
        # Keep only files that sit directly in one of the two folders (skip the folders themselves and other files)
        if len(parts) != 3 or parts[1] not in FOLDERS or not parts[2]:
            continue
        os.makedirs(FOLDERS[parts[1]], exist_ok=True)               # create the folder if it does not exist yet
        with open(os.path.join(FOLDERS[parts[1]], parts[2]), "wb") as target:
            target.write(archive.read(entry))                        # write the file (overwrites an older copy)

# 3. Print the contents of both folders, so the output documents which files this run used
for folder in (REPORTS_FOLDER, STANDARDS_FOLDER):
    names = sorted(os.listdir(folder)) if os.path.isdir(folder) else []
    print(f"{folder}: {', '.join(names) if names else 'EMPTY'}")

# ==================================================================================================
# ## Step 1b: What each document is
#
# **Estimated run time: under 1 second** (file names only, no model call).
#
# The agent must be able to search "only the sustainability part" or "only the financial part" of the reporting. Which document is which is taken from its **file name**, a simple and fully transparent rule:
#
# * a file name containing `Sustainability` is the sustainability statement, with the short code `SR`;
# * a file name containing `Financial` is the financial statements, with the short code `FS`;
# * any other PDF is treated as a combined annual report (`AR`, part `mixed`). Its passages are returned by both search filters, so nothing can be hidden from the agent.
#
# The agent cites pages with these codes, e.g. `FS p.17`. The company name and the reporting year are also read from the file name: the words before the document type (`Corvane`) and the four-digit year (`2025`). The `.json` file in the reports folder is the answer key.
#
# Because the person who prepares the input chooses the file names, this rule cannot misclassify a document, and it needs no keyword lists and no call to Gemma. The printed table shows the result.
#
# ==================================================================================================

import os, re, glob   # re-imported so that this cell also runs on its own
import pandas as pd
from IPython.display import display

# Words that describe the type of document; the company name is everything in front of the first of them
DOCUMENT_WORDS = {"sustainability", "financial", "consolidated", "annual", "integrated", "report", "statement", "statements"}


def document_type(file_name):
    """Return (part, code) from the file name: 'sustainability'/'SR', 'financial'/'FS' or 'mixed'/'AR'."""
    name = file_name.lower()                  # upper/lower case does not matter
    if "sustainability" in name:
        return "sustainability", "SR"
    if "financial" in name:
        return "financial", "FS"
    return "mixed", "AR"                      # a combined annual report: searchable by both filters


def company_and_year(file_name):
    """Read company and year from a file name such as 'Corvane_Financial_Statements_2025.pdf'."""
    stem = os.path.splitext(file_name)[0]                       # without ".pdf"
    words = [w for w in re.split(r"[_\-\s]+", stem) if w]       # split at _, - and spaces
    company_words = []
    for w in words:
        if w.lower() in DOCUMENT_WORDS or re.fullmatch(r"(19|20)\d\d", w):
            break                                               # stop at the first document word or year
        company_words.append(w)
    year = re.search(r"(?<!\d)((?:19|20)\d\d)(?!\d)", stem)       # a four-digit year anywhere in the name
    return " ".join(company_words) or "Unknown company", int(year.group(1)) if year else None


# ---------------------------------------------------------------------------------------------
# Find the input files
# ---------------------------------------------------------------------------------------------
if "REPORTS_FOLDER" not in globals():       # normally defined in Step 1a; default if this cell runs alone
    REPORTS_FOLDER = "/content/reports"
pdf_files = sorted(glob.glob(os.path.join(REPORTS_FOLDER, "*.pdf")))     # every company PDF
json_files = sorted(glob.glob(os.path.join(REPORTS_FOLDER, "*.json")))   # the answer key, if present
if not pdf_files:
    raise FileNotFoundError(f"No PDF found in {REPORTS_FOLDER}.")         # stop with a clear message

# ---------------------------------------------------------------------------------------------
# Give every document its part and short code (SR, FS or AR)
# ---------------------------------------------------------------------------------------------
COMPANY_DOCUMENTS = []      # one dictionary per document, used by all later steps
used_codes = set()          # codes already given, so a 2nd sustainability report becomes "SR2"
for path in pdf_files:
    name = os.path.basename(path)
    part, code = document_type(name)
    number = 2
    base_code = code
    while code in used_codes:               # make the code unique: SR, SR2, SR3, ...
        code = f"{base_code}{number}"
        number += 1
    used_codes.add(code)
    COMPANY_DOCUMENTS.append({"file": path, "name": name, "part": part, "code": code})

COMPANY, YEAR = company_and_year(os.path.basename(pdf_files[0]))   # metadata for every chunk
ANSWER_KEY_FILE = json_files[0] if json_files else None             # used in Step 7

# ---------------------------------------------------------------------------------------------
# Show the result
# ---------------------------------------------------------------------------------------------
print(f"Company: {COMPANY} | Year: {YEAR} | Answer key: "
      f"{os.path.basename(ANSWER_KEY_FILE) if ANSWER_KEY_FILE else 'none (scoring will be skipped)'}\n")
display(pd.DataFrame([{"file": d["name"], "code": d["code"], "part": d["part"]} for d in COMPANY_DOCUMENTS]))

# ==================================================================================================
# ## Step 2: Reading the company reports and cutting them into passages
#
# **Estimated run time: 10 seconds to 2 minutes** (about 10 seconds for the two Corvane reports with 37 pages; real annual reports with 300 pages take longer).
#
# **Reading.** `pymupdf4llm` converts each PDF page into text and marks headings with `#` based on their font size. Keeping pages separate means every passage knows its page number, which the agent needs for citations and which Step 5 uses to verify quotes.
#
# **Why chunking, and why RAG.** Gemma could read a single short report in one prompt. The reason for retrieval is that the reports and the standards *together* are far more text than fits well into one prompt: a real annual report has several hundred pages, and the guidance adds many more. Retrieving only the passages that matter for the current question has three further advantages: the model works on a few focused passages instead of searching a very long context for the relevant sentence; every finding can cite a specific page or paragraph, which the safeguards in Step 5 check; and each call sends far fewer tokens, which saves time and API cost. Retrieval works best on short passages, because a passage about one topic matches a query better than a whole page covering several. The reports are therefore cut into *chunks* with one general rule that is identical for every document and does not depend on any expected finding (a rule tailored to the planted findings would bias the evaluation):
#
# 1. every page is handled separately;
# 2. within a page, the text is split at headings, so every chunk knows the section it belongs to (a section that continues over a page break keeps its heading);
# 3. a piece that is still longer than 250 words is cut into windows of 250 words that overlap by 40 words, so a sentence at a cut is never lost. Lengths are counted in words rather than characters, so a cut never falls inside a word.
#
# **Metadata.** Every chunk carries company, year, file, document code, page, section heading and part (sustainability, financial or mixed). The part (from the file name, Step 1b) enables the metadata filter of the search tool in Step 3; the code and page form the citation label, e.g. `SR p.12`. The full text of every page is also kept (`PAGE_TEXT`) for the quote check in Step 5.
# ==================================================================================================

import os, re        # re-imported so that this cell also runs on its own
import pymupdf4llm   # PDF -> text converter that marks headings with "#"

# ---------------------------------------------------------------------------------------------
# Chunk size. 250 words is roughly one or two paragraphs of a report: long enough to keep a statement
# together with its context, short enough that one chunk is about one topic (which makes search precise).
# ---------------------------------------------------------------------------------------------
CHUNK_WORDS = 250     # maximum length of one chunk, in words
OVERLAP_WORDS = 40    # number of words shared by two neighbouring chunks (about two sentences)


def clean(text):
    """Remove the Markdown formatting marks (*, _) that the PDF converter puts around bold or italic text."""
    # [*_]{1,3} = one to three * or _ characters, e.g. "**bold**" -> "bold"
    return re.sub(r"[*_]{1,3}", "", text).strip()


def read_pdf_pages(path):
    """Read a PDF and return a list of (page_number, page_text). Page numbers start at 1."""
    # page_chunks=True returns one result per page instead of one long text for the whole document
    results = pymupdf4llm.to_markdown(path, page_chunks=True, show_progress=False)
    # Each result is a dictionary; keep only the page number (from its metadata) and the text
    return [(r["metadata"]["page_number"], r["text"]) for r in results]


def split_by_length(text, chunk_words=CHUNK_WORDS, overlap=OVERLAP_WORDS):
    """Cut a long text into overlapping windows of at most chunk_words words.
    Example with chunk_words=250 and overlap=40: words 1-250, 211-460, 421-670, ...
    The 40 shared words mean that a sentence cut at the end of one window is complete in the next."""
    words = text.split()                                   # the text as a list of words
    if len(words) <= chunk_words:                          # short enough: keep it as one piece
        return [" ".join(words)] if words else []
    pieces, start = [], 0
    while start < len(words):
        pieces.append(" ".join(words[start:start + chunk_words]))   # one window of chunk_words words
        if start + chunk_words >= len(words):              # the last window reached the end of the text
            break
        start += chunk_words - overlap                     # next window starts 'overlap' words before this one ends
    return pieces


def part_of_page(doc, page):
    """The part of the reporting a page belongs to. It comes from the document's file name (Step 1b):
    'sustainability', 'financial' or 'mixed'. The page argument is kept so that a later version could
    label pages of a combined annual report individually."""
    return doc.get("part", "mixed")


def chunk_company_document(doc, pages):
    """Turn one document into chunks with metadata (company, year, file, code, page, section, part)."""
    chunks = []
    section = "(no heading)"                               # current section heading; carried over page breaks
    for page, page_text in pages:
        # Split the page before every line that starts with '#', i.e. before every heading.
        # The pattern \n(?=#{1,6} ) means: a line break that is followed by 1 to 6 '#' and a space.
        # "(?=...)" only looks ahead, so the '#' stays at the start of the next block.
        for block in re.split(r"\n(?=#{1,6} )", "\n" + page_text):
            block = block.strip()
            if not block:
                continue                                   # skip empty pieces
            first_line = block.splitlines()[0]
            if first_line.startswith("#"):                 # the block starts with a heading
                section = clean(first_line.lstrip("#"))[:120]   # heading text without '#', at most 120 characters
                if len(block.splitlines()) == 1:
                    continue                               # a heading without text: remember it, but no chunk
            for piece in split_by_length(clean(block)):    # long blocks are cut into windows
                chunks.append({
                    "id": f"{doc['code']}-p{page}-{len(chunks) + 1}",   # unique id, e.g. SR-p12-31
                    "company": COMPANY, "year": YEAR,                    # from Step 1b
                    "doc": doc["name"], "code": doc["code"],             # file name and short code
                    "page": page, "section": section,                    # where the text comes from
                    "part": part_of_page(doc, page),                     # used by the search filter
                    "label": f"{doc['code']} p.{page}",                  # citation label for the agent
                    "text": piece,                                       # the passage itself
                })
    return chunks


# ---------------------------------------------------------------------------------------------
# Read every company document and build the first search collection
# ---------------------------------------------------------------------------------------------
report_chunks = []   # all chunks of all company documents (the first search collection)
PAGE_TEXT = {}       # full text of every page, {(code, page): text}, used by the quote check in Step 5
for doc in COMPANY_DOCUMENTS:
    print(f"Reading {doc['name']} ...")
    pages = read_pdf_pages(doc["file"])
    # A PDF with almost no text is probably a scan (an image), which cannot be read without OCR
    if sum(len(text.strip()) for _, text in pages) < 100 * len(pages):
        print(f"WARNING: {doc['name']} contains very little text. It may be a scanned PDF.")
    for page, text in pages:
        PAGE_TEXT[(doc["code"], page)] = clean(text)     # e.g. PAGE_TEXT[("FS", 12)] = text of FS page 12
    report_chunks += chunk_company_document(doc, pages)

print(f"\nCompany documents: {len(report_chunks)} chunks from {len(PAGE_TEXT)} pages")
# Show one chunk in the middle as an example of the stored metadata
example = report_chunks[len(report_chunks) // 2]          # "//" = whole-number division, i.e. the middle chunk
print("\nExample chunk with its metadata:")
print({k: v for k, v in example.items() if k != "text"})   # all metadata fields, without the long text
print(example["text"][:300], "...")

# ==================================================================================================
# ## Step 2b: Reading the accounting standards and the ESMA guidance
#
# **Estimated run time: 5 to 20 seconds.**
#
# The second search collection contains the **guidance** against which the agent judges the company's reporting. It is built from the PDF files in the `standards` folder.
#
# **Accounting standards.** The PDFs are pages of the consolidated EU-endorsed text of the standards (Commission Regulation (EU) 2023/1803). Only the parts relevant to climate-related impairment are used:
#
# | File | Content used | Why it is relevant |
# |---|---|---|
# | `IAS_36.pdf` | IAS 36 Impairment of Assets, in full (with Appendices A and C if included) | Indicators, value in use, projection periods, disclosures |
# | `IAS_8.pdf` | IAS 8.27G–27I (judgements) and 31A–31I (sources of estimation uncertainty) | Disclosure of the key judgements and estimates behind an impairment test |
# | `IAS_16.pdf` | IAS 16.50–62A | Review of useful lives and depreciation after a closure decision |
# | `IAS_37.pdf` | IAS 37.36–47 | Measurement of provisions, e.g. decommissioning |
# | `IFRIC_1.pdf` | IFRIC 1, in full | Changes in the timing of decommissioning liabilities |
#
# IFRS 18 replaces IAS 1 from 2027. The paragraphs on judgements and estimation uncertainty (formerly IAS 1.122–133) were moved into IAS 8 with unchanged wording, which is why IAS 8 is used here; a 2025 report still cites them as IAS 1.122–133.
#
# **How the standards are cut.** In these PDFs every paragraph number stands at the left margin, either on its own line ("12") or in front of the text ("27A An entity ..."). The parser reads the PDF line by line together with each line's position and font size. It drops page headers and footnotes (different font size), starts a new chunk at every paragraph number at the left margin, and keeps the last heading as the paragraph's title. A number is accepted only if it plausibly follows the previous one, so a number inside a sentence is not mistaken for a new paragraph. The result is **one chunk per numbered paragraph** with a label such as `IAS 36.12`. This is the natural unit of citation in accounting, and it lets Step 5 check every cited paragraph exactly.
#
# **Section tags (added in the CP1 version).** A paragraph number alone says little about what a paragraph is for: IAS 36.12 (indicators of impairment) and IAS 36.111 (indicators that an impairment loss may be *reversed*) use very similar words, and a similarity search cannot tell them apart. Every paragraph is therefore tagged with the section of the standard it belongs to, taken from the standard's own structure (e.g. IAS 36.7–17 "Identifying an asset that may be impaired", IAS 36.109–125 "Reversing an impairment loss"). The tag is added to the text that is embedded in Step 3 and shown to the agent with every search result, so both the search and the agent can see which part of the standard a paragraph comes from. The tags are generic: they describe the standard, not the test company. Paragraphs that only read "[Deleted]" are removed, because the first CP1 run showed that such very short passages outrank real paragraphs for short queries.
#
# **ESMA guidance.** ESMA (the European Securities and Markets Authority) coordinates the enforcement of IFRS by national regulators and publishes what it expects issuers to disclose, for example on climate-related matters and on the consistency between financial statements and sustainability statements. It is therefore the regulator's view of "good connectivity". ESMA publications do not use the paragraph numbering of a standard, so every PDF whose name starts with `ESMA` is cut **page by page into passages of at most 200 words**, following its text blocks. Page headers and footers are removed, and each passage is cited as `ESMA p.<page>`.
# ==================================================================================================

# Source of the standards: Commission Regulation (EU) 2023/1803 adopting certain international accounting
# standards (consolidated version).
# Copyright notice printed in the regulation for the IFRS texts:
#   "Reproduction allowed within the European Economic Area. All existing rights reserved outside the EEA,
#    with the exception of the right to reproduce for the purposes of personal use or other fair dealing.
#    Further information can be obtained from the IASB at www.iasb.org"
# The texts are read from the PDF files at run time; no standard or ESMA text is stored in this notebook.
import os, re, glob   # re-imported so that this cell also runs on its own
import pymupdf        # PDF reader that also returns the position and font size of every line

if "STANDARDS_FOLDER" not in globals():      # normally defined in Step 1a; default if this cell runs alone
    STANDARDS_FOLDER = "/content/standards"

# ---------------------------------------------------------------------------------------------
# Which standards and which paragraphs are used.
# "paragraphs": None = the whole standard; a list of (first, last) = only these paragraph ranges
# ("50" to "62" also includes lettered paragraphs such as 62A).
# ---------------------------------------------------------------------------------------------
STANDARD_FILES = [
    {"standard": "IAS 36",  "file": "IAS_36.pdf",  "heading": "INTERNATIONAL ACCOUNTING STANDARD 36", "paragraphs": None},
    # Judgements (27G-27I, formerly IAS 1.122-124) and estimation uncertainty (31A-31I, formerly IAS 1.125-133)
    {"standard": "IAS 8",   "file": "IAS_8.pdf",   "heading": "INTERNATIONAL ACCOUNTING STANDARD 8",
     "paragraphs": [("27G", "27I"), ("31A", "31I")]},
    {"standard": "IAS 16",  "file": "IAS_16.pdf",  "heading": "INTERNATIONAL ACCOUNTING STANDARD 16", "paragraphs": [("50", "62")]},
    {"standard": "IAS 37",  "file": "IAS_37.pdf",  "heading": "INTERNATIONAL ACCOUNTING STANDARD 37", "paragraphs": [("36", "47")]},
    {"standard": "IFRIC 1", "file": "IFRIC_1.pdf", "heading": "IFRIC INTERPRETATION 1",               "paragraphs": None},
]


def find_file(file_name):
    """Look for a file in the standards folder (then in /content); upper/lower case does not matter."""
    for folder in (STANDARDS_FOLDER, "/content", "."):
        if os.path.isdir(folder):
            for name in os.listdir(folder):
                if name.lower() == file_name.lower():
                    return os.path.join(folder, name)
    return None


# =============================================================================================
# Part A: the accounting standards (one chunk per numbered paragraph)
# =============================================================================================

# Markers printed in the consolidated EU text to show amendments, e.g. "▼B", "►M9 ... ◄"
MARKERS = re.compile(r"[▼►]\s?(B|M\d+|C\d+|A\d+)\b|◄")
# Footnote numbers inside the text, printed as "( 54 )"
FOOTNOTE_REF = re.compile(r"\( \d+ \)")


def letter_spaced_to_words(line):
    """Some headings are printed letter by letter ("D i s c l o s u r e  o f"). Rebuild the words:
    a wider gap between two letters (more than 3.5 points) marks the end of a word."""
    chars = [c for span in line["spans"] for c in span["chars"] if c["c"] != " "]   # all letters with positions
    text = chars[0]["c"]
    for before, after in zip(chars, chars[1:]):                  # look at every pair of neighbouring letters
        gap = after["bbox"][0] - before["bbox"][2]               # horizontal distance between the two letters
        text += (" " if gap > 3.5 else "") + after["c"]
    return text


def pdf_to_lines(path):
    """Read the PDF and return the body text as a list of (text, at_left_margin) pairs.
    Page headers, footers and footnotes use a different font size than the body text (about 8.4 pt),
    so only lines between 8 and 9 pt are kept. 'at_left_margin' is True for lines that start further
    left than the normal text: this is where paragraph numbers stand."""
    lines = []
    with pymupdf.open(path) as pdf:
        for page in pdf:
            page_lines, previous_spaced = [], False
            # "rawdict" gives every line with its position, font size and single characters
            for block in page.get_text("rawdict")["blocks"]:
                for line in block.get("lines", []):
                    spans = [s for s in line["spans"] if "".join(c["c"] for c in s["chars"]).strip()]
                    if not spans or not (8.0 <= spans[0]["size"] <= 9.0):     # header, footer or footnote
                        continue
                    text = "".join(c["c"] for s in line["spans"] for c in s["chars"])
                    spaced = bool(re.fullmatch(r"(\S ){3,}\S? ?", text.strip() + " "))   # letter-spaced heading?
                    if spaced:
                        text = letter_spaced_to_words(line)
                    text = FOOTNOTE_REF.sub("", MARKERS.sub("", text)).replace("\xa0", " ").strip()
                    if text and spaced and previous_spaced:     # a letter-spaced heading over two lines: join them
                        page_lines[-1] = (page_lines[-1][0] + " " + text, page_lines[-1][1])
                    elif text:
                        page_lines.append((text, line["bbox"][0]))   # keep the text and its left x-position
                    previous_spaced = spaced
            if page_lines:
                margin = min(x for _, x in page_lines)          # left-most x-position on this page
                lines += [(text, x < margin + 8) for text, x in page_lines]
    return lines


# Patterns that recognise the start of a standard and the start of a paragraph
STANDARD_HEADING = re.compile(r"^(INTERNATIONAL ACCOUNTING STANDARD \d+|INTERNATIONAL FINANCIAL REPORTING STANDARD \d+"
                              r"|IFRIC INTERPRETATION \d+|SIC INTERPRETATION \d+)$")
# In both patterns the three groups in brackets are: (prefix letters, e.g. "A" of A15) (the number) (suffix letters, e.g. "A" of 62A)
NUMBER_ONLY = re.compile(r"^([A-Z]{0,2})(\d{1,3})([A-Z]{0,2})$")                   # a line with only "12", "A15", "62A"
PARAGRAPH_START = re.compile(r"^([A-Z]{0,2})(\d{1,3})([A-Z]{0,2}) (?=[A-Z\[(‘'])")  # "27A An entity shall ..."


def standard_section(lines, heading):
    """Keep only the lines of one standard: from its heading to the heading of the next standard."""
    texts = [text for text, _ in lines]
    if heading not in texts:
        return None                                    # the file does not contain this standard
    start = texts.index(heading)
    end = start + 1
    while end < len(lines) and not STANDARD_HEADING.match(texts[end]):
        end += 1                                       # move forward until the next standard begins
    return lines[start + 1:end]


def looks_like_heading(line):
    """A short line that starts with a capital letter and has no final punctuation, e.g. 'Going concern'."""
    return len(line) < 90 and line[0].isupper() and not re.search(r"[.;:,)]$", line)


def chunk_standard(lines, standard):
    """One chunk per numbered paragraph, labelled e.g. 'IAS 36.12', with the last heading as its title."""
    chunks, current, title = [], None, ""
    last = {}   # last accepted paragraph number per prefix ('' = main text, 'A' = Appendix A, ...)
    for line, at_margin in lines:
        m = NUMBER_ONLY.match(line) or PARAGRAPH_START.match(line)
        if m and at_margin:                                       # a candidate paragraph number at the margin
            prefix, number, suffix = m.group(1), int(m.group(2)), m.group(3)   # e.g. "62A" -> "", 62, "A"
            previous = last.get(prefix)
            # Accept the number only if it plausibly follows the previous paragraph number. This filters out
            # numbers at the margin that are not paragraph numbers, e.g. a year or an amount in a table:
            # the number must be larger than the previous one by at most 30, or equal with a letter (62 -> 62A).
            plausible = ((previous is not None and (previous < number <= previous + 30 or (number == previous and suffix)))
                         or not last                              # the very first paragraph of the standard
                         or (previous is None and number == 1))   # the start of an appendix (A1, C1, ...)
            if plausible:
                # Heading lines at the end of the previous paragraph belong to the new paragraph's title
                if current is not None:
                    heading_lines = []
                    while current["lines"] and looks_like_heading(current["lines"][-1]):
                        heading_lines.insert(0, current["lines"].pop())
                    if heading_lines:
                        title = " ".join(heading_lines)
                last[prefix] = number
                text_start = line[m.end():].strip()               # text after the number on the same line, if any
                current = {"id": f"{standard}.{prefix}{number}{suffix}", "number": number, "suffix": suffix,
                           "prefix": prefix, "title": title, "lines": [text_start] if text_start else []}
                chunks.append(current)
                continue
        if re.match(r"^Appendix [A-Z]$", line):                   # an appendix starts: the previous paragraph ends
            current = None
        if current is None:
            if looks_like_heading(line):
                title = line                                      # heading before paragraph 1 or an appendix
        else:
            current["lines"].append(line)                         # normal text: belongs to the current paragraph
    for chunk in chunks:                                          # join the lines of every paragraph into one text
        text = ""
        for line in chunk.pop("lines"):
            if text.endswith("\xad"):                             # soft hyphen: a word was split ("cumu-lative")
                text = text[:-1] + line
            elif text.endswith("-"):                              # e.g. "paragraphs 80-" + "99"
                text += line
            else:
                text = (text + " " + line).strip()
        chunk["text"] = text.replace("\xad", "")
    return chunks


def in_ranges(paragraph, ranges):
    """Is a paragraph (e.g. 27G) inside one of the ranges, e.g. ("27G", "27I")? ("50", "62") also includes 62A."""
    if paragraph["prefix"]:                  # appendix paragraphs (A1, C1, ...) are never part of an extract
        return False
    key = (paragraph["number"], paragraph["suffix"])
    for first, last in ranges:
        f = re.match(r"(\d+)([A-Z]*)", first)
        l = re.match(r"(\d+)([A-Z]*)", last)
        if (int(f.group(1)), f.group(2)) <= key <= (int(l.group(1)), l.group(2) or "ZZ"):
            return True
    return False


# Check that all standard files are present before reading anything
missing = [s["file"] for s in STANDARD_FILES if not find_file(s["file"])]
if missing:
    raise FileNotFoundError(f"Standard files missing in {STANDARDS_FOLDER}: {', '.join(missing)}")

ias_chunks = []   # the second search collection: guidance passages (standards + ESMA)
# For every standard: read the PDF line by line, keep the part of this standard, cut it into paragraphs,
# and keep only the paragraph ranges listed in STANDARD_FILES
for s in STANDARD_FILES:
    path = find_file(s["file"])
    section = standard_section(pdf_to_lines(path), s["heading"])         # only the lines of this standard
    if section is None:
        raise ValueError(f"{path} does not contain the heading '{s['heading']}'.")
    paragraphs = chunk_standard(section, s["standard"])                  # one chunk per paragraph
    if s["paragraphs"]:
        paragraphs = [p for p in paragraphs if in_ranges(p, s["paragraphs"])]   # keep only the selected ranges
    if not paragraphs:
        raise ValueError(f"No paragraphs found in {path}. It may be a scanned PDF without text.")
    for p in paragraphs:
        p["source_type"] = "standard"                                     # to tell standards and ESMA apart
    print(f"{s['standard']}: {len(paragraphs)} paragraphs ({paragraphs[0]['id']} ... {paragraphs[-1]['id']})")
    ias_chunks += paragraphs

# ---------------------------------------------------------------------------------------------
# Section tags (CP1 version): the part of the standard every paragraph belongs to.
# The ranges follow the headings of the standards themselves, e.g. IAS 36.7-17 is the section
# "Identifying an asset that may be impaired". Each entry: (standard, first paragraph, last paragraph, tag).
# ---------------------------------------------------------------------------------------------
SECTION_TAGS = [
    ("IAS 36", 1, 6, "IAS 36 objective, scope and definitions"),
    ("IAS 36", 7, 17, "IAS 36 identifying an asset that may be impaired: indicators of impairment"),
    ("IAS 36", 18, 29, "IAS 36 measuring recoverable amount: general and fair value less costs of disposal"),
    ("IAS 36", 30, 57, "IAS 36 measuring value in use: cash flow projections and discount rate"),
    ("IAS 36", 58, 64, "IAS 36 recognising and measuring an impairment loss"),
    ("IAS 36", 65, 108, "IAS 36 cash-generating units and goodwill"),
    ("IAS 36", 109, 125, "IAS 36 reversing an impairment loss (not for identifying a new impairment)"),
    ("IAS 36", 126, 137, "IAS 36 disclosure"),
    ("IAS 36", 138, 999, "IAS 36 transitional provisions and effective date"),
    ("IAS 8", 1, 999, "IAS 8 disclosure of judgements and sources of estimation uncertainty"),
    ("IAS 16", 1, 999, "IAS 16 depreciation and review of useful life"),
    ("IAS 37", 1, 999, "IAS 37 measurement of provisions"),
    ("IFRIC 1", 1, 999, "IFRIC 1 changes in decommissioning liabilities"),
]
APPENDIX_TAGS = {"A": "IAS 36 Appendix A: present value techniques for value in use",
                 "C": "IAS 36 Appendix C: goodwill and non-controlling interests"}


def section_tag(chunk):
    """The section tag of one guidance passage, e.g. 'IAS 36 identifying an asset that may be impaired: ...'."""
    if chunk.get("source_type") == "esma":
        return "ESMA guidance on climate-related matters in financial statements"
    standard = chunk["id"].rsplit(".", 1)[0]               # "IAS 36.12" -> "IAS 36"
    if chunk.get("prefix"):                                # appendix paragraphs, e.g. IAS 36.A15
        return APPENDIX_TAGS.get(chunk["prefix"], f"{standard} appendix")
    for std, first, last, tag in SECTION_TAGS:
        if std == standard and first <= chunk.get("number", 0) <= last:
            return tag
    return standard


if not any(c["id"].startswith("IAS 36.A") for c in ias_chunks):
    print("Note: Appendices A and C of IAS 36 are not in IAS_36.pdf; the main text is used.")

# =============================================================================================
# Part B: ESMA guidance (passages of at most 200 words per page, cited as "ESMA p.<page>")
# =============================================================================================
ESMA_MAX_WORDS = 200


def chunk_esma(path, label):
    """Cut an ESMA PDF into passages. Text blocks are taken page by page in reading order; blocks in the top
    and bottom 7% of the page (running headers, footers, page numbers) are dropped. Consecutive blocks are
    combined until a passage would exceed ESMA_MAX_WORDS words. A short block without final punctuation
    is treated as a heading and becomes the title of the following passages."""
    chunks = []
    with pymupdf.open(path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            height = page.rect.height
            title, buffer = "", []
            # Each block is (x0, y0, x1, y1, text, block_no, block_type); type 0 = text, 1 = image
            for x0, y0, x1, y1, text, _, kind in page.get_text("blocks", sort=True):
                text = re.sub(r"\s+", " ", text).strip()
                if kind != 0 or not text or y1 < 0.07 * height or y0 > 0.93 * height:
                    continue                                       # image, empty block, header or footer
                if len(text.split()) <= 12 and not re.search(r"[.;:]$", text):
                    if buffer:                                     # a heading closes the current passage
                        chunks.append({"title": title, "text": " ".join(buffer), "page": page_number})
                        buffer = []
                    title = text
                    continue
                if buffer and len(" ".join(buffer + [text]).split()) > ESMA_MAX_WORDS:
                    chunks.append({"title": title, "text": " ".join(buffer), "page": page_number})
                    buffer = []
                buffer.append(text)
            if buffer:                                             # the rest of the page
                chunks.append({"title": title, "text": " ".join(buffer), "page": page_number})
    # Very long single blocks are cut into windows of ESMA_MAX_WORDS words
    result = []
    for c in chunks:
        words = c["text"].split()
        for start in range(0, len(words), ESMA_MAX_WORDS):
            result.append({"id": f"{label} p.{c['page']}", "title": c["title"],
                           "text": " ".join(words[start:start + ESMA_MAX_WORDS]), "source_type": "esma"})
    return result


esma_files = sorted(f for f in glob.glob(os.path.join(STANDARDS_FOLDER, "*.pdf"))
                    if os.path.basename(f).lower().startswith("esma"))
for n, path in enumerate(esma_files, start=1):
    label = "ESMA" if len(esma_files) == 1 else f"ESMA{n}"          # several ESMA files: ESMA1, ESMA2, ...
    passages = chunk_esma(path, label)
    print(f"{label}: {len(passages)} passages from {os.path.basename(path)}")
    ias_chunks += passages
if not esma_files:
    print("No ESMA document found (file name starting with 'ESMA'): the agent uses the standards only.")

# Paragraphs that only say "[Deleted]" carry no content, but because they are so short they can rank
# high for short queries (e.g. "IAS 36.12"). They are removed from the guidance collection.
ias_chunks = [c for c in ias_chunks if c["text"].strip().strip("[]. ").lower() != "deleted"]

# Section tag of every guidance passage (standards and ESMA), used in Steps 3 and 4a
for c in ias_chunks:
    c["section"] = section_tag(c)

print(f"\nGuidance collection: {len(ias_chunks)} passages in total")
print("Example:", ias_chunks[11]["id"], "|", ias_chunks[11]["section"], "|", ias_chunks[11]["title"], "|",
      ias_chunks[11]["text"][:200], "...")

# ==================================================================================================
# ## Step 3: Embeddings and the two search tools
#
# **Estimated run time: 30 seconds to 2 minutes** (download of the embedding model on first use, then the encoding of all passages on the CPU).
#
# This step implements the retrieval part of **Retrieval-Augmented Generation (RAG)**. Every passage is turned into a vector (a list of 384 numbers that represents its meaning) with the free `all-MiniLM-L6-v2` model, which is small enough to run on Colab's CPU. A search query is turned into a vector in the same way, and the passages with the highest **cosine similarity** to the query are returned. Similar meanings give similar vectors, so the search also finds passages that use different words than the query.
#
# The passages are kept in **two separate collections**, and the agent receives one search tool for each:
#
# * `search_company_report(query, doc)` searches the company reports. The `doc` argument is a **metadata filter**: `"sustainability"`, `"financial"` or `"any"`. The filter forces evidence from the intended side of the reporting, which is the core of a connectivity check. Pages labelled `mixed` are included in both filters.
# * `search_guidance(query)` searches the accounting standards and the ESMA guidance. Results carry their paragraph label (e.g. `IAS 36.12`) or page label (e.g. `ESMA p.7`).
#
# Keeping the collections apart lets the agent decide *what kind* of evidence it needs at each step, and prevents company text and standard text from competing in one ranking. Each passage is embedded together with its section heading or paragraph title, so headings also contribute to the match. Guidance paragraphs are also embedded with their section tag from Step 2b.
#
# **Retrieval changes in the CP1 version.** A guidance search now returns the **6** most similar paragraphs instead of 3, because the paragraph the agent needs (e.g. the list of indicators in IAS 36.12) was often ranked fourth or fifth behind paragraphs with similar wording from other sections. Every result shows its section tag. When the query itself names a paragraph label (e.g. "IAS 36.12" or "IAS 36.14"), that paragraph is looked up **exactly** and placed first: the agent can then read a paragraph it already knows it needs, instead of relying on similarity alone. The embedding model stays `all-MiniLM-L6-v2`; a larger model would be slower on Colab's CPU, and the section tags address the main weakness at no extra cost. The last lines run one example search per tool to show what the agent will see.
# ==================================================================================================

import re                                              # finds paragraph labels in a query
import numpy as np                                     # vector maths
from sentence_transformers import SentenceTransformer  # the embedding model library

# Load the embedding model. It is downloaded once (about 90 MB) and then runs locally on Colab's CPU,
# so embedding the passages costs no API calls and sends no document text to an external service.
embedder = SentenceTransformer('all-MiniLM-L6-v2')     # small, free model; each text becomes 384 numbers

# Embed every passage once. The heading/title is added in front of the text, so it also helps the search.
# The result is a matrix: one row (384 numbers) per passage, in the same order as the passage lists.
report_vectors = embedder.encode([f"{c['section']}. {c['text']}" for c in report_chunks], show_progress_bar=True)
# Guidance passages: label, section tag (Step 2b), title and text
ias_vectors = embedder.encode([f"{c['id']} ({c['section']}) {c['title']}. {c['text']}" for c in ias_chunks],
                              show_progress_bar=True)


def cosine_similarity(query_vec, matrix):
    """Cosine similarity between one query vector and every row of a matrix.
    1 = same direction (very similar meaning), 0 = unrelated."""
    query_norm = query_vec / np.linalg.norm(query_vec)                       # scale the query to length 1
    matrix_norms = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)    # scale every passage to length 1
    # "@" multiplies the matrix with the vector: one dot product per passage. For vectors of length 1
    # the dot product equals the cosine of the angle between them, i.e. the cosine similarity.
    return matrix_norms @ query_norm                                         # one score per passage


# top-k: how many passages one search returns. More passages give the agent more context but make every
# prompt longer. CP1 version: 6 guidance paragraphs (before: 3), because the right paragraph was often
# ranked just below the top 3; the company search stays at 5 passages.
REPORT_TOP_K = 5   # number of passages returned by one company search
IAS_TOP_K = 6      # number of passages returned by one guidance search


def search_company_report(query, doc="any", k=REPORT_TOP_K):
    """TOOL 1: search the company reports. doc = 'sustainability', 'financial' or 'any' (metadata filter)."""
    scores = cosine_similarity(embedder.encode(query), report_vectors)       # similarity of the query to every chunk
    doc = str(doc).lower()                     # accept "Financial", "FINANCIAL", ... as well
    # Which page labels are allowed by the filter ('mixed' pages are always allowed)
    allowed = {"sustainability": {"sustainability", "mixed"},
               "financial": {"financial", "mixed"}}.get(doc, {"sustainability", "financial", "mixed"})
    # Sort all chunks from most to least similar, keep only allowed ones, take the best k.
    # np.argsort sorts from low to high and returns positions; [::-1] reverses the order (best first).
    ranked = [i for i in np.argsort(scores)[::-1] if report_chunks[i]["part"] in allowed][:k]
    # Return only what the agent needs: citation label, part, section heading, score and the text itself
    return [{"source": report_chunks[i]["label"], "part": report_chunks[i]["part"],
             "section": report_chunks[i]["section"], "score": round(float(scores[i]), 3),
             "text": report_chunks[i]["text"]} for i in ranked]


def search_guidance(query, k=IAS_TOP_K):
    """TOOL 2: search the guidance collection (IAS 36, IAS 8, IAS 16, IAS 37, IFRIC 1 and ESMA)."""
    scores = cosine_similarity(embedder.encode(query), ias_vectors)          # similarity to every guidance passage
    # Exact lookup: paragraph labels named in the query, e.g. "IAS 36.12" or "IAS 36 para 14", come first
    named = {f"{kind} {std}.{par}" for kind, std, par in
             re.findall(r"(IAS|IFRS|IFRIC)\s*(\d+)\s*(?:[.,]|para(?:graph)?s?)\s*([A-Z]{0,2}\d+[A-Z]?)", str(query), re.I)}
    exact = [i for i, c in enumerate(ias_chunks) if c["id"] in {n.upper() for n in named}]
    # Then the most similar passages (np.argsort sorts from low to high; [::-1] puts the best first)
    ranked = exact + [i for i in np.argsort(scores)[::-1] if i not in exact]
    ranked = ranked[:max(k, len(exact))]
    return [{"paragraph": ias_chunks[i]["id"], "section": ias_chunks[i]["section"], "title": ias_chunks[i]["title"],
             "score": round(float(scores[i]), 3), "text": ias_chunks[i]["text"]} for i in ranked]


# The agent names a tool as text (e.g. "search_guidance"); this dictionary translates the name into the
# Python function. The agent can only call the tools registered here (a "tool registry": the model can only choose, not run arbitrary code)
TOOLS = {"search_company_report": search_company_report, "search_guidance": search_guidance}

# One example search per tool, to show what the agent receives
for hit in search_company_report("closure of a power station before the end of its useful life", doc="sustainability", k=2):
    print(f"[{hit['score']}] {hit['source']} | {hit['section']}: {hit['text'][:120]}...")
for hit in search_guidance("indications that an asset may be impaired", k=2):
    print(f"[{hit['score']}] {hit['paragraph']} {hit['title']}: {hit['text'][:120]}...")

# ==================================================================================================
# ## Step 4a: The review question and the agent's instructions
#
# **Estimated run time: under 1 second** (definitions only, no model call).
#
# **Review question.** This version of the notebook works on one review question, formulated as a general question that any reviewer of a climate-exposed company would ask. It names no company, asset, year or number, so it does not steer the agent towards the planted findings and can be reused for any company.
#
# * **CP1, impairment indicators:** do climate-related events, decisions and risks in the sustainability reporting (for example closure or phase-out decisions, new regulation, physical climate events) appear in the indicator assessment of the impairment test? IAS 36.9 requires an entity to assess at each reporting date whether there is any indication that an asset may be impaired, and IAS 36.12 lists external and internal indicators, such as adverse changes in the legal or market environment, physical damage, plans to discontinue an operation and evidence that performance is worse than expected.
#
# **Coverage rule.** The review question names the type of financial-statement note it concerns (the impairment note). The agent is told to search it, and Step 4b refuses a final answer until a financial search result from that note type has been seen. A note type is recognised by generic accounting terms (e.g. "impairment", "recoverable amount"), never by anything specific to the test company.
#
# **Sustainability coverage rule (added after the first CP1 run).** In the first live CP1 run the agent searched the sustainability statement only once, found the one matter that the statement itself links to the impairment note (the good link), and stopped after five steps, accepting the financial statements' "no indicators" statement for the other assets. The review question names three kinds of climate matter (physical events, regulatory and market changes, transition decisions). The agent must now run a separate sustainability search for each of them before it may finish; a search counts for a topic when its query contains one of the topic's generic words (e.g. "storm", "drought" or "physical" for physical events), and one search counts for at most one topic, so a single query that lists all three does not replace three focused searches. Two prompt rules were added at the same time: a "no indicators" statement is not evidence of good connectivity unless it agrees with the sustainability facts for the same asset, and every asset linked to a climate matter must be checked. These changes are generic and the answer key was not changed; they must be disclosed as a design iteration.
#
# **Instructions (system prompt).** The prompt defines the agent's role, its two tools, a four-step working method and a strict output format:
#
# * **Working method:** search the sustainability statement for climate facts, search the financial statements for the treatment of the same matter, search the guidance for the applicable requirement, then compare. This mirrors how a human connectivity review is done.
# * **One JSON object per step:** either a tool call or the final answer. A fixed machine-readable format lets the code execute tool calls and check findings automatically.
# * **Finding structure:** each finding contains the sustainability evidence and the financial evidence (both as word-for-word quotes with page labels), the accounting question, one to three guidance references (most relevant first), an **assessment** (`clear`, `partial`, `apparently inconsistent`, `indeterminate`), a **class** (`observed discrepancy`, `possible disclosure improvement`, `question needing more evidence`, `good connectivity`), the remaining uncertainty and a suggested follow-up. Up to five findings are allowed, because one review question can concern several assets.
# * **Citing the guidance (CP1 version):** the instructions contain a short map of IAS 36: indicators are in IAS 36.7–17 (with the list of indicators in IAS 36.12), measurement in 18–57, recognition in 58–64, reversals in 109–125 and disclosure in 126–137. The agent is asked to cite, for each finding, the paragraphs that support that specific finding (for example the indicator that applies to it) rather than copying one reference into every finding, and not to cite the reversal section for a new impairment. The map only describes the structure of the standard, which any reviewer knows; it does not refer to the test company.
# * **Rules against hallucination:** use only search results, never invent quotes or references, say "not found" when evidence is missing, report good links as well as gaps, and keep uncertainty visible.
#
# The helper functions build the prompt for each step from the instructions, the review question and the history of earlier steps, and read Gemma's JSON answer robustly, because the model sometimes adds code fences or a sentence around the JSON.
# ==================================================================================================

import json   # re-imported so that this cell also runs on its own

# ---------------------------------------------------------------------------------------------
# The review question (a general question, not tailored to any company). This version runs CP1 only.
# The question is a dictionary with an id (used in the results and in the answer key), the question
# text (copied into every prompt) and the note types required by the coverage rule.
# ---------------------------------------------------------------------------------------------
CHECKPOINTS = [
    {"id": "CP1", "question": "Impairment indicators: do events, decisions or climate risks described in the sustainability "
                              "reporting (for example closure or phase-out decisions, new regulation, physical climate events) "
                              "appear in the impairment indicator assessment in the financial statements?",
     "coverage": ["impairment"],
     # Sustainability coverage (added after the first CP1 run): the three kinds of climate matter named in the
     # question, each of which must have been the subject of its own sustainability search before finishing
     "sustainability_coverage": ["physical climate events", "regulatory and market changes", "transition plan decisions"]},
]

# ---------------------------------------------------------------------------------------------
# Sustainability coverage rule (added after the first CP1 run, in which the agent searched the sustainability
# statement only once and stopped after the first matter it found). A topic counts as searched when the
# agent has run a sustainability search whose QUERY contains one of the topic's words. Using the query
# (not the results) makes the agent search each kind of matter separately. The words are generic climate
# terms, the same for any company.
# ---------------------------------------------------------------------------------------------
SUSTAINABILITY_TOPICS = {
    "physical climate events": ["physical", "storm", "flood", "drought", "heat", "weather", "wildfire", "temperature", "water"],
    "regulatory and market changes": ["regulat", "legislat", "law", "rule", "policy", "carbon price", "market"],
    "transition plan decisions": ["transition plan", "closure", "close", "phase", "cease", "retire", "decommission", "shut"],
}

# ---------------------------------------------------------------------------------------------
# Coverage rule: the kinds of notes in the financial statements that must have been searched before
# the agent may finish a review question (field "coverage" above). A note type counts as searched when
# a financial search result contains one of its words. The words are generic accounting terms, the
# same for any company, so the rule does not point the agent to any particular finding.
# ---------------------------------------------------------------------------------------------
NOTE_TYPES = {
    "property, plant and equipment": ["property, plant and equipment", "useful life", "useful lives", "depreciat"],
    "impairment": ["impairment", "recoverable amount", "value in use", "cash-generating unit"],
    "provisions": ["provision", "decommission", "restoration", "dismantl"],
}
# Word stems such as "depreciat" or "dismantl" also match "depreciation", "depreciated", "dismantling", ...

# ---------------------------------------------------------------------------------------------
# The agent's instructions (the fixed part of every prompt)
# The text between the triple quotes is sent to Gemma word for word, so it contains no code comments.
# Its parts, from top to bottom: role and task; the two tools and what their results look like;
# the working method; the required JSON format for a tool call or the final answer; the fields of a
# finding with their allowed values; and the rules against hallucination.
# ---------------------------------------------------------------------------------------------
AGENT_INSTRUCTIONS = """
You are a connectivity review agent. You help a reporting specialist check whether a company's sustainability
reporting and its financial statements tell a consistent story about climate-related impairment of assets (IAS 36).
You cannot see the documents directly. You can only request ONE tool call per step, and you will be told the result.

Available tools:
- search_company_report(query, doc): searches the company documents. doc must be "sustainability", "financial" or "any".
  Results are labelled with document code and page, e.g. "SR p.12" or "FS p.17", followed by the part of the report
  (sustainability, financial, or mixed if unknown) and the section heading.
- search_guidance(query): searches the guidance (6 results per search, each with its paragraph label and the section of
  the standard it belongs to; a paragraph label in the query, e.g. "IAS 36.14", returns that paragraph first): IAS 36 in full plus related extracts (IAS 8.27G-27I and 31A-31I on
  judgements and estimation uncertainty, formerly IAS 1.122-133; IAS 16.50-62A; IAS 37.36-47; IFRIC 1) and, if available,
  ESMA guidance on climate-related matters. Results are labelled with standard and paragraph, e.g. "IAS 36.12" or
  "IAS 16.51", or with the ESMA page, e.g. "ESMA p.7".

Method: (1) search the sustainability reporting for relevant climate facts; (2) search the financial statements for how the
same matter is treated, in every type of note that the review question names (do not stop at the first note you find); (3) search the guidance for the applicable requirement; (4) compare and finish. Use specific search
queries (names of assets, numbers, years) once you know them. You may search several times.

RESPONSE FORMAT - respond with ONLY one JSON object, no other text, no markdown code fences, in one of two shapes:

To use a tool:
{"thought": "why you take this step", "action": "search_company_report", "action_input": {"query": "...", "doc": "financial"}}

To finish:
{"thought": "why you are done", "final_answer": [ <0 to 5 findings> ]}

Each finding is a JSON object with exactly these keys:
{"title": "short title",
 "sustainability_evidence": "short quote copied word for word from a search result",
 "sustainability_source": "document code and page, e.g. SR p.12",
 "financial_evidence": "short quote copied word for word from a search result",
 "financial_source": "document code and page, e.g. FS p.17",
 "accounting_question": "the accounting question this raises",
 "ias36_paragraph": "one to three guidance labels exactly as shown in the search results, most relevant first, separated by commas, e.g. IAS 36.12, IAS 36.17, IAS 16.51 or ESMA p.7",
 "assessment": "clear" or "partial" or "apparently inconsistent" or "indeterminate",
 "finding_class": "observed discrepancy" or "possible disclosure improvement" or "question needing more evidence" or "good connectivity",
 "uncertainty": "what you could not verify",
 "suggested_follow_up": "a concrete next step for the reviewer"}

Rules:
- Use ONLY information from the search results. Never invent quotes, numbers, page numbers or paragraph numbers.
- If evidence for one side is missing, write "not found" and use assessment "indeterminate".
- Use "clear" with class "good connectivity" when both reports are consistent and clearly linked. Report good links too.
- Use "apparently inconsistent" only when the two reports state facts that contradict each other.
- Use "partial" when the link exists but is incomplete or unexplained.
- Keep uncertainty visible: say what extra evidence would be needed.
- Only report findings that answer the current review question.
- A statement in the financial statements that there are no indicators of impairment, or that an event was temporary,
  is NOT by itself evidence of good connectivity. Compare it with the facts in the sustainability reporting for the same
  asset: if the sustainability reporting describes a lasting or significant effect, report a gap.
- Check EVERY asset that the sustainability reporting links to a climate event, a regulatory or market change or a
  transition decision, not only the first one you find. Report one finding per asset.

Citing the guidance:
- Map of IAS 36: indicators of impairment are in IAS 36.7-17 (IAS 36.9: assess indicators at each reporting date and
  estimate the recoverable amount if there is one; IAS 36.12: list of external and internal indicators; IAS 36.14:
  evidence from internal reporting that performance is worse than expected; IAS 36.17: review of useful life when there
  is an indicator). Measurement of recoverable amount and value in use is in IAS 36.18-57, recognition of an impairment
  loss in IAS 36.58-64, cash-generating units and goodwill in IAS 36.65-108, REVERSAL of an impairment loss in
  IAS 36.109-125 and disclosure in IAS 36.126-137.
- Do not cite the reversal paragraphs (IAS 36.109-125) for a possible new impairment.
- For each finding, cite the paragraphs that support THAT finding (for example the indicator in IAS 36.12 that applies to
  it), not the same list for every finding. Search the guidance for the specific indicator if you have not seen it yet.
"""


def build_agent_prompt(checkpoint, history, last_step=False):
    """Build the full prompt for one step: instructions + company + review question + all earlier steps.
    Gemma has no memory between calls, so every call receives the whole history again. The prompt
    therefore grows with every step, which is one reason for the step limit in Step 4b."""
    prompt = AGENT_INSTRUCTIONS + f"\n\nCOMPANY: {COMPANY}, reporting year {YEAR}\n"
    prompt += f"REVIEW QUESTION ({checkpoint['id']}): {checkpoint['question']}\n"
    # Coverage rule: tell the agent which kinds of financial-statement notes it must search before finishing
    prompt += f"Before finishing, search the financial statements for these note types: {', '.join(checkpoint.get('coverage', []))}.\n"
    if checkpoint.get("sustainability_coverage"):
        prompt += ("Before finishing, run a separate sustainability search for each of these topics: "
                   f"{', '.join(checkpoint['sustainability_coverage'])}.\n")
    prompt += "\n"
    for turn in history:                       # earlier actions and their results ("observations")
        prompt += turn + "\n"
    if last_step:                              # on the last allowed step the agent must finish
        prompt += "\nThis is your LAST step: respond now with final_answer, based on what you have found."
    prompt += "\nRespond now with a single JSON object."   # repeated at the end, where the model pays most attention
    return prompt


def parse_json(raw_text):
    """Turn Gemma's answer into a Python dictionary. Code fences (```json) and any text around the JSON
    are removed by cutting out the part between the first '{' and the last '}'. Returns None on failure."""
    text = raw_text.strip().replace("```json", "").replace("```", "")   # remove Markdown code fences
    start, end = text.find("{"), text.rfind("}")   # position of the first "{" and the last "}" (-1 = not found)
    if start == -1 or end == -1:
        return None                            # no JSON object in the answer at all
    try:
        return json.loads(text[start:end + 1])     # convert the JSON text into a Python dictionary
    except json.JSONDecodeError:
        return None                            # the JSON is broken (e.g. a missing quote)


def format_observation(action, results):
    """Turn the tool results into short labelled text lines that are added to the agent's history.
    Every line starts with its label in square brackets, e.g. "[FS p.17 | financial | 14.1 Indicators] ...",
    so the agent can copy the exact label into its findings, and Step 5 can check it."""
    lines = []
    for r in results:
        if action == "search_guidance":
            lines.append(f"[{r['paragraph']} | {r['section']} | {r['title']}] {r['text']}")
        else:
            lines.append(f"[{r['source']} | {r['part']} | {r['section']}] {r['text']}")
    return "\n".join(lines) if lines else "No results."

print(f"{len(CHECKPOINTS)} review question defined ({', '.join(cp['id'] for cp in CHECKPOINTS)}); "
      f"instructions: {len(AGENT_INSTRUCTIONS.split())} words")

# ==================================================================================================
# ## Step 4b: The agent loop
#
# **Estimated run time: under 1 second** (definition only; the loop runs in Step 6).
#
# For each review question the agent runs a **thought → action → observation** loop, known as the ReAct pattern (reasoning and acting):
#
# 1. Gemma receives the prompt and answers with one JSON object: a *thought* and either an *action* (a tool call) or the *final answer*.
# 2. The code executes the requested tool and appends the result (the *observation*) to the history.
# 3. The loop repeats with the longer history until Gemma gives its findings or the step limit is reached.
#
# The agent therefore decides by itself which document to search, with which query, and when it has enough evidence. This is the difference to a single prompt: a 300-page report plus the standards does not fit well into one prompt, and a fixed retrieval step cannot follow up on facts it only discovers along the way (for example the name of a plant).
#
# **Guardrails built into the loop:**
#
# * **Evidence before conclusions:** a final answer is refused until the agent has searched the sustainability part, the financial part *and* the guidance. This prevents answers from the model's general knowledge.
# * **Error handling:** invalid JSON or an unknown tool name is reported back to the model as an observation instead of stopping the program, so the model can correct itself.
# * **Coverage of the sustainability topics (CP1 revision):** a final answer is refused until the agent has run a separate sustainability search for each of the three kinds of climate matter named in the review question (Step 4a).
# * **Coverage of the relevant notes:** a final answer is also refused until financial search results from every note type of the review question (Step 4a) have been seen, so the agent cannot stop after the first matching note.
# * **Step limit:** at most 10 steps for the review question (8 in the two-question version: CP1 alone has to cover several assets, and only one question is run); on the last step the agent is told to finish. This bounds run time and API cost.
# * **Audit trail:** every thought, action and result is printed and logged, so a human can follow and verify the agent's path.
# * **Retrieved references are recorded:** the code remembers which guidance paragraphs the agent has actually seen, which Step 5 uses to detect references cited from memory.
# ==================================================================================================

import json   # re-imported so that this cell also runs on its own

MAX_ITERATIONS = 10  # maximum number of steps for the review question (8 in the two-question version)


def run_agent(checkpoint, verbose=True):
    """Run the agent on one review question. Returns (findings, log); the log records every step.

    Overview of one step:  prompt -> Gemma -> JSON answer -> either (a) a tool call, whose result is added
    to the history, or (b) a final answer, which is accepted only if the guardrails are satisfied."""
    history = []              # text of all earlier steps, added to every new prompt
    searched = set()          # which parts the agent has seen so far: "sustainability", "financial", "guidance"
    retrieved_ias = set()     # guidance labels the agent has actually seen in search results
    covered = set()           # note types (NOTE_TYPES, Step 4a) seen in financial search results
    required = set(checkpoint.get("coverage", []))   # note types this review question requires
    sr_required = set(checkpoint.get("sustainability_coverage", []))   # sustainability topics to be searched
    sr_covered = set()        # sustainability topics already searched (from the agent's queries)
    log = []                  # structured record of every step (for the audit trail)
    if verbose:
        print(f"\n{'=' * 100}\n{checkpoint['id']}: {checkpoint['question']}\n{'=' * 100}")

    for step in range(1, MAX_ITERATIONS + 1):        # step = 1, 2, ..., MAX_ITERATIONS
        # 1. Ask Gemma for the next step
        prompt = build_agent_prompt(checkpoint, history, last_step=(step == MAX_ITERATIONS))
        raw = call_gemma(prompt)                     # Gemma's answer as plain text
        parsed = parse_json(raw)                     # ... converted into a dictionary (None if not valid JSON)

        # Guardrail: the answer is not valid JSON -> tell the model and let it try again
        if parsed is None:
            if verbose:
                print(f"Step {step}: answer was not valid JSON -> asking again")
            history.append("OBSERVATION: your last response was not valid JSON. Respond again using ONLY the required JSON format.")
            log.append({"step": step, "event": "invalid JSON", "raw": raw[:300]})
            continue                                 # go straight to the next step

        thought = parsed.get("thought", "")          # the agent's reasoning for this step ("" if missing)
        if verbose:
            print(f"Step {step} THOUGHT: {thought}")

        # 2a. The agent wants to finish
        if "final_answer" in parsed:
            # "-" between two sets = the elements of the first set that are not in the second
            missing = {"sustainability", "financial", "guidance"} - searched
            # Coverage rule: note types of the financial statements that the agent has not seen yet
            missing_notes = required - covered
            # Sustainability coverage rule: topics not yet searched in the sustainability reporting
            missing_topics = sr_required - sr_covered
            # Guardrail: no final answer before both report parts, the guidance and all required note types were searched
            if (missing or missing_notes or missing_topics) and step < MAX_ITERATIONS:
                parts = []
                if missing:
                    parts.append(f"You have not searched: {', '.join(sorted(missing))}.")
                if missing_notes:
                    parts.append("You have not yet seen these note types in the financial statements: "
                                 f"{', '.join(sorted(missing_notes))}. Search the financial statements for them.")
                if missing_topics:
                    parts.append("You have not yet run a sustainability search for these topics: "
                                 f"{', '.join(sorted(missing_topics))}. Search the sustainability reporting for each of them, "
                                 "then check the assets you find in the financial statements.")
                note = ("OBSERVATION: you cannot finish yet. " + " ".join(parts) +
                        " Search first so that your findings are based on evidence.")
                if verbose:
                    print(f"Step {step}: final answer refused, still missing searches: {sorted(missing | missing_notes | missing_topics)}")
                # Show the agent its refused answer (shortened) and the reason, then continue with the next step
                history.append(f"YOUR RESPONSE: {json.dumps(parsed)[:500]}")
                history.append(note)
                continue
            findings = parsed["final_answer"]
            if isinstance(findings, dict):          # a single finding given without a list around it
                findings = [findings]
            if not isinstance(findings, list):
                findings = []
            findings = [f for f in findings if isinstance(f, dict)]   # drop anything that is not a finding object
            for f in findings:
                f["checkpoint"] = checkpoint["id"]                       # which review question it answers
                f["retrieved_ias_paragraphs"] = sorted(retrieved_ias)    # for the safeguard in Step 5
            if verbose:
                print(f"Step {step} FINISHED with {len(findings)} finding(s).")
            log.append({"step": step, "event": "final_answer", "n_findings": len(findings)})
            return findings, log

        # 2b. The agent wants to use a tool
        action = parsed.get("action")
        action_input = parsed.get("action_input", {}) or {}   # the tool arguments, e.g. {"query": ..., "doc": ...}
        if action not in TOOLS:                     # unknown tool name -> report the error to the model
            results, observation = [], f"Error: unknown tool '{action}'. Use search_company_report or search_guidance."
        else:
            try:
                # "**action_input" passes the dictionary as named arguments: query=..., doc=...
                results = TOOLS[action](**action_input)          # run the tool with the model's arguments
                observation = format_observation(action, results)
                if action == "search_guidance":
                    searched.add("guidance")
                    retrieved_ias.update(r["paragraph"] for r in results)   # remember every label shown to the agent
                else:
                    # Sustainability coverage rule: which topics does this sustainability search address?
                    if str(action_input.get("doc", "any")).lower() in ("sustainability", "any"):
                        query = str(action_input.get("query", "")).lower()
                        # One search counts for at most ONE new topic, so a query that lists every topic at once
                        # (e.g. "physical events, regulation, closures") does not replace three focused searches
                        for topic, words in SUSTAINABILITY_TOPICS.items():
                            if topic not in sr_covered and any(w in query for w in words):
                                sr_covered.add(topic)
                                break
                    # Record which part(s) of the reporting the agent has now seen
                    for r in results:
                        if r["part"] in ("sustainability", "mixed"):
                            searched.add("sustainability")
                        if r["part"] in ("financial", "mixed"):
                            searched.add("financial")
                            # Coverage rule: which note types does this financial passage belong to?
                            passage = (r["section"] + " " + r["text"]).lower()
                            for note_type, words in NOTE_TYPES.items():
                                if any(w in passage for w in words):
                                    covered.add(note_type)
            except Exception as e:                  # e.g. wrong argument names -> report to the model
                results, observation = [], f"Error: tool '{action}' failed: {e}"

        # 3. Print the step and add it to the history (the next prompt will contain it)
        if verbose:
            print(f"Step {step} ACTION: {action}({action_input})")
            for r in results:
                tag = r.get("paragraph") or r.get("source")
                print(f"     -> [{r['score']}] {tag}: {r['text'][:110]}...")
        history.append(f"ACTION TAKEN: {action}({json.dumps(action_input)})")
        history.append(f"OBSERVATION:\n{observation}")
        log.append({"step": step, "event": "tool", "action": action, "input": action_input,
                    "results": [r.get("paragraph") or r.get("source") for r in results]})

    # Only reached if no step returned a final answer (e.g. invalid JSON on the last step)
    if verbose:
        print("STOPPED: step limit reached without a usable final answer.")
    return [], log

# ==================================================================================================
# ## Step 5: Safeguards against hallucination
#
# **Estimated run time: under 1 second** (definitions only; the checks run on every finding in Step 6).
#
# Language models can invent quotes, page numbers or paragraph numbers. In a review context such errors are worse than a missing finding, because they look authoritative. After the agent has finished, every finding is therefore checked by plain code, **without using the model**:
#
# * **`sust_quote_found` / `fin_quote_found`:** are at least 80% of the words of the quoted evidence on the cited page? The threshold tolerates small differences from PDF text extraction (line breaks, hyphens) but catches invented quotes. A quote of "not found" is treated as an honest answer, not as an error.
# * **`ias_paragraph_known`:** does every cited guidance label (e.g. `IAS 36.12` or `ESMA p.7`; a finding may cite up to three) exist in the guidance collection of Step 2b?
# * **`ias_paragraph_retrieved`:** did the agent actually see every cited paragraph in its search results, or did it cite it from memory?
#
# The flags are displayed next to each finding (`OK` / `CHECK`). Findings that fail are not deleted but marked, so the human reviewer can see which findings need a closer look. Together with the rules in the prompt, the low temperature, the required searches and the `indeterminate` assessment, this forms a layered defence against hallucination.
# ==================================================================================================

import re   # re-imported so that this cell also runs on its own

# =============================================================================================
# What this cell does
# ---------------------------------------------------------------------------------------------
# It defines four checks that are run on every finding in Step 6. They use plain Python only,
# no language model, so a check cannot "hallucinate" itself. Each check answers one question:
#   1. Is the sustainability quote really on the cited page?           -> sust_quote_found
#   2. Is the financial quote really on the cited page?                -> fin_quote_found
#   3. Does the cited guidance paragraph exist at all?                 -> ias_paragraph_known
#   4. Did the agent see that paragraph in a search result, or did it
#      quote it from memory?                                           -> ias_paragraph_retrieved
# Each check gives True (OK), False (CHECK) or None (not applicable, e.g. the agent wrote "not found").
# =============================================================================================

# The set of every guidance label that exists in the guidance collection of Step 2b,
# e.g. {"IAS 36.9", "IAS 36.12", ..., "ESMA p.7"}. A set allows a very fast "is it in there?" test.
KNOWN_PARAGRAPHS = {c["id"] for c in ias_chunks}


def words_of(text):
    """Reduce a text to its lower-case words and numbers.
    Example: 'Closure in 2030, as planned.' -> ['closure', 'in', '2030', 'as', 'planned']
    Comparing word lists instead of raw text means that punctuation, line breaks and hyphens
    from the PDF extraction do not cause false alarms."""
    return re.findall(r"[a-z0-9]+", str(text).lower())


def quote_is_on_page(quote, source, threshold=0.8):
    """CHECKS 1 and 2: is the quote really on the cited page?

    quote     = the evidence text the agent copied, e.g. "peat-fired generation at Moyne will cease by 31 December 2027"
    source    = the page label the agent gave, e.g. "SR p.12"
    threshold = the share of the quote's words that must be found on the page (0.8 = 80%)

    Returns True (quote found), False (quote not found: possibly invented) or None (nothing to check)."""

    # Step a: an honest "not found" is not an error, so there is nothing to check
    if not quote or str(quote).strip().lower() in ("not found", "n/a", "none"):
        return None
    source = str(source)

    # Step b: find out which document is cited. The codes are SR, FS, AR (and SR2, FS2, ... if there
    # are several documents of one type). Longer codes are tried first, so "SR2 p.4" is not read as "SR".
    all_codes = sorted({d["code"] for d in COMPANY_DOCUMENTS}, key=len, reverse=True)
    code = next((c for c in all_codes if source.upper().startswith(c.upper())), None)

    # Step c: read the page number(s) from the rest of the label, e.g. "SR p.12" -> [12], "FS pp.17-18" -> [17, 18]
    rest_of_label = source[len(code):] if code else source
    pages = [int(p) for p in re.findall(r"\d+", rest_of_label)]

    # Step d: collect the texts of the cited page(s) from PAGE_TEXT (Step 2). If the label cannot be read
    # (no known code or no page number), every page of every document is searched instead, so a quote
    # with a wrong page number is not wrongly reported as invented.
    candidates = [text for (c, p), text in PAGE_TEXT.items() if c == code and p in pages]
    if not candidates:
        candidates = list(PAGE_TEXT.values())

    # Step e: compare word by word
    quote_words = words_of(quote)
    if not quote_words:
        return None                                   # the quote contained no words at all
    best = 0.0
    for page_text in candidates:
        page_words = set(words_of(page_text))         # all distinct words on this page
        hits = sum(word in page_words for word in quote_words)   # how many quote words occur on the page
        best = max(best, hits / len(quote_words))     # keep the best share over all candidate pages
    # 80% tolerates small extraction differences but catches quotes that the model made up
    return best >= threshold


def cited_paragraphs(finding):
    """Read the guidance labels out of the finding's 'ias36_paragraph' field and write them in the
    same form as in the guidance collection, so that they can be compared.
    Examples: 'IAS 36.12(f)' -> ['IAS 36.12'];  'IAS 16, 51' -> ['IAS 16.51'];  'ESMA page 7' -> ['ESMA p.7']"""
    text = str(finding.get("ias36_paragraph", ""))
    # Standards: the word IAS/IFRS/IFRIC, the number of the standard, a dot or comma, the paragraph (e.g. 12, 27G, A15)
    found = [f"{kind} {std}.{par}" for kind, std, par in
             re.findall(r"(IAS|IFRS|IFRIC)\s*(\d+)\s*[.,]\s*([A-Z]{0,2}\d+[A-Z]?)", text)]
    # ESMA: "ESMA p.7", "ESMA page 7" or "ESMA, p 7" (re.I = upper/lower case does not matter)
    found += [f"{label} p.{page}" for label, page in re.findall(r"(ESMA\d*)\s*,?\s*p(?:age|\.)?\s*(\d+)", text, re.I)]
    return found


def verify_finding(finding):
    """Run all four checks on one finding and store the results in the finding itself."""
    # Checks 1 and 2: the two quotes
    finding["sust_quote_found"] = quote_is_on_page(finding.get("sustainability_evidence"), finding.get("sustainability_source", ""))
    finding["fin_quote_found"] = quote_is_on_page(finding.get("financial_evidence"), finding.get("financial_source", ""))
    paragraphs = cited_paragraphs(finding)
    # Check 3: every cited label must exist. No readable label at all also counts as a failure.
    finding["ias_paragraph_known"] = bool(paragraphs) and all(p in KNOWN_PARAGRAPHS for p in paragraphs)
    # Check 4: every cited label must be among the labels the agent saw in its searches. The agent loop
    # (Step 4b) stores those labels in "retrieved_ias_paragraphs"; findings without that list are skipped.
    if "retrieved_ias_paragraphs" in finding:
        finding["ias_paragraph_retrieved"] = bool(paragraphs) and all(p in finding["retrieved_ias_paragraphs"] for p in paragraphs)
    return finding


def show_finding(f, number):
    """Print one finding in a readable layout, with the result of each check next to the item it checks."""
    def flag(value):
        # Translate the check result into a word: True -> OK, False -> CHECK (look at this), None -> n/a
        return {True: "OK", False: "CHECK", None: "n/a"}[value]
    print(f"\n--- Finding {number} ({f.get('checkpoint')}): {f.get('title')}")
    print(f"Assessment: {f.get('assessment')} | Class: {f.get('finding_class')}")
    print(f"Sustainability evidence ({f.get('sustainability_source')}) [quote {flag(f.get('sust_quote_found'))}]: {f.get('sustainability_evidence')}")
    print(f"Financial evidence ({f.get('financial_source')}) [quote {flag(f.get('fin_quote_found'))}]: {f.get('financial_evidence')}")
    print(f"Accounting question: {f.get('accounting_question')}")
    retrieved = f" | retrieved by agent: {flag(f.get('ias_paragraph_retrieved'))}" if "ias_paragraph_retrieved" in f else ""
    print(f"Guidance: {f.get('ias36_paragraph')} [known: {flag(f.get('ias_paragraph_known'))}{retrieved}]")
    print(f"Uncertainty: {f.get('uncertainty')}")
    print(f"Suggested follow-up: {f.get('suggested_follow_up')}")

print(f"Safeguards ready: {len(KNOWN_PARAGRAPHS)} known guidance labels")

# ==================================================================================================
# ## Step 5b: API diagnostics before the agent run
#
# **Estimated run time: 10 to 30 seconds** (three short API calls; no findings are produced).
#
# The agent makes up to 10 calls to Gemma for the review question, and every call contains the whole history of earlier steps. Before this load starts, the cell checks the conditions that most often make such a run fail, so that a problem shows up here with a clear explanation instead of during Step 6:
#
# 1. **Model access:** asks the API for the model's description. This confirms that the key works and that `MODEL_NAME` exists for this key, and returns the model's official input and output token limits.
# 2. **Simple prompt:** sends a one-word question with a single attempt and measures the response time.
# 3. **Prompt length:** builds the first prompt of each review question and an estimate of the longest prompt of a full run. The estimate uses real search results from Steps 3 and 4a (no model answers are simulated): the first prompt plus the results of nine searches, as on the agent's last step. The API's `count_tokens` function measures the exact number of tokens where the model supports it; otherwise the estimate of 4 characters per token is used.
# 4. **Load per review question:** adds up the input tokens of all steps of one review question and compares them with the per-minute limits set in Step 0b. This shows how long the pacing in `call_gemma()` has to make the run, and whether a single prompt could exceed a limit.
#
# The cell ends with a list of detected problems and what to do about each. It changes nothing in the agent; it only reads settings and, if `count_tokens` works, sets the measured characters-per-token ratio used by the pacing.
#
# ==================================================================================================

import time   # re-imported so that this cell also runs on its own

problems = []   # every problem found is added here and explained at the end
BUSY_ADVICE = "Run this cell (Step 5b) again later, before starting Step 6."
busy_shown = False   # the apology for an overloaded model is printed only once in this cell

# ---------------------------------------------------------------------------------------------
# 1. Model access: does this key see the model, and what are its official token limits?
# ---------------------------------------------------------------------------------------------
input_limit = None
try:
    model_info = client.models.get(model=MODEL_NAME)      # one API call, no text generation
    input_limit = model_info.input_token_limit            # maximum prompt length in tokens (context window)
    print(f"1. Model found: {model_info.name} ({model_info.display_name})")
    print(f"   input token limit: {input_limit}, output token limit: {model_info.output_token_limit}")
except Exception as e:
    category, _, _, text = classify_error(e)               # same classification as in call_gemma()
    print(f"1. Model check FAILED [{category}]: {text}")
    if category == "SERVER ERROR / OVERLOAD":
        print_busy_apology("1 attempt", BUSY_ADVICE)
        busy_shown = True
        problems.append("Gemma is overloaded on Google's side at the moment; Step 6 would most likely fail now.")
    else:
        problems.append(f"The model '{MODEL_NAME}' could not be read [{category}]. Check the key and the model name "
                        "in Step 0b; the list of models available to a key is at https://aistudio.google.com.")

# ---------------------------------------------------------------------------------------------
# 2. Simple prompt: does Gemma answer, and how long does one call take?
# ---------------------------------------------------------------------------------------------
start = time.time()
try:
    answer = call_gemma("Reply with the single word OK.", max_attempts=1)   # one attempt only: show the raw result
    print(f"2. Simple prompt answered in {time.time() - start:.1f}s: {answer.strip()[:50]!r}")
except GemmaAPIError as e:
    print(f"2. Simple prompt FAILED after {time.time() - start:.1f}s: {e}")
    if e.category == "DAILY QUOTA EXHAUSTED":
        problems.append("The daily request quota is used up. It resets at midnight Pacific time (08:00 in Ireland), "
                        "or use a key from another Google Cloud project.")
    elif e.category == "SERVER ERROR / OVERLOAD":
        if not busy_shown:                                   # not already explained in check 1
            print_busy_apology("1 attempt", BUSY_ADVICE)
            problems.append("Gemma is overloaded on Google's side at the moment; Step 6 would most likely fail now.")
    elif e.retryable:
        problems.append(f"Gemma did not answer a one-word prompt [{e.category}]. This is a problem on Google's side "
                        "or of the per-minute limit, not of the agent. Wait a few minutes and run this cell again.")
    else:
        problems.append(f"Gemma refused a one-word prompt [{e.category}]. Waiting will not help; see the message above.")

# ---------------------------------------------------------------------------------------------
# 3. Prompt length: first prompt of each review question and the estimated longest prompt
# ---------------------------------------------------------------------------------------------
cp = CHECKPOINTS[-1]                                        # the review question (CP1)
# Nine real searches, as on the agent's last step (MAX_ITERATIONS = 10): five company searches and four guidance searches.
# The review question itself is used as the search query, so no company-specific words are added.
history = []
for action, args in [("search_company_report", {"query": cp["question"], "doc": "sustainability"}),
                     ("search_company_report", {"query": cp["question"], "doc": "financial"}),
                     ("search_company_report", {"query": cp["question"], "doc": "any"}),
                     ("search_company_report", {"query": "impairment indicator assessment", "doc": "financial"}),
                     ("search_company_report", {"query": "physical climate risk and transition risk", "doc": "sustainability"}),
                     ("search_guidance", {"query": cp["question"]}),
                     ("search_guidance", {"query": "impairment indicators and useful life"}),
                     ("search_guidance", {"query": "adverse change in the legal or market environment"}),
                     ("search_guidance", {"query": "IAS 36.14 internal reporting economic performance worse than expected"})]:
    results = TOOLS[action](**args)                         # local search, no API call
    history.append(f"ACTION TAKEN: {action}({json.dumps(args)})")
    history.append(f"OBSERVATION:\n{format_observation(action, results)}")

first_prompts = {c["id"]: build_agent_prompt(c, []) for c in CHECKPOINTS}
longest_prompt = build_agent_prompt(cp, history, last_step=True)

# Exact token count from the API where the model supports it (one API call)
try:
    exact = client.models.count_tokens(model=MODEL_NAME, contents=longest_prompt).total_tokens
    CHARS_PER_TOKEN = len(longest_prompt) / exact            # measured ratio, used by the pacing from now on
    print(f"3. count_tokens works: {CHARS_PER_TOKEN:.2f} characters per token (used for the pacing from now on)")
except Exception as e:
    category, _, _, text = classify_error(e)
    print(f"3. count_tokens not available for this model [{category}]; estimate of "
          f"{CHARS_PER_TOKEN} characters per token is used")

for cp_id, prompt in first_prompts.items():
    print(f"   first prompt {cp_id}: {len(prompt):,} characters, about {estimate_tokens(prompt):,} tokens")
longest = estimate_tokens(longest_prompt)
print(f"   estimated longest prompt (step {MAX_ITERATIONS}): {len(longest_prompt):,} characters, about {longest:,} tokens")

if input_limit and longest > input_limit:
    problems.append(f"The longest prompt (about {longest:,} tokens) exceeds the model's input limit of {input_limit:,} "
                    "tokens. Lower REPORT_TOP_K in Step 3 or MAX_ITERATIONS in Step 4b.")
if longest > TOKENS_PER_MINUTE:
    problems.append(f"One prompt (about {longest:,} tokens) is larger than TOKENS_PER_MINUTE ({TOKENS_PER_MINUTE:,}). "
                    "If that is your real limit, such a call can never succeed; lower REPORT_TOP_K or MAX_ITERATIONS.")

# ---------------------------------------------------------------------------------------------
# 4. Load per review question: all steps together, compared with the per-minute limits
# ---------------------------------------------------------------------------------------------
# Step n contains the first prompt plus n-1 earlier steps; this sums the estimated tokens of all steps
first = estimate_tokens(first_prompts[cp["id"]])
per_step = (longest - first) / (len(history) / 2)           # average tokens that one search adds
total = sum(int(first + per_step * n) for n in range(MAX_ITERATIONS))
print(f"4. Input tokens of one review question with {MAX_ITERATIONS} steps: about {total:,}")
print(f"   at {TOKENS_PER_MINUTE:,} tokens per minute this needs at least {total / TOKENS_PER_MINUTE:.1f} minutes "
      f"(the pacing in call_gemma() waits automatically)")

# ---------------------------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------------------------
print("\nRESULT:", "no problems found, Step 6 can be run." if not problems else f"{len(problems)} problem(s) found:")
for n, p in enumerate(problems, start=1):
    print(f"  {n}. {p}")

# ==================================================================================================
# ## Step 6: Running the agent on review question CP1
#
# **Estimated run time: 5 to 12 minutes, longer if the API is overloaded** (about 5 to 10 Gemma calls; with 6 guidance results per search the later prompts are longer, so the pacing waits more often; the pacing in `call_gemma()` waits whenever the per-minute token limit would be exceeded, and Step 5b shows the expected minimum time).
#
# The agent is run on the review question CP1 (the loop below also works with several questions). Every step (thought, tool call and the passages returned) is printed, so the output documents how the agent arrived at each finding. Each finding is then passed through the safeguards of Step 5 and displayed with its flags.
#
# Results are stored per review question. If Gemma is still overloaded after eight attempts, the notebook prints an apology explaining that the model is busy on Google's side and asks to try again later, and the run stops. (Steps 0b and 5b show the same apology, each with advice for that step.) Other errors that remain after eight attempts are printed with their category and the question is skipped; if the error cannot be solved by waiting (e.g. an exhausted daily quota), the run stops. The cell can then be executed again: questions that were already answered are skipped, so no completed work or API quota is lost. The findings are also exported as a table (`agent_findings_CP1.csv`).
# ==================================================================================================

import pandas as pd                    # re-imported so that this cell also runs on its own
from IPython.display import display

START_FRESH = False                    # True = discard earlier results and run the question again
# Results are kept in memory between runs of this cell. They are reset only when START_FRESH is True
# or when they do not exist yet (first run, or after a runtime restart).
if START_FRESH or "agent_results" not in globals():
    agent_results, agent_logs = {}, {}  # findings and step logs per review question

# Run the agent on every review question in turn
for cp in CHECKPOINTS:
    if cp["id"] in agent_results:       # already answered in an earlier run of this cell
        print(f"{cp['id']}: already done, skipped")
        continue
    try:
        findings, log = run_agent(cp, verbose=True)
    except Exception as e:              # e.g. the API is still overloaded after all eight attempts
        if getattr(e, "category", "") == "SERVER ERROR / OVERLOAD":
            # The next question would meet the same busy model, so the run stops here
            print_busy_apology(f"{MAX_ATTEMPTS} attempts", f"Review question {cp['id']} was not finished. When this "
                               "cell (Step 6) is run again, it continues with the review questions that are not "
                               "finished yet; completed ones are kept.")
            break
        print(f"\n!! {cp['id']} stopped because of an error: {e}")
        # Errors that waiting cannot fix (wrong key, daily quota, prompt too long) would also stop the next
        # question, so the run ends here; getattr(..., True) treats unclassified errors as temporary
        if not getattr(e, "retryable", True):
            print("   This problem cannot be solved by waiting, so the remaining questions are not started.")
            break
        continue                        # the next run of this cell resumes with this question
    agent_results[cp["id"]] = [verify_finding(f) for f in findings]   # apply the safeguards of Step 5
    agent_logs[cp["id"]] = log

# All findings in the order of the review questions
# (.get(..., []) gives an empty list for a question that has no results yet)
agent_findings = [f for cp in CHECKPOINTS for f in agent_results.get(cp["id"], [])]

print(f"\n\nThe agent produced {len(agent_findings)} findings:")
for n, f in enumerate(agent_findings, start=1):       # n = 1, 2, 3, ... (finding number)
    show_finding(f, n)

# The same findings as a table, also saved as CSV
SHOW_COLUMNS = ["checkpoint", "title", "assessment", "finding_class", "sustainability_source", "financial_source",
                "ias36_paragraph", "sust_quote_found", "fin_quote_found", "ias_paragraph_known", "ias_paragraph_retrieved"]
agent_table = pd.DataFrame(agent_findings).reindex(columns=SHOW_COLUMNS)   # fixed column order
agent_table.to_csv("agent_findings_CP1.csv", index=False)   # saved in /content; download it from the Files panel
display(agent_table)

# ==================================================================================================
# ## Step 7: Evaluation against the answer key
#
# **Estimated run time: under 1 second.**
#
# The test documents are fictional reports of Corvane Power plc, an electricity generator with gas, peat, oil-fired, wind and solar assets, modelled on real reports of energy companies. They were written for this CP1 version and are independent of the Brannock reports used in the two-question version. Before the agent was run, a set of connectivity gaps and good links was planted in them and recorded in an **answer key** (`answer_key.json`). Because the answer key was written in advance and independently of the agent's output, it serves as a benchmark.
#
# The answer key contains four planted items, all for CP1 (the code still keeps only the items whose review question is used, so the same scoring works for other answer keys):
#
# * **G1 (gap):** recurring cooling water restrictions at the Lisvane gas plant (physical climate risk, expected output about 15% lower) are not treated as an impairment indicator; the financial statements call them temporary (IAS 36.12, 36.14).
# * **G2 (gap):** a new capacity market emission rule removes most of the income of the Kilbride peaking plant from 2027, but the financial statements state that there were no adverse changes in the legal environment (IAS 36.12(b)).
# * **G3 (gap):** the Board decided to end peat-fired generation at Moyne in 2027, five years early, but the financial statements see no indicator and still depreciate the plant until 2032 (IAS 36.12(f), 36.17).
# * **L1 (good link):** storm damage at the Carrowkeel wind farm is identified as an indicator, tested, impaired by €18 million and cross-referenced in both reports (IAS 36.12(e)).
#
# **Matching rule.** A finding matches an answer key item if (1) what it states (title, the two quotes and the accounting question; not the uncertainty or the suggested follow-up, which only say what still needs checking) contains the item's key words (each keyword group needs at least one hit) and (2) the direction is right: a planted gap must be reported as a problem (`partial`, `apparently inconsistent` or `indeterminate`), a planted good link as `clear`.
#
# **Measures:**
#
# * **Precision** = matched findings ÷ all findings (how much of what the agent reports is right)
# * **Recall** = answer key items found ÷ answer key items in scope (how much of what is there the agent finds)
# * **Citation accuracy** = matched findings that cite at least one of the expected guidance paragraphs ÷ matched findings (a finding may cite up to three)
# * **Quote accuracy** = quotes found on the cited page ÷ quotes given (from the Step 5 safeguard)
# * **Assessment and class agreement** with the answer key, for matched findings
# * **Overlaps:** two lines make the many-to-many cases visible. *Findings matching 2+ items* counts findings that match several answer key items at once (each of these items then counts as found for recall). *Items found by 2+ findings* counts items reported more than once, for example with different evidence; each repeat counts as a correct finding in precision. The column `matched_key_items` in `review_sheet_CP1.csv` shows which items each finding matched.
#
# Keyword matching is an automatic first pass. A finding that is not in the answer key is not necessarily wrong; it may be a valid additional observation. For this reason every finding is also exported to `review_sheet_CP1.csv` in the next cell, with an empty column for a human verdict.
# ==================================================================================================

import json                            # re-imported so that this cell also runs on its own
import pandas as pd
from IPython.display import display

# =============================================================================================
# What this cell does
# ---------------------------------------------------------------------------------------------
# 1. It loads the answer key (written before the agent was run) and keeps the items that belong to
#    the review questions used in this notebook.
# 2. It decides for every pair (finding, answer key item) whether they match.
# 3. It counts the matches and turns them into the measures described above.
# Like Step 5 it uses plain Python only, so the scoring itself involves no language model.
# =============================================================================================

# ---------------------------------------------------------------------------------------------
# 1. Load the answer key
# ---------------------------------------------------------------------------------------------
# Each item in answer_key.json looks roughly like this (shortened):
#   {"id": "G3", "type": "gap", "title": "Moyne: Board decision to end peat-fired generation in 2027 ...",
#    "checkpoints": ["CP1"], "match_keywords": [["moyne"], ["2027", "cease", "closure", ...]],
#    "expected_paragraphs": ["IAS 36.12", "IAS 36.9", "IAS 36.17", "IAS 16.51"],
#    "expected_assessment": "apparently inconsistent", "expected_class": "observed discrepancy"}
USED_CHECKPOINTS = {cp["id"] for cp in CHECKPOINTS}            # the review question of Step 4a: {"CP1"}
if ANSWER_KEY_FILE:
    with open(ANSWER_KEY_FILE, encoding="utf-8") as key_file:
        full_key = json.load(key_file)                         # all planted items
    # Keep an item if at least one of its review questions is used here ("&" = items the two sets share)
    ANSWER_KEY = [item for item in full_key if set(item.get("checkpoints", [])) & USED_CHECKPOINTS]
    print(f"Answer key: {len(full_key)} items in total, {len(ANSWER_KEY)} in scope of "
          f"{', '.join(sorted(USED_CHECKPOINTS))}: {', '.join(item['id'] for item in ANSWER_KEY)}")
else:
    ANSWER_KEY = []                                            # without an answer key nothing can be scored
    print("No answer key found: scoring is skipped.")

# Assessments that mean "the agent reports a problem". A planted gap counts as found only with one of these.
ISSUE_ASSESSMENTS = {"partial", "apparently inconsistent", "indeterminate"}


# ---------------------------------------------------------------------------------------------
# 2. The matching rule
# ---------------------------------------------------------------------------------------------
def finding_text(f):
    """The text in which the key words are searched, in lower case: what the finding states (title, the two
    quotes and the accounting question). 'uncertainty' and 'suggested_follow_up' are left out on purpose:
    they say what the reviewer should still check, so a word there (e.g. "check the decommissioning
    provision") does not mean the agent has found that issue."""
    fields = ["title", "sustainability_evidence", "financial_evidence", "accounting_question"]
    return " ".join(str(f.get(k, "")) for k in fields).lower()


def matches(finding, item):
    """True if the finding describes this answer key item: the key words are present AND the direction is right."""
    text = finding_text(finding)
    # Condition 1, key words: match_keywords is a list of groups, e.g. [["moyne"], ["2027", "cease"]].
    # Every group needs at least one of its words in the finding; a group with several words,
    # e.g. ["closure", "close"], is satisfied by either of them.
    # The groups make sure the finding is about the right asset AND the right issue.
    keywords_ok = all(any(word in text for word in group) for group in item["match_keywords"])
    # Condition 2, direction: the agent must judge the item the right way round
    assessment = str(finding.get("assessment", "")).lower().strip()
    if item["type"] == "good_link":
        direction_ok = assessment == "clear"                  # a good link must be recognised as clear
    else:
        direction_ok = assessment in ISSUE_ASSESSMENTS        # a gap must be reported as some kind of problem
    return keywords_ok and direction_ok


# ---------------------------------------------------------------------------------------------
# 3. The measures
# ---------------------------------------------------------------------------------------------
def evaluate(findings):
    """Compute precision, recall and the other measures. Returns (summary, matched_items, found_items)."""
    # For every finding (numbered 0, 1, 2, ...): the ids of the answer key items it matches.
    # Example: {0: ["G1"], 1: [], 2: ["L1"]} -> finding 1 matches nothing.
    matched_items = {i: [item["id"] for item in ANSWER_KEY if matches(f, item)] for i, f in enumerate(findings)}
    # The answer key items found at least once, e.g. {"G1", "L1"}
    found_items = {item_id for ids in matched_items.values() for item_id in ids}
    # The numbers of the findings that match at least one item
    matched = [i for i, ids in matched_items.items() if ids]

    def share(numerator, denominator):
        """A ratio rounded to two decimals; None if there is nothing to divide by (e.g. no findings)."""
        return round(numerator / denominator, 2) if denominator else None

    def key_items(ids):
        """The full answer key items for a list of ids."""
        return [item for item in ANSWER_KEY if item["id"] in ids]

    # Citation accuracy: a matched finding counts if one of its cited paragraphs is among the expected
    # paragraphs of the item it matched (sum() over True/False values counts the True ones)
    citation_ok = sum(any(p in item["expected_paragraphs"] for p in cited_paragraphs(findings[i])
                          for item in key_items(matched_items[i])) for i in matched)
    # Quote accuracy: all quote checks of Step 5 that gave True or False (None = "not found", left out)
    quotes = [f.get(k) for f in findings for k in ("sust_quote_found", "fin_quote_found") if f.get(k) is not None]
    # Agreement: does the matched finding use exactly the assessment / class written in the answer key?
    assessment_ok = sum(any(str(findings[i].get("assessment", "")).lower() == item["expected_assessment"]
                            for item in key_items(matched_items[i])) for i in matched)
    class_ok = sum(any(str(findings[i].get("finding_class", "")).lower() == item["expected_class"]
                       for item in key_items(matched_items[i])) for i in matched)
    # Counts per item type (planted gaps and planted good links)
    gaps_total = sum(item["type"] == "gap" for item in ANSWER_KEY)
    gaps_found = sum(item["type"] == "gap" and item["id"] in found_items for item in ANSWER_KEY)
    links_total = sum(item["type"] == "good_link" for item in ANSWER_KEY)
    links_found = sum(item["type"] == "good_link" and item["id"] in found_items for item in ANSWER_KEY)

    summary = {
        "findings": len(findings),
        "matched findings": len(matched),
        "precision": share(len(matched), len(findings)),         # right findings / all findings
        "recall": share(len(found_items), len(ANSWER_KEY)),      # items found / items in scope
        "gaps found": f"{gaps_found} of {gaps_total}",
        "good links found": f"{links_found} of {links_total}",
        "citation accuracy": share(citation_ok, len(matched)),
        "quote accuracy": share(sum(quotes), len(quotes)),
        "assessment agreement": share(assessment_ok, len(matched)),
        "class agreement": share(class_ok, len(matched)),
        "unknown guidance label cited": sum(not f.get("ias_paragraph_known") for f in findings),
        # One finding that matches several answer key items (e.g. a finding that covers two plants at once
        # can match G1 and G2). Each such item counts as found.
        "findings matching 2+ items": sum(len(ids) > 1 for ids in matched_items.values()),
        # One answer key item found by several findings (e.g. G1 reported twice with different evidence)
        "items found by 2+ findings": sum(sum(item_id in ids for ids in matched_items.values()) > 1
                                          for item_id in found_items),
    }
    return summary, matched_items, found_items


# Score the agent's findings from Step 6
agent_summary, agent_matches, agent_found = evaluate(agent_findings)

# Show the scores and, for every answer key item, whether the agent found it
if ANSWER_KEY:
    print("\nScores of the agent:")
    display(pd.DataFrame([agent_summary], index=["RAG agent"]).T)        # .T = one measure per row
    print("\nAnswer key items in scope and whether the agent found them:")
    display(pd.DataFrame([{"id": item["id"], "type": item["type"], "expected item": item["title"],
                           "review questions": ", ".join(item["checkpoints"]),
                           "found": "yes" if item["id"] in agent_found else "no"} for item in ANSWER_KEY]))

# ==================================================================================================
# ## Step 7b: Review sheet for the human check
#
# **Estimated run time: under 1 second.**
#
# Automatic scoring cannot judge whether an unmatched finding is a valid additional observation or a false positive, and keyword matching can occasionally match a finding to the wrong item. The final judgement therefore stays with a human reviewer. This cell exports every finding with its evidence, the safeguard flags and the automatically matched answer key items to `review_sheet_CP1.csv`, with an empty `human_verdict` column (for example: correct, valid extra, wrong, duplicate). This keeps the human in the loop and documents the manual verification behind the reported scores.
# ==================================================================================================

import pandas as pd   # re-imported so that this cell also runs on its own

rows = []                                                                 # one row per finding
for i, f in enumerate(agent_findings):                                    # i = position of the finding (0, 1, ...)
    # agent_matches comes from Step 7: for every finding the ids of the answer key items it matched
    row = {"matched_key_items": ", ".join(agent_matches.get(i, []))}     # answer key items matched automatically
    # The main fields of the finding and the safeguard flags
    row.update({k: f.get(k) for k in ["checkpoint", "title", "assessment", "finding_class", "sustainability_evidence",
                                      "sustainability_source", "financial_evidence", "financial_source",
                                      "accounting_question", "ias36_paragraph", "uncertainty", "suggested_follow_up",
                                      "sust_quote_found", "fin_quote_found", "ias_paragraph_known", "ias_paragraph_retrieved"]})
    # Left empty for the reviewer, e.g. "correct", "valid extra", "wrong" or "duplicate"
    row["human_verdict"] = ""
    rows.append(row)
pd.DataFrame(rows).to_csv("review_sheet_CP1.csv", index=False)               # index=False: no extra row-number column
print(f"Saved review_sheet_CP1.csv with {len(rows)} findings, and agent_findings_CP1.csv.")

# ==================================================================================================
# ## Step 8: Downloading the results
#
# **Estimated run time: under 1 second.**
#
# The output files are saved in Colab's temporary file area, which is deleted when the runtime ends. This cell shows one download button per file:
#
# * `agent_findings_CP1.csv`: the findings table of Step 6;
# * `review_sheet_CP1.csv`: the review sheet of Step 7b with the empty `human_verdict` column;
# * `IAS36_agent_results_CP1.xlsx`: both tables in one Excel workbook, one sheet each.
#
# The CSV files open in Excel as well; the workbook avoids problems with separators and special characters that CSV files sometimes have in European Excel settings.
#
# ==================================================================================================

import os               # checks whether a file exists
import pandas as pd     # re-imported so that this cell also runs on its own

# ---------------------------------------------------------------------------------------------
# 1. Write both tables into one Excel workbook (one sheet per table)
# ---------------------------------------------------------------------------------------------
EXCEL_FILE = "IAS36_agent_results_CP1.xlsx"
with pd.ExcelWriter(EXCEL_FILE) as workbook:                      # openpyxl, pre-installed in Colab, writes the file
    for csv_file, sheet in [("agent_findings_CP1.csv", "Findings"), ("review_sheet_CP1.csv", "Review sheet")]:
        if os.path.exists(csv_file):                              # skip a table that was not created
            pd.read_csv(csv_file).to_excel(workbook, sheet_name=sheet, index=False)

# The files offered for download (only those that exist, e.g. if Step 7b was not run)
DOWNLOAD_FILES = [f for f in ["agent_findings_CP1.csv", "review_sheet_CP1.csv", EXCEL_FILE] if os.path.exists(f)]

# ---------------------------------------------------------------------------------------------
# 2. One download button per file
# ---------------------------------------------------------------------------------------------
try:
    from google.colab import files       # Colab's helper that sends a file to the browser as a download
    import ipywidgets as widgets         # interactive elements such as buttons (pre-installed in Colab)
    from IPython.display import display

    def make_button(file_name):
        """Create a button that downloads file_name when clicked."""
        button = widgets.Button(description=f"Download {file_name}", icon="download",
                                layout=widgets.Layout(width="360px"))
        # on_click needs a function with one argument (the button); the lambda ignores it and starts the download
        button.on_click(lambda _: files.download(file_name))
        return button

    display(widgets.VBox([make_button(f) for f in DOWNLOAD_FILES]))   # the buttons, one below the other
    print("If a button does nothing, allow downloads from colab.research.google.com in your browser,")
    print("or right-click the file in the Files panel on the left and choose 'Download'.")
except ImportError:
    # Outside Colab there are no download buttons; the files are in the current folder
    print("Not running in Colab. The files are saved in:", os.getcwd())
print("Files:", ", ".join(DOWNLOAD_FILES))
