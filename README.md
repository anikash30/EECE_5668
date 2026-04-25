# Personality-Conditioned Email Reply Generation

**EECE 5668: Large Language Models — Final Project, Spring 2026**  
Northeastern University · Animesh Kashid

---

## Overview

Most LLM-powered email tools generate replies that are grammatically correct but stylistically generic — they ignore who the sender is and who they are writing to. This project builds a four-stage pipeline that fixes both problems:

1. **Extracts** a persistent Big Five (OCEAN) personality profile from the user's historical sent messages
2. **Translates** numeric trait scores into plain-English behavioral instructions
3. **Generates** a reply conditioned on the personality profile, relationship type (professional / friend / family), and a structured thread summary
4. **Refines** the draft via a critic pass that enforces voice consistency, action coverage, and negative constraints

The system is evaluated across **3 personas × 2 models × 3 scenarios = 18 outputs**, comparing GPT-4o-mini and GPT-5-mini on OCEAN profile recovery, stylistic voice differentiation, and constraint enforcement.

---

## Repository Structure

```
.
├── gpt4omini_V3_tbp.py          # Alex Tan pipeline — GPT-4o-mini
├── gpt5mini_V3_tbp.py           # Alex Tan pipeline — GPT-5-mini
├── gpt4omini_V3_maya.py         # Maya Chen pipeline — GPT-4o-mini
├── gpt5mini_V3_maya.py          # Maya Chen pipeline — GPT-5-mini
├── gpt4omini_V3_david.py        # David Reinhardt pipeline — GPT-4o-mini
├── gpt5mini_V3_david.py         # David Reinhardt pipeline — GPT-5-mini
│
├── tbp_cost_analyzer.py         # Cost tracking module (required by all scripts)
├── persona_maya_chen.py         # Maya Chen sent history (150 messages)
├── persona_david_reinhardt.py   # David Reinhardt sent history (150 messages)
│
├── run_pipeline.ipynb           # Google Colab notebook (recommended entry point)
│
└── outputs/                     # Generated after running (not committed)
    ├── baselines/               # Extracted OCEAN JSON profiles
    ├── results/                 # Generated replies (JSON + CSV)
    ├── checkpoints/             # Resume state per run
    └── cost_reports/            # Token usage and cost logs
```

---

## Personas

| Persona | Extraversion | Conscientiousness | Voice |
|---|---|---|---|
| **Alex Tan** | 0.65 (mid) | 0.85 (high) | Balanced, concise, direct |
| **Maya Chen** | 0.85 (high) | 0.60 (mod) | Expressive, warm, enthusiastic, uses emojis |
| **David Reinhardt** | 0.25 (low) | 0.95 (very high) | Formal, clinical, full sentences, no contractions |

Each persona has 150 synthetic sent messages (50 per relationship type: professional, friend, family).

---

## Pipeline Architecture

```
Sent History (50 msgs × 3 relationship types)
        │
        ▼
┌─────────────────┐     temp=0.2     Cached to disk
│  Stage 1        │ ─────────────►  OCEAN profile JSON
│  Baseline       │                 (writing_style + 6 trait scores)
│  Extraction     │
└─────────────────┘
        │
        │  Incoming email thread
        ▼
┌─────────────────┐     temp=0.2
│  Stage 2        │ ─────────────►  Structured summary JSON
│  Thread         │                 (subject, next_action, criticality,
│  Summarization  │                  is_action_for_user, contacts)
└─────────────────┘
        │
        │  Baseline + Summary + RELATIONSHIP_TONE_GUIDE + few-shot examples
        ▼
┌─────────────────┐     temp=0.5
│  Stage 3        │ ─────────────►  Draft reply JSON
│  Reply          │                 (tone_style_used, reply_body)
│  Generation     │
└─────────────────┘
        │
        │  Draft + few-shot examples + 5-point checklist
        ▼
┌─────────────────┐     temp=0.3
│  Stage 4        │ ─────────────►  Final reply JSON
│  Modify         │                 (modified_reply_body, modifications_made)
│  Reply          │
└─────────────────┘
```

Every stage returns strict JSON. Malformed outputs trigger retry with exponential backoff (up to 5 attempts). All API calls are logged to `tbp_cost_analyzer`.

---

## Quick Start (Google Colab)

**Step 1 — Set your API key**

In the Colab left sidebar, click the 🔑 key icon → Add new secret:
- Name: `OPENAI_API_KEY`
- Value: your OpenAI API key
- Toggle **Notebook access** on

**Step 2 — Upload files**

Upload the following to the Colab file panel (root `/` level):
- The pipeline script you want to run (e.g. `gpt4omini_V3_tbp.py`)
- `tbp_cost_analyzer.py`

**Step 3 — Run the notebook**

Open `run_pipeline.ipynb` in Colab and run all cells. The notebook:
1. Installs `openai`
2. Sets the API key from Colab secrets
3. Patches the output path for the Colab filesystem
4. Runs the pipeline
5. Zips and downloads all outputs

Or run manually with these cells:

```python
# Cell 1 — install and authenticate
!pip install openai --quiet
from google.colab import userdata
import os
os.environ["OPENAI_API_KEY"] = userdata.get("OPENAI_API_KEY")

# Cell 2 — patch path
import re
with open("/gpt4omini_V3_tbp.py", "r") as f:
    code = f.read()
code = re.sub(r'_SANDBOX_ROOT = os\.path\.dirname.*', '_SANDBOX_ROOT = "/content"', code)
with open("/gpt4omini_V3_tbp.py", "w") as f:
    f.write(code)

# Cell 3 — run
!cd / && python gpt4omini_V3_tbp.py

# Cell 4 — download outputs
!zip -r /content/outputs.zip /content/outputs
from google.colab import files
files.download("/content/outputs.zip")
```

---

## Local (VS Code / Terminal)

```bash
# 1. Install dependency
pip install openai

# 2. Set API key
export OPENAI_API_KEY="sk-..."          # macOS/Linux
# $env:OPENAI_API_KEY="sk-..."         # PowerShell

# 3. Run a script directly
python gpt4omini_V3_tbp.py

# Or with a .env file (recommended)
pip install python-dotenv
# Create .env: OPENAI_API_KEY=sk-...
# Add "from dotenv import load_dotenv; load_dotenv()" to top of script
```

> **Note:** The scripts expect to be located 3 directories deep inside a sandbox folder due to the `_SANDBOX_ROOT` path. Either match that structure or replace the `_SANDBOX_ROOT` line with `_SANDBOX_ROOT = os.path.dirname(os.path.abspath(__file__))`.

---

## Running All 6 Persona Experiments

To reproduce the full evaluation (3 personas × 2 models):

```bash
python gpt4omini_V3_tbp.py       # Alex — GPT-4o-mini
python gpt5mini_V3_tbp.py        # Alex — GPT-5-mini
python gpt4omini_V3_maya.py      # Maya — GPT-4o-mini
python gpt5mini_V3_maya.py       # Maya — GPT-5-mini
python gpt4omini_V3_david.py     # David — GPT-4o-mini
python gpt5mini_V3_david.py      # David — GPT-5-mini
```

Each run is namespaced by `RUN_PREFIX` so outputs never overwrite each other. Total cost across all 6 runs: **~$0.07**.

---

## Output Files

After each run the following files are written under `outputs/`:

| File | Description |
|---|---|
| `baselines/{prefix}_baseline_{rel}.json` | Extracted OCEAN profile per relationship type |
| `results/{prefix}_results.json` | Full results: summary, draft reply, modified reply, changes made |
| `results/{prefix}_results.csv` | Same data in CSV format |
| `checkpoints/{prefix}_checkpoint.json` | Resume state — delete to force a fresh run |
| `cost_reports/{prefix}_cost_log.json` | Per-call token counts and costs |
| `cost_reports/{prefix}_cost_summary.json` | Aggregated totals by call type |

---

## Key Results

| Model | Total Cost | Runtime | Output Tokens |
|---|---|---|---|
| GPT-4o-mini | ~$0.002 | ~30s | ~1,150 |
| GPT-5-mini | ~$0.020 | ~100s | ~9,000 |

**OCEAN extraction:** GPT-5-mini correctly recovers the rank ordering Maya > Alex > David on extraversion across all 3 relationship types. GPT-4o-mini compresses extreme profiles (David professional: designed 0.25, extracted 0.40).

**Voice differentiation:** All 18 outputs show clear persona-appropriate tone. ModifyReply correctly removed excessive warmth from David's drafts and added enthusiasm to Maya's. Zero constraint violations across all final outputs.

---

## Dependencies

- Python 3.8+
- `openai >= 1.0` — `pip install openai`
- No other external libraries required

---

## Notes on GPT-5-mini

The GPT-5 model family rejects custom `temperature` parameters (returns HTTP 400). The `gpt5mini_V3_*.py` scripts include a guard function that strips the temperature argument when the model name starts with `gpt-5`. If you add a new model, check whether it accepts temperature before passing it.

---

## Academic Context

This project was completed for EECE 5668 (Large Language Models) at Northeastern University, Spring 2026, taught by Professor Roi Yehoshua. The work focuses on the Personalized Content Generation track of the course project options.

**Report:** See `final_report.pdf` (or compile from `final_report.tex` using pdflatex) for the full AAAI-format writeup including literature review, methodology, and empirical analysis.
