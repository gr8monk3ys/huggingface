# HuggingFace Portfolio - Claude Code Guide

## Project Structure

This is a monorepo containing 16 independent HuggingFace projects (datasets, models, and Spaces). Each subfolder is designed to be published independently to the HuggingFace Hub.

```
huggingface/
# --- Academic Paper Intelligence ---
├── academic-papers-dataset/   # Dataset: arXiv paper metadata (cs.AI/CL/CV/LG, stat.ML)
├── paper-classifier-model/    # Model: DistilBERT arXiv paper classifier
├── paper-summarizer-space/    # Space: BART-Large-CNN summarizer (HF Inference API)
├── paper-recommender-space/   # Space: related-paper recommender via embedding similarity
├── research-assistant-space/  # Space: agentic RAG (plan -> retrieve -> cited answer) over the papers dataset
# --- Resume & Career Tools ---
├── resume-section-classifier/ # Model: DistilBERT resume-section classifier (synthetic data)
├── resume-analyzer-space/     # Space: resume <-> job-description semantic matcher
# --- Financial Analysis ---
├── trading-dashboard-space/   # Space: technical-analysis dashboard (yfinance + Plotly), educational only
# --- AI / LLM Utilities ---
├── code-explainer-space/      # Space: code explanations via Mistral-7B (HF Inference API)
├── prompt-enhancer-space/     # Space: prompt rewriter via Mistral-7B (HF Inference API)
├── model-arena-space/         # Space: side-by-side LLM comparison + voting
├── ml-interview-space/        # Space: ML/DS interview drill (STATIC — index.html, no server)
├── model-selector-space/      # Space: find HF models for a task (STATIC, live Hub query + fallback)
# --- Generative & Data Exploration ---
├── dataset-explorer-space/    # Space: visualize any HF dataset (STATIC)
├── illusion-generator-space/  # Space: optical-illusion image generator (FLUX.1-schnell)
└── style-mixer-space/         # Space: blend two art styles into one image (FLUX.1-schnell)
```

## Conventions

- **Spaces** use Gradio 5.31 (pinned `gradio>=5.31.0,<6.0.0`) with `app.py` as the entry point
- **Exception:** `ml-interview-space`, `model-selector-space` and `dataset-explorer-space` are
  **static** Spaces (`sdk: static`, `index.html`, no `requirements.txt`). Their data is local or
  comes from public Hub APIs the browser can call, so they need no server — which means they are
  free, always on, and unaffected by the Gradio/PRO gate. Prefer static for any Space that does not call a
  model; a sleeping Gradio Space serves nobody.
- **LLM/image Spaces** call the HuggingFace Inference API via `huggingface_hub.InferenceClient` and need an `HF_TOKEN` secret set in Space Settings
- **Models** use HuggingFace Transformers Trainer API with early stopping
- **Datasets** use HuggingFace Datasets library with Parquet storage
- All projects are MIT licensed
- Each project has its own `requirements.txt`

## Key Patterns

- Models are fine-tuned from pretrained checkpoints (DistilBERT, BART-Large-CNN)
- Spaces handle PDF input via PyMuPDF (fitz)
- `paper-summarizer-space` chunks long documents on paragraph boundaries, falling
  back to sentence boundaries for an oversized paragraph. This is specific to that
  Space, not a repo-wide pattern -- nothing else chunks text
- Scoring systems use composite metrics (e.g., 60% semantic + 40% keyword overlap)

## Development

```bash
# Run any Space locally
cd <space-folder>
pip install -r requirements.txt
python app.py

# Train a model
cd <model-folder>
pip install -r requirements.txt
python train.py

# Run the test suite (from the repo root)
pip install -r requirements-dev.txt
pytest
```

Tests live in `tests/` and cover the shared, network-free logic: `hf_client`
(the inference helper each LLM/image Space vendors a copy of) and the per-Space
`core.py` modules. They deliberately do not import `app.py` files, which would
require every Space's UI dependencies.

## Publishing to the Hub

`scripts/publish_to_hub.py` is the one-shot publisher. It maps each local
folder to its Hub repo id -- these differ, since folders carry `-space` /
`-model` suffixes that the Hub repos do not -- and uploads cards, scripts,
trained weights, and parquet data to the right repo type.

```bash
hf auth login              # required to publish; --dry-run needs neither
python scripts/publish_to_hub.py --dry-run          # no network, no huggingface_hub
python scripts/publish_to_hub.py --only spaces|models|datasets
```

Deciding what to upload (`plan`) and uploading it (`execute`) are separate, so
`--dry-run` is just printing the plan and is covered by `tests/test_publish_plan.py`.
The three folder-to-repo tables are reconciled against the filesystem on every
run: a project folder that is neither mapped nor listed in `NOT_PUBLISHED` fails
the run rather than being silently skipped.

Uploads from a project root use an extension allowlist (`.py`, `.txt`, `.md`),
so a stray venv or checkpoint cannot leak to the Hub by being forgotten.

Note: creating a *new* Gradio Space now requires a PRO subscription (the Hub
returns 402); existing Spaces remain writable. The script reports such a repo
as skipped and carries on rather than aborting the run.

## HuggingFace Hub

Projects are published to the `gr8monk3ys` namespace on HuggingFace Hub. Spaces deploy automatically when pushed to their respective HF repos.

## Agent skills

### Issue tracker

GitHub Issues on `gr8monk3ys/huggingface`, via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

The five canonical roles, label string equal to role name. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `GLOSSARY.md` + `docs/adr/` at the repo root. See `docs/agents/domain.md`.
