---
name: verify
description: Checks the publish plan with a dry run, serves a static Space (ml-interview-space) and confirms it loads, and says how to boot a Gradio Space and what that needs.
---

# Verify the HuggingFace portfolio

16 independent projects, no single app. Pick the step that matches what changed.

1. Install the root tooling (no gradio, torch or transformers):

   ```bash
   python -m venv .venv && . .venv/bin/activate && pip install -r requirements-dev.txt
   ```

2. Publish plan (no network, no `huggingface_hub`, no token):

   ```bash
   python scripts/publish_to_hub.py --dry-run
   ```

   Expect every project folder listed against its `gr8monk3ys/<repo>` id,
   `Done. (dry run -- nothing uploaded)` and exit 0. `!! missing` lines for the
   gitignored weights and parquet data are normal. An unmapped folder fails the run.

3. Static Spaces (`ml-interview-space`, `model-selector-space`,
   `dataset-explorer-space`: `index.html`, no server code):

   ```bash
   python -m http.server 3162 --directory ml-interview-space &
   sleep 1
   curl -s localhost:3162 | grep -o '<title>[^<]*</title>'
   kill %1   # expect <title>ML Interview Drill</title>
   ```

4. Gradio Spaces (every other `*-space`): `cd <space> && pip install -r requirements.txt && python app.py`,
   open `http://127.0.0.1:7860`, stop with Ctrl-C. The LLM and image Spaces
   need `HF_TOKEN` to return anything; their `core.py` logic is covered by `pytest`.
