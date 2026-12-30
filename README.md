# Hugging Face

The source for everything I publish at [huggingface.co/gr8monk3ys](https://huggingface.co/gr8monk3ys): two fine-tuned models, one dataset and 13 Spaces.

![ML Interview Drill: a statistics question above five blacked-out lines, with a Reveal answer button](docs/ml-interview-drill.webp)

*[ML Interview Prep](ml-interview-space): the answer stays redacted until you ask for it.*

The part worth reading first is a failure. The paper summarizer once ignored every paper it was given and returned the first hundred words under the heading "Concise Summary". It looked fine, and the tests were green. [What broke, and why nobody noticed](docs/blog/2026-09-09-my-summarizer-was-not-summarizing.md).

## Models and data

| | What it is | Result |
|---|---|---|
| [paper-classifier](paper-classifier-model) | DistilBERT, sorts arXiv abstracts by subject | 0.829 accuracy on 1,500 held-out papers |
| [resume-section-classifier](resume-section-classifier) | DistilBERT, labels resume text as one of 8 sections | 1.000 on synthetic data, 6 of 8 on hand-written lines |
| [academic-papers-dataset](academic-papers-dataset) | arXiv metadata from cs.AI, cs.CL, cs.CV, cs.LG and stat.ML | 2,019 papers, collected 12 July 2026 |

The perfect score is a leak. The test split comes from the same templates as the training split, so expect about 0.75 on real resumes. The model card says so too.

## Spaces

**Always awake.** Static pages with no server and no model behind them.

- [ML Interview Prep](ml-interview-space): 15 ML and data science questions, answers covered
- [Model Selector](model-selector-space): the Hub's top models for a task, from a live query, with a curated list if the Hub can't be reached
- [Dataset Explorer](dataset-explorer-space): columns, distributions and sample rows for any dataset on the Hub

**Papers**

- [Paper Summarizer](paper-summarizer-space): PDF or text in, summary out, with BART-Large-CNN
- [Paper Recommender](paper-recommender-space): related papers by embedding similarity, over the dataset above
- [Research Assistant](research-assistant-space): plans its own searches, retrieves papers and answers with citations

**Language models**

- [Model Arena](model-arena-space): two models, one prompt, you vote
- [Code Explainer](code-explainer-space): a snippet explained in plain English, with Mistral-7B
- [Prompt Enhancer](prompt-enhancer-space): a short prompt rewritten as a longer one, with Mistral-7B

**Pictures**

- [Optical Illusion Generator](illusion-generator-space): illusions from FLUX.1-schnell
- [Style Mixer](style-mixer-space): two art styles in one picture, also FLUX.1-schnell

**Work and money**

- [Resume Analyzer](resume-analyzer-space): a resume against a job description, by meaning and by missing keywords
- [Trading Dashboard](trading-dashboard-space): indicators and backtests on Yahoo Finance data, for learning only

## Run one

Each folder stands alone. From the repo root:

```bash
# A static Space needs nothing but Python
python -m http.server --directory ml-interview-space

# A Gradio Space
cd paper-recommender-space
pip install -r requirements.txt
python app.py

# A model
cd paper-classifier-model
pip install -r requirements.txt
python train.py
```

Seven Spaces call the Hugging Face Inference API and need an `HF_TOKEN` with inference access: code-explainer, prompt-enhancer, model-arena, research-assistant, illusion-generator, style-mixer and paper-summarizer. On the Hub it goes in Space Settings, under Secrets. The two FLUX Spaces also need inference credits left on the token.

## Work on it

```bash
pip install -r requirements-dev.txt
pytest                                       # no network, no model downloads
python scripts/publish_to_hub.py --dry-run   # what would be uploaded, and where
```

Folders share no code. A Space can't import from outside its own folder on the Hub, so each one carries its own copy of `hf_client.py` ([ADR 0001](docs/adr/0001-vendoring-is-the-only-sharing-mechanism.md)). The publisher fails if a project folder isn't mapped to a Hub repo.

## License

[MIT](LICENSE)
