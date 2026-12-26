---
title: Dataset Explorer
emoji: 📊
colorFrom: blue
colorTo: green
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Explore any HuggingFace dataset visually
tags:
  - datasets
  - data-exploration
  - eda
  - visualization
  - datasets-server
  - static
---

# Dataset Explorer

Explore any HuggingFace dataset instantly with statistics, visualizations, and sample data.

## Features

### Instant Exploration
- Enter any dataset ID from the HuggingFace Hub
- See statistics, distributions, and samples immediately
- Reads only the first 20, 50 or 100 rows, so large datasets open as fast as small ones

### Visual Statistics
- Column types and null percentages
- Value distributions for numeric columns
- Value counts for text columns with few distinct values
- Charts drawn for up to four columns

### Quick Access
Popular datasets available with one click:
- `stanfordnlp/imdb` - Movie reviews sentiment
- `rajpurkar/squad` - Question answering
- `fancyzhx/ag_news` - News classification
- `dair-ai/emotion` - Emotion detection
- And more!

## How to Use

1. **Enter a dataset ID** as `owner/name` (e.g., `stanfordnlp/imdb`). The old short names such as `imdb` no longer resolve.
2. **Pick a config and split** from the lists, which fill in once the ID is found
3. **Click Explore** to analyze

## Example Datasets

| Dataset | Description | Configs |
|---------|-------------|---------|
| `stanfordnlp/imdb` | Movie reviews | None |
| `rajpurkar/squad` | Question answering | None |
| `nyu-mll/glue` | NLU benchmark | mrpc, sst2, cola, etc. |
| `Salesforce/wikitext` | Language modeling | wikitext-2-raw-v1, etc. |
| `dair-ai/emotion` | Emotion classification | None |

## Technical Details

| Component | Technology |
|-----------|------------|
| Page | Static HTML and JavaScript, no server |
| Data Loading | HuggingFace datasets-server REST API |
| Visualization | SVG drawn in the browser |

## Use Cases

- **Quick dataset preview** before downloading
- **Understanding data structure** for new projects
- **Comparing datasets** for your use case
- **Teaching** data science concepts

## License

MIT

## Author

Built by [Lorenzo Scaturchio](https://huggingface.co/gr8monk3ys)
