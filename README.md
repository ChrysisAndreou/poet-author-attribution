# Transformer Poet Attribution

Transformer ensemble for attributing classical poems to one of 42 authors. The
project combines four independently trained classifiers, sliding-window
inference for long poems, weighted soft voting, and a confidence-based rejection
heuristic.

**Live demo:** [Hugging Face Space](https://huggingface.co/spaces/Mohamad-pn/poet-classification)

## Results

All models were evaluated on the same held-out project test split.

| Model | Strategy | Test accuracy |
|---|---|---:|
| DistilBERT baseline | Truncated input | 83.2% |
| RoBERTa | Class-balanced training | 87.6% |
| DeBERTa-v3-large | PEFT/LoRA + LLRD | 88.9% |
| RoBERTa | Sliding-window aggregation | 91.0% |
| **Weighted four-model ensemble** | Soft voting | **93.75%** |

The ensemble reduced the error rate of the strongest individual model from
9.0% to 6.25% on this split.

## Chrysis Andreou's Contribution

- Managed initial dataset exploration and the 42-author filtering analysis.
- Designed the DeBERTa-v3-large PEFT/LoRA fine-tuning strategy.
- Implemented layer-wise learning-rate decay and long-document processing.
- Developed the weighted ensemble logic and interactive inference interface.
- Contributed to the poetry scraping workflow.

The complete team ownership boundary is documented in
[CONTRIBUTIONS.md](CONTRIBUTIONS.md).

## System

```text
poem
  -> overlapping 512-token windows
  -> four transformer classifiers
  -> per-model chunk aggregation
  -> weighted probability average
  -> author prediction or low-confidence rejection
```

Ensemble weights:

| Model | Weight |
|---|---:|
| Mohamad, RoBERTa sliding window | 0.40 |
| Chrysis, DeBERTa-v3-large PEFT | 0.30 |
| Christian, class-balanced RoBERTa | 0.20 |
| Christopher, DistilBERT baseline | 0.10 |

The 50% rejection threshold is a project heuristic for obviously unrelated
inputs. It is not a general-purpose out-of-distribution guarantee.

## Dataset

The collection pipeline scraped 24,750 records from
`public-domain-poetry.com`. Filtering for authors with enough long-form material
produced 15,187 poems across 42 authors. A deterministic stratified 20% split
created the shared 3,038-item test set.

Raw poem text is not redistributed in this repository. This keeps the repository
small and avoids republishing source material with uncertain jurisdiction-specific
copyright status. The scraper and aggregate metadata are included under
[data](data).

## Run the Demo

Python 3.10+ is recommended. Loading all four models requires several gigabytes
of memory; a CUDA GPU is strongly recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

The application downloads the following public artifacts from Hugging Face:

- [`Mohamad-pn/poet-chrysis`](https://huggingface.co/Mohamad-pn/poet-chrysis)
- [`Mohamad-pn/poet-mohammad`](https://huggingface.co/Mohamad-pn/poet-mohammad)
- [`Mohamad-pn/poet-christian`](https://huggingface.co/Mohamad-pn/poet-christian)
- [`Mohamad-pn/poet-christopher`](https://huggingface.co/Mohamad-pn/poet-christopher)

## Repository Layout

```text
app.py                      Gradio application and model loading
ensemble.py                 Testable weighted-voting logic
data/
  DATASET.md                Collection, filtering, and limitations
  ml_ready_dataset_metadata.json
  scraping/                 Selenium collection scripts
notebooks/
  training/                 Four team training workflows
  inference/                Colab ensemble inference
docs/
  project-report.pdf
  project-presentation.pdf
tests/                      Ensemble unit tests
```

## Verification

```bash
pip install -r requirements-dev.txt
python -m compileall -q app.py ensemble.py data/scraping
python -m pytest
```

## Limitations

- Results are specific to the project's fixed dataset and held-out split.
- The collection is dominated by historical English-language poetry.
- Modern, translated, experimental, or unseen-author poetry is out of
  distribution.
- Four-model inference is computationally expensive.
- The confidence threshold was selected empirically and needs broader
  calibration before production use.

## Academic Context

This was a four-person MSc Artificial Intelligence team project at the
University of Cyprus. The [project report](docs/project-report.pdf) contains the
methodology, experiments, analysis, and detailed contribution statement.

Project code and notebooks are published for portfolio and review purposes.
Third-party datasets, pretrained models, and model artifacts remain subject to
their respective terms.
