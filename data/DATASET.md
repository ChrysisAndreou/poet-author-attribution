# Dataset

## Collection

The project scraper collected poem records from
[`public-domain-poetry.com`](https://public-domain-poetry.com). Each record
contained:

- author
- title
- poem text
- source URL

The unfiltered collection contained 24,750 records from 99 author labels.
Aggregate statistics are available in
[`ml_ready_dataset_metadata.json`](ml_ready_dataset_metadata.json).

## Modeling Filter

The modeling workflow:

1. Retained authors with at least 180 collected poems.
2. Retained poems longer than 500 characters.
3. Retained authors with more than 150 long poems.

This produced 15,187 poems across 42 authors.

## Evaluation Split

A deterministic stratified split with `random_state=42` reserved 20% of the
filtered collection as a shared test set. All four models and the final ensemble
were evaluated against that same 3,038-item split.

## Why Raw Text Is Excluded

The repository includes collection code and aggregate metadata, but not the raw
poem text. A website's "public domain" label is not sufficient to establish that
every item is freely redistributable in every jurisdiction. Anyone rerunning the
scraper is responsible for reviewing the source site's terms, robots policy,
copyright status, and request-rate expectations.

## Known Biases

- Historical poetry dominates the collection.
- English-language and translated canonical authors dominate the labels.
- Author frequency varies substantially.
- Website selection and transcription errors can enter the training data.
- The trained classifier should not be treated as a general detector for all
  poetry or all authors.
