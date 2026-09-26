# Movie Review Search Engine

A compact search engine built from first principles in Python to demonstrate the core mechanics of information retrieval.

It supports **single-term search, multi-term AND queries, phrase matching, positional indexing, TF-IDF weighting, and cosine-similarity ranking**.

## Architecture

![Search Engine Architecture](./movie_review_search_engine_diagram_1772377412562.png)

```text
Documents
  ↓
Text preprocessing
  ↓
Positional inverted index
  ↓
TF-IDF weights
  ↓
Query processing
  ↓
Cosine-similarity ranking
  ↓
Top results
```

## Core features

- Local text-document ingestion
- Lowercasing, tokenization, stopword removal, and optional stemming
- Positional inverted index
- TF-IDF document weighting
- Cosine-similarity ranking
- Multi-term AND queries
- Exact phrase matching using stored token positions
- Configurable top-k results
- Optional NLTK movie-review corpus

## Query behavior

| Query | Behavior |
|---|---|
| `amazing` | Finds documents containing the term |
| `great acting` | Requires both terms and ranks matching documents |
| `"great acting"` | Detects the exact phrase and applies a phrase boost |

## Ranking

Term weights use a logarithmic TF-IDF scheme:

```text
TF-IDF(t,d) = (1 + log TF(t,d)) × IDF(t)
```

Documents are ranked by cosine similarity between the query vector and each document vector.

## Run locally

### Local document folder

```bash
python3 mohammad_pakdoust_search_engine.py --data ./reviews
```

### Optional NLTK corpus

```bash
pip install nltk
python3 mohammad_pakdoust_search_engine.py --use-nltk
```

### CLI options

| Option | Description |
|---|---|
| `--data FOLDER` | Folder containing `.txt` documents |
| `--use-nltk` | Use NLTK's movie-review corpus |
| `--top-k N` | Number of ranked results to return |
| `--no-stem` | Disable stemming |

## Design choices

**AND semantics** were chosen for multi-term queries to favor precision on a small corpus.  
**Positional postings** allow exact phrase detection without rescanning every document.  
The default local-folder mode uses only the Python standard library.

## Scope and limitations

This is a compact educational implementation of classical information retrieval. It intentionally does not include web crawling, spell correction, learning-to-rank, semantic embeddings, or real-time indexing.

Originally developed as part of MCDA coursework at Saint Mary's University and cleaned up here as a standalone portfolio project.
