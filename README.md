# 🎬 Simple Movie Review Search Engine

> **Course:** MCDA 5580 — Assignment 1  
> **Author:** Mohammad Pakdoust  
> **Instructor:** Sreejata Chatterje

---

## Architecture

![Simplistic Movie Review Search Engine Architecture](./movie_review_search_engine_diagram_1772377412562.png)

---

## Overview

This project implements a simplistic search engine in Python that indexes and searches a collection of movie reviews. The goal of the project is to demonstrate the core components of a real search engine, including preprocessing, inverted indexing, query processing, and ranking.

The search engine runs locally and supports single-word, multi-word, and phrase queries.

---

## Dataset

The search engine indexes a small dataset of movie reviews collected from online film review articles and stored as local text files.

- Each document represents **one movie review** and is stored as a `.txt` file inside a folder named `reviews/`.
- The system treats each file as a **separate searchable document**.

### Sample review files

```
reviews/
├── avatar_fire_and_ash.txt
├── hp_prisoner_azkaban.txt
├── marty_supreme.txt
├── one_battle_after_another.txt
├── review_001.txt
├── review_002.txt
└── review_003.txt
```

---

## System Design / Pipeline

The search engine follows a pipeline architecture:

```
Dataset Loading  →  Text Preprocessing  →  Inverted Index Construction
    →  TF-IDF Weight Computation  →  Query Processing
        →  Ranking using Cosine Similarity  →  Return Top Results
```

---

## Text Preprocessing

Before indexing, each document is cleaned using standard information retrieval techniques:

1. **Convert text to lowercase**
2. **Tokenize** text into words
3. **Remove stopwords** (common words like *the*, *is*, *and*)
4. **Apply light stemming** (reduce words to root forms)

These steps improve matching between user queries and documents.

---

## Inverted Index

The core of the system is an **inverted index**.

Instead of storing `documents → words`, the system stores:

```
term → documents containing the term + positions
```

**Example:**

```
acting → { doc1: [5, 18],  doc3: [2] }
```

This enables **fast retrieval** of documents containing query terms and supports **exact phrase matching** using position lists. The inverted index reduces search time from scanning every document to directly retrieving only documents that contain the query terms.

---

## Query Processing

When the user enters a query:

1. The query is **cleaned** using the same preprocessing steps applied to documents.
2. The system finds documents containing **all** query words (**AND logic**). AND logic was chosen over OR logic to increase precision and ensure returned documents are more relevant to user intent — in small datasets, it reduces noise and produces clearer ranking results.
3. If the query contains quotation marks, the engine checks for **exact phrase matches** and boosts their score.

### Supported query types

| Query type | Example | Behaviour |
|---|---|---|
| Single word | `amazing` | Returns docs containing *amazing* |
| Multi-word (AND) | `great acting` | Returns docs containing **all** terms |
| Phrase search | `"great acting"` | AND match + position-based phrase boost (×1.25) |

```
query> amazing
query> great acting
query> "great acting"
query> exit
```

---

## Ranking Algorithm

The search engine ranks results using **TF-IDF with cosine similarity**.

### Term Frequency (TF)
Measures how often a term appears in a document.

```
TF-IDF weight:  w(t, d) = (1 + log TF(t, d)) × IDF(t)
```

### Inverse Document Frequency (IDF)
Reduces the importance of common words that appear across many documents.

```
IDF(t) = log( (1 + N) / (1 + df(t)) ) + 1
```

### Cosine Similarity
Measures the similarity between the **query vector** and each **document vector**:

```
sim(q, d) = (q⃗ · d⃗) / (|q⃗| × |d⃗|)
```

Documents with higher similarity scores appear first. Phrase matches receive a small **score boost**.

---

## How to Run

### Option 1 — Local folder (recommended)

```bash
python3 mohammad_pakdoust_search_engine.py --data ./reviews
```

### Option 2 — NLTK corpus

```bash
pip install nltk
python3 mohammad_pakdoust_search_engine.py --use-nltk
```

### CLI flags

| Flag | Default | Description |
|---|---|---|
| `--data FOLDER` | — | Path to folder of `.txt` review files |
| `--use-nltk` | `False` | Use NLTK `movie_reviews` corpus |
| `--top-k N` | `10` | Number of results to display |
| `--no-stem` | `False` | Disable light stemming |

---

## Sample Output

```
Loaded 7 reviews from folder: ./reviews
Indexed 7 docs.
Vocabulary size (unique terms): 499

Search Engine ready.
Type a query (examples: amazing acting  |  "great acting"). Type "exit" to quit.

query> visual
 1. score=1.0000  doc=avatar_fire_and_ash.txt      title=avatar_fire_and_ash
    ...the movie remains visually stunning and emotionally engaging...
 2. score=1.0000  doc=one_battle_after_another.txt  title=one_battle_after_another
    ...Technically, the movie is described as visually impressive and carefully crafted...
 3. score=1.0000  doc=review_001.txt                title=review_001
    This movie was amazing. Great acting and stunning visuals...

query> emotional storytelling
 1. score=0.9980  doc=hp_prisoner_azkaban.txt
 2. score=0.9380  doc=avatar_fire_and_ash.txt
 3. score=0.9187  doc=one_battle_after_another.txt
```

---

## What the System Does NOT Do

This is a simplified educational search engine. It does **not** include:

- ❌ Web crawling
- ❌ Spell correction
- ❌ Synonym detection
- ❌ PageRank or link analysis
- ❌ Machine learning ranking
- ❌ Real-time indexing

---

## Assumptions

- Documents are **plain text** movie reviews.
- Each file represents **one document**.
- Queries use **AND logic** between terms.
- Dataset is **small** and runs locally.

---

## Dependencies

| Package | Required? | Purpose |
|---|---|---|
| Python ≥ 3.8 | ✅ Yes | Core runtime |
| `nltk` | ⚠️ Optional | Only needed for `--use-nltk` mode |

No `pip install` is needed for the default local-folder mode — the engine is **pure Python stdlib**.

---

## Conclusion

This project demonstrates the core ideas behind modern search engines in a simplified and understandable way. It shows how documents can be indexed, searched, and ranked using classical information retrieval techniques — including text preprocessing, an inverted index, TF-IDF weighting, and cosine similarity — all implemented from scratch without external dependencies.

---

*MCDA 5580 · Information Retrieval · Assignment 1*
