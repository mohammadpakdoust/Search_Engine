#!/usr/bin/env python3
"""
Simplistic Search Engine (Movie Reviews) — Assignment 1

What it DOES:
- Indexes a folder of movie review text files (.txt) OR (optionally) the NLTK movie_reviews corpus.
- Cleans text via: lowercase, tokenization, stopword removal, light stemming.
- Builds an inverted index: term -> {doc_id: [positions]}
- Supports queries:
  - single word:       "amazing"
  - multi-word AND:    "amazing acting"  (documents must contain ALL terms)
  - phrase boost:      "\"great acting\"" (exact phrase gets a score boost)
- Ranks results with TF-IDF cosine similarity (vector space model).
- Prints top K results with snippet preview.

What it DOESN’T:
- No web crawling / no live indexing.
- No spelling correction, synonyms, abbreviations, or fuzzy matching.
- No advanced ranking signals (PageRank, click data, authority).
- No UI, no pagination, no learning-to-rank.

Assumptions:
- Input documents are plain text and represent "movie reviews".
- A "document" is one review file.
- Query intent is AND across terms (for simplicity and stronger relevance).
- Stemming is intentionally light/heuristic (not full Porter stemmer).

How to run:
1) Local folder mode (recommended):
   - Put .txt reviews in a folder, e.g. ./reviews/
   - Run:
       python mohammad_pakdoust_search_engine.py --data ./reviews

2) Optional NLTK dataset mode (if you have NLTK installed):
   - Run:
       python mohammad_pakdoust_search_engine.py --use-nltk

Design summary (pipeline):
Documents -> Clean/Tokenize -> Build Inverted Index + TF counts -> Compute IDF -> Query -> Score -> Rank -> Display

Author: Mohammad Pakdoust
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
from dataclasses import dataclass
from typing import Dict, List, Tuple, Iterable, Set, Optional


# -----------------------------
# Text processing
# -----------------------------

DEFAULT_STOPWORDS = {
    # A compact English stopword list (kept small on purpose; you can expand)
    "a","an","and","are","as","at","be","but","by","for","if","in","into","is","it",
    "no","not","of","on","or","such","that","the","their","then","there","these",
    "they","this","to","was","will","with","were","you","your","i","we","he","she",
    "him","her","them","my","our","me","us","from","so","too","very","can","could",
    "would","should","do","does","did","done","have","has","had","having"
}

TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


def light_stem(token: str) -> str:
    """
    A small, readable stemmer (NOT full Porter).
    Good enough for an assignment demo while staying dependency-free.
    """
    t = token
    if len(t) <= 3:
        return t

    # Common suffix stripping (very light)
    for suf in ("ingly", "edly", "ingly", "ingly", "ness", "ment"):
        if t.endswith(suf) and len(t) - len(suf) >= 3:
            return t[:-len(suf)]

    for suf in ("ing", "ed", "ly", "es", "s"):
        if t.endswith(suf) and len(t) - len(suf) >= 3:
            t = t[:-len(suf)]
            break

    # Normalize a couple of endings
    if t.endswith("i") and len(t) > 3:
        # e.g., "happi" -> "happy" (very rough)
        t = t[:-1] + "y"

    return t


@dataclass
class Document:
    doc_id: str
    title: str
    text: str


class TextProcessor:
    def __init__(self, stopwords: Optional[Set[str]] = None, do_stem: bool = True):
        self.stopwords = stopwords if stopwords is not None else DEFAULT_STOPWORDS
        self.do_stem = do_stem

    def tokenize_with_positions(self, text: str) -> List[Tuple[str, int]]:
        """
        Returns: list of (term, position) after cleaning.
        """
        terms: List[Tuple[str, int]] = []
        pos = 0
        for m in TOKEN_RE.finditer(text.lower()):
            tok = m.group(0)
            if tok in self.stopwords:
                continue
            if self.do_stem:
                tok = light_stem(tok)
            terms.append((tok, pos))
            pos += 1
        return terms

    def tokenize(self, text: str) -> List[str]:
        return [t for (t, _) in self.tokenize_with_positions(text)]


# -----------------------------
# Indexing + scoring
# -----------------------------

class InvertedIndex:
    """
    term -> doc_id -> [positions]
    Also stores per-doc TF counts for scoring.
    """
    def __init__(self):
        self.postings: Dict[str, Dict[str, List[int]]] = {}
        self.doc_tf: Dict[str, Dict[str, int]] = {}
        self.doc_len: Dict[str, int] = {}   # number of terms (after cleaning)
        self.documents: Dict[str, Document] = {}

        # IDF values computed after indexing:
        self.idf: Dict[str, float] = {}

    def add_document(self, doc: Document, term_positions: List[Tuple[str, int]]) -> None:
        self.documents[doc.doc_id] = doc

        tf: Dict[str, int] = {}
        for term, position in term_positions:
            tf[term] = tf.get(term, 0) + 1
            self.postings.setdefault(term, {}).setdefault(doc.doc_id, []).append(position)

        self.doc_tf[doc.doc_id] = tf
        self.doc_len[doc.doc_id] = len(term_positions)

    def finalize(self) -> None:
        """
        Compute IDF for each term using a smoothed formula.
        """
        N = len(self.documents)
        if N == 0:
            return
        for term, doc_map in self.postings.items():
            df = len(doc_map)
            # Smoothed IDF:
            self.idf[term] = math.log((1 + N) / (1 + df)) + 1.0

    def get_docs_containing(self, term: str) -> Set[str]:
        return set(self.postings.get(term, {}).keys())

    def phrase_in_doc(self, phrase_terms: List[str], doc_id: str) -> bool:
        """
        Exact phrase match using position lists.
        True if phrase terms occur in order with consecutive positions.
        """
        if not phrase_terms:
            return False
        first = phrase_terms[0]
        if first not in self.postings or doc_id not in self.postings[first]:
            return False

        candidate_positions = set(self.postings[first][doc_id])
        for i in range(1, len(phrase_terms)):
            term = phrase_terms[i]
            if term not in self.postings or doc_id not in self.postings[term]:
                return False
            next_positions = set(self.postings[term][doc_id])
            # shift candidates by +1 each step
            candidate_positions = {p + 1 for p in candidate_positions} & next_positions
            if not candidate_positions:
                return False
        return True


class SearchEngine:
    def __init__(self, processor: TextProcessor, index: InvertedIndex):
        self.processor = processor
        self.index = index

    def _query_vector(self, terms: List[str]) -> Dict[str, float]:
        """
        Build TF-IDF weights for query.
        """
        tf: Dict[str, int] = {}
        for t in terms:
            tf[t] = tf.get(t, 0) + 1

        vec: Dict[str, float] = {}
        for t, c in tf.items():
            if t in self.index.idf:
                # log TF scaling
                vec[t] = (1.0 + math.log(c)) * self.index.idf[t]
        return vec

    def _doc_vector_norm(self, doc_id: str, terms: Iterable[str]) -> float:
        """
        Compute norm of doc vector, restricted to query terms for efficiency.
        """
        tf_map = self.index.doc_tf.get(doc_id, {})
        s = 0.0
        for t in terms:
            c = tf_map.get(t, 0)
            if c <= 0:
                continue
            w = (1.0 + math.log(c)) * self.index.idf.get(t, 0.0)
            s += w * w
        return math.sqrt(s) if s > 0 else 0.0

    def search(self, raw_query: str, top_k: int = 10, phrase_boost: float = 1.25) -> List[Tuple[str, float]]:
        """
        Returns list of (doc_id, score) sorted by score desc.
        Multi-word strategy: AND (intersection).
        Phrase in quotes gets a boost if found in a doc.
        """
        raw_query = raw_query.strip()
        if not raw_query:
            return []

        # Detect phrase in quotes: "some phrase here"
        phrase_text = None
        m = re.search(r"\"(.+?)\"", raw_query)
        if m:
            phrase_text = m.group(1)

        # Tokenize query terms (without quotes noise)
        cleaned_query = raw_query.replace('"', ' ')
        q_terms = self.processor.tokenize(cleaned_query)
        q_terms = list(dict.fromkeys(q_terms))  # unique while preserving order

        if not q_terms:
            return []

        # Candidate docs = intersection (AND)
        candidate_docs = None
        for t in q_terms:
            docs = self.index.get_docs_containing(t)
            candidate_docs = docs if candidate_docs is None else (candidate_docs & docs)

        if not candidate_docs:
            return []

        # Build query vector & its norm
        q_vec = self._query_vector(q_terms)
        q_norm = math.sqrt(sum(w*w for w in q_vec.values())) if q_vec else 0.0
        if q_norm == 0.0:
            return []

        # Optional phrase terms
        phrase_terms = self.processor.tokenize(phrase_text) if phrase_text else []

        # Score candidates via cosine similarity
        scored: List[Tuple[str, float]] = []
        for doc_id in candidate_docs:
            d_norm = self._doc_vector_norm(doc_id, q_vec.keys())
            if d_norm == 0.0:
                continue

            # dot product between query and doc vectors (restricted)
            tf_map = self.index.doc_tf.get(doc_id, {})
            dot = 0.0
            for t, qw in q_vec.items():
                c = tf_map.get(t, 0)
                if c <= 0:
                    continue
                dw = (1.0 + math.log(c)) * self.index.idf.get(t, 0.0)
                dot += qw * dw

            score = dot / (q_norm * d_norm)

            # phrase boost if exact phrase appears
            if phrase_terms and self.index.phrase_in_doc(phrase_terms, doc_id):
                score *= phrase_boost

            scored.append((doc_id, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def snippet(self, doc_id: str, query: str, max_chars: int = 220) -> str:
        """
        Make a small preview snippet. (Simple; not a core feature.)
        """
        doc = self.index.documents[doc_id]
        text = re.sub(r"\s+", " ", doc.text).strip()
        if len(text) <= max_chars:
            return text

        # Try to find first occurrence of any query token
        q_terms = self.processor.tokenize(query.replace('"', ' '))
        for term in q_terms[:5]:
            m = re.search(re.escape(term), text.lower())
            if m:
                start = max(0, m.start() - 60)
                end = min(len(text), start + max_chars)
                return ("..." if start > 0 else "") + text[start:end] + ("..." if end < len(text) else "")
        return text[:max_chars] + "..."


# -----------------------------
# Data loading
# -----------------------------

def load_txt_folder(folder: str) -> List[Document]:
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Folder not found: {folder}")

    docs: List[Document] = []
    for root, _, files in os.walk(folder):
        for fn in files:
            if not fn.lower().endswith(".txt"):
                continue
            path = os.path.join(root, fn)
            try:
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    text = f.read()
            except Exception as e:
                print(f"[WARN] Could not read {path}: {e}", file=sys.stderr)
                continue

            doc_id = os.path.relpath(path, folder)
            title = os.path.splitext(fn)[0]
            docs.append(Document(doc_id=doc_id, title=title, text=text))

    if not docs:
        raise ValueError(f"No .txt files found in: {folder}")

    return docs


def load_nltk_movie_reviews() -> List[Document]:
    try:
        import nltk  # type: ignore
        from nltk.corpus import movie_reviews  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "NLTK not available. Install it or use --data to load local .txt files.\n"
            "Install: pip install nltk"
        ) from e

    # Ensure corpus is present
    try:
        movie_reviews.categories()
    except Exception:
        nltk.download("movie_reviews")

    docs: List[Document] = []
    for fid in movie_reviews.fileids():
        # NLTK gives words; join to text
        words = movie_reviews.words(fid)
        text = " ".join(words)
        doc_id = fid
        title = fid
        docs.append(Document(doc_id=doc_id, title=title, text=text))

    if not docs:
        raise ValueError("NLTK movie_reviews loaded but no documents found.")
    return docs


# -----------------------------
# CLI
# -----------------------------

def build_engine(docs: List[Document], do_stem: bool = True) -> SearchEngine:
    processor = TextProcessor(do_stem=do_stem)
    index = InvertedIndex()

    for d in docs:
        term_positions = processor.tokenize_with_positions(d.text)
        index.add_document(d, term_positions)

    index.finalize()
    return SearchEngine(processor, index)


def interactive_loop(engine: SearchEngine, top_k: int) -> None:
    print("\nSearch Engine ready.")
    print('Type a query (examples: amazing acting  |  "great acting"). Type "exit" to quit.\n')

    while True:
        try:
            q = input("query> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            return

        if not q:
            continue
        if q.lower() in {"exit", "quit"}:
            print("Bye!")
            return

        results = engine.search(q, top_k=top_k)
        if not results:
            print("No results.\n")
            continue

        for rank, (doc_id, score) in enumerate(results, start=1):
            doc = engine.index.documents[doc_id]
            print(f"{rank:>2}. score={score:.4f}  doc={doc_id}  title={doc.title}")
            print(f"    {engine.snippet(doc_id, q)}")
        print()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Simplistic Search Engine for Movie Reviews (inverted index + TF-IDF ranking)"
    )
    parser.add_argument("--data", type=str, default=None,
                        help="Path to folder containing .txt movie review files (recommended).")
    parser.add_argument("--use-nltk", action="store_true",
                        help="Use NLTK movie_reviews corpus (downloads if missing).")
    parser.add_argument("--top-k", type=int, default=10, help="Number of results to show.")
    parser.add_argument("--no-stem", action="store_true", help="Disable stemming.")
    args = parser.parse_args()

    if not args.data and not args.use_nltk:
        print("Error: choose one data source: --data FOLDER  OR  --use-nltk", file=sys.stderr)
        print("Example: python mohammad_pakdoust_search_engine.py --data ./reviews", file=sys.stderr)
        return 2

    # Load docs
    if args.use_nltk:
        docs = load_nltk_movie_reviews()
        print(f"Loaded {len(docs)} reviews from NLTK movie_reviews.")
    else:
        docs = load_txt_folder(args.data)
        print(f"Loaded {len(docs)} reviews from folder: {args.data}")

    # Build engine
    engine = build_engine(docs, do_stem=(not args.no_stem))
    print(f"Indexed {len(engine.index.documents)} docs.")
    print(f"Vocabulary size (unique terms): {len(engine.index.postings)}")

    # Run loop
    interactive_loop(engine, top_k=args.top_k)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())