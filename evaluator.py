import math
import re
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

RANKING_BENCHMARK_SUITE = [
    {
        "domain": "Graph Algorithms",
        "context": (
            "A Minimum Spanning Tree connects all vertices in a weighted undirected graph without cycles "
            "and with minimum total edge weight. Kruskal's algorithm sorts edges by weight and uses a "
            "Union-Find disjoint set data structure to prevent cycles. Prim's algorithm grows the tree "
            "from a starting vertex using a priority queue to select the lightest crossing edge."
        ),
        "expected_concepts": ["minimum spanning tree", "kruskal", "union-find", "prim", "priority queue"],
    },
    {
        "domain": "Natural Language Processing",
        "context": (
            "Text preprocessing converts raw documents into clean tokens through normalization and stopword "
            "removal. TF-IDF weights terms by term frequency and inverse document frequency across a corpus. "
            "Sentence-BERT uses bi-encoder transformers to generate dense semantic embeddings compared via cosine similarity."
        ),
        "expected_concepts": ["text preprocessing", "tf-idf", "sentence-bert", "semantic embeddings", "cosine similarity"],
    },
    {
        "domain": "Machine Learning Evaluation",
        "context": (
            "Supervised learning models require careful validation to detect overfitting on training data. "
            "Stratified k-fold cross-validation preserves class distributions across folds for reliable estimation. "
            "Precision, recall, macro F1 score, and confusion matrices quantify per-class classification quality."
        ),
        "expected_concepts": ["supervised learning", "overfitting", "cross-validation", "precision", "confusion matrices"],
    },
    {
        "domain": "Optical Character Recognition",
        "context": (
            "Optical character recognition converts scanned images into editable machine text. "
            "Image preprocessing such as grayscale conversion, autocontrast, and upscaling improves legibility. "
            "Tesseract OCR combines layout segmentation with LSTM neural networks and reports word confidence scores."
        ),
        "expected_concepts": ["optical character recognition", "image preprocessing", "tesseract", "lstm", "confidence"],
    },
    {
        "domain": "Information Retrieval & Ranking",
        "context": (
            "Hybrid retrieval pipelines combine lexical matching with latent semantic indexing via TruncatedSVD. "
            "Maximal Marginal Relevance reranks candidate results by balancing query relevance against inter-item redundancy. "
            "Mean Reciprocal Rank and NDCG measure how effectively relevant results appear at top positions."
        ),
        "expected_concepts": ["hybrid retrieval", "truncatedsvd", "maximal marginal relevance", "mean reciprocal rank", "ndcg"],
    },
    {
        "domain": "Deep Learning Architectures",
        "context": (
            "Transformer encoders rely on multi-head self-attention to model long-range token dependencies. "
            "Residual skip connections and layer normalization stabilize backpropagation through deep layers. "
            "Convolutional neural networks extract spatial hierarchies for image classification tasks."
        ),
        "expected_concepts": ["transformer", "self-attention", "residual", "backpropagation", "convolutional neural networks"],
    },
]


def benchmark_intent_classifiers(csv_path, n_splits=5):
    """
    Evaluate four supervised intent classifiers using Stratified K-Fold
    cross-validation on the labeled intent dataset.
    """
    data = pd.read_csv(csv_path).fillna("")
    if not {"intent", "question"}.issubset(data.columns) or data.empty:
        raise ValueError("Dataset must contain 'intent' and 'question' columns.")

    # Keep classes that have at least n_splits samples for valid stratified CV.
    counts = data["intent"].value_counts()
    valid_intents = counts[counts >= 2].index
    filtered = data[data["intent"].isin(valid_intents)].copy()
    min_class_count = int(filtered["intent"].value_counts().min())
    folds = min(n_splits, min_class_count)
    if folds < 2:
        raise ValueError("Not enough labeled samples per intent class for cross-validation.")

    X = filtered["question"].astype(str).tolist()
    y = filtered["intent"].astype(str).tolist()
    labels = sorted(filtered["intent"].unique().tolist())

    classifiers = [
        ("Logistic Regression", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ("Linear SVM (LinearSVC)", LinearSVC(class_weight="balanced", random_state=42)),
        ("Multinomial Naive Bayes", MultinomialNB(alpha=0.5)),
        ("Random Forest", RandomForestClassifier(n_estimators=120, class_weight="balanced", random_state=42)),
    ]

    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    results = []
    best_model = None
    best_preds = None
    best_f1 = -1.0

    for name, clf in classifiers:
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2))),
            ("clf", clf),
        ])
        start = time.perf_counter()
        preds = cross_val_predict(pipe, X, y, cv=cv)
        elapsed_ms = round((time.perf_counter() - start) * 1000, 1)

        acc = accuracy_score(y, preds)
        prec, rec, f1, _ = precision_recall_fscore_support(
            y, preds, average="macro", zero_division=0
        )
        row = {
            "model": name,
            "accuracy": round(acc * 100, 1),
            "precision": round(prec * 100, 1),
            "recall": round(rec * 100, 1),
            "f1": round(f1 * 100, 1),
            "runtime_ms": elapsed_ms,
        }
        results.append(row)
        if f1 > best_f1:
            best_f1 = f1
            best_model = name
            best_preds = preds

    cm = confusion_matrix(y, best_preds, labels=labels).tolist() if best_preds is not None else []
    results.sort(key=lambda r: r["f1"], reverse=True)

    return {
        "dataset_size": len(filtered),
        "num_classes": len(labels),
        "folds": folds,
        "models": results,
        "best_model": best_model,
        "labels": labels,
        "confusion_matrix": cm,
    }


def _match_concepts(question_text, expected_concepts):
    question_tokens = re.findall(r"[a-z0-9]+", question_text.lower())
    matched = []
    for concept in expected_concepts:
        concept_tokens = re.findall(r"[a-z0-9]+", concept.lower())
        if not concept_tokens:
            continue
        token_count = len(concept_tokens)
        if any(
            question_tokens[index:index + token_count] == concept_tokens
            for index in range(len(question_tokens) - token_count + 1)
        ):
            matched.append(concept)
    return matched


def _intra_list_diversity(questions):
    if len(questions) < 2:
        return 0.0
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    try:
        mat = vec.fit_transform(questions)
        sim = cosine_similarity(mat)
    except ValueError:
        return 0.0
    n = len(questions)
    pair_sims = [float(sim[i, j]) for i in range(n) for j in range(i + 1, n)]
    avg_sim = sum(pair_sims) / len(pair_sims) if pair_sims else 0.0
    return max(0.0, 1.0 - avg_sim)


def benchmark_ranking_methods(recommender, top_k=5):
    """
    Run an ablation study comparing TF-IDF Baseline, TF-IDF + MMR Diversity,
    and Semantic (SBERT/LSA) + MMR using Precision@K, Concept Recall@K,
    MRR, NDCG@K, and Intra-List Diversity.
    """
    strategies = [
        ("tfidf", "TF-IDF Baseline"),
        ("hybrid_mmr", "TF-IDF + MMR Diversity"),
        ("semantic", "Semantic (LSA/SBERT) + MMR"),
    ]

    summary = []
    for method_key, method_label in strategies:
        p_scores, r_scores, mrr_scores, ndcg_scores, ild_scores = [], [], [], [], []
        start = time.perf_counter()

        for case in RANKING_BENCHMARK_SUITE:
            recs = recommender.recommend(case["context"], method=method_key, top_k=top_k)
            questions = [item["question"] for item in recs]
            expected = case["expected_concepts"]

            # Relevance judgment per rank & unique concept coverage for Recall@K.
            rels = []
            covered_concepts = set()
            first_hit_rank = None

            for rank_idx, q in enumerate(questions, start=1):
                hits = _match_concepts(q, expected)
                is_rel = 1 if hits else 0
                rels.append(is_rel)
                covered_concepts.update(hits)
                if is_rel and first_hit_rank is None:
                    first_hit_rank = rank_idx

            precision_k = sum(rels) / max(1, top_k)
            recall_k = len(covered_concepts) / max(1, len(expected))
            mrr = (1.0 / first_hit_rank) if first_hit_rank else 0.0

            dcg = sum(rel / math.log2(rank + 1) for rank, rel in enumerate(rels, start=1))
            ideal_count = min(top_k, len(expected))
            idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_count + 1)) or 1.0
            ndcg = dcg / idcg

            ild = _intra_list_diversity(questions)

            p_scores.append(precision_k)
            r_scores.append(recall_k)
            mrr_scores.append(mrr)
            ndcg_scores.append(ndcg)
            ild_scores.append(ild)

        elapsed_ms = round((time.perf_counter() - start) * 1000, 1)
        n = len(RANKING_BENCHMARK_SUITE)
        summary.append({
            "key": method_key,
            "method": method_label,
            "precision_at_k": round((sum(p_scores) / n) * 100, 1),
            "recall_at_k": round((sum(r_scores) / n) * 100, 1),
            "mrr": round(sum(mrr_scores) / n, 3),
            "ndcg_at_k": round(sum(ndcg_scores) / n, 3),
            "diversity": round((sum(ild_scores) / n) * 100, 1),
            "runtime_ms": elapsed_ms,
        })

    return {
        "top_k": top_k,
        "num_passages": len(RANKING_BENCHMARK_SUITE),
        "strategies": summary,
    }
