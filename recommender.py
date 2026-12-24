import math
import re
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import Pipeline


class QuestionRecommender:
    """
    Context-driven NLP & ML next-question recommender and text analyzer.

    Capabilities:
    - Hybrid keyphrase extraction combining multi-sentence TF-IDF with TextRank
      word co-occurrence centrality.
    - Extractive summarization via TextRank sentence-graph PageRank.
    - Per-question supervised intent classification with confidence scores.
    - Three ranking modes:
      * 'hybrid_mmr': TF-IDF relevance + Maximal Marginal Relevance (MMR) diversity
      * 'tfidf': TF-IDF baseline ranking
      * 'semantic': Sentence-BERT embeddings (or LSA TruncatedSVD fallback) + MMR
    """

    STOP_PHRASES = {
        "this", "that", "these", "those", "there", "their", "they",
        "which", "while", "where", "when", "what", "with", "from",
        "have", "has", "had", "will", "would", "could", "should",
        "also", "such", "many", "much", "more", "most", "some",
        "using", "used", "use", "based", "various", "different",
        "following", "important", "main", "provide", "provides",
        "method", "methods", "approach", "approaches",
    }

    def __init__(self, csv_path=None):
        self.csv_path = csv_path
        self.intent_model = None
        self.has_classifier = False
        self._sbert_model = None
        self._sbert_attempted = False

        if csv_path:
            try:
                data = pd.read_csv(csv_path).fillna("")
                if {"intent", "question"}.issubset(data.columns) and data["intent"].nunique() > 1:
                    self.intent_model = Pipeline([
                        ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2))),
                        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
                    ])
                    self.intent_model.fit(data["question"].astype(str), data["intent"].astype(str))
                    self.has_classifier = True
            except Exception:
                self.has_classifier = False

    @staticmethod
    def clean_text(text):
        text = re.sub(r"http\S+|www\.\S+", " ", str(text).lower())
        text = re.sub(r"[^a-z0-9\s'.-]", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def split_sentences(text):
        """Lightweight sentence splitter that works without external tokenizers."""
        parts = re.split(r"(?<=[.!?])\s+|\n+", str(text))
        return [p.strip(" \t-•") for p in parts if len(p.split()) >= 5]

    @staticmethod
    def _pagerank(adj_matrix, damping=0.85, max_iter=30):
        """Run power-iteration PageRank on a non-negative square adjacency matrix."""
        n = adj_matrix.shape[0]
        if n == 0:
            return np.array([])
        if n == 1:
            return np.array([1.0])

        mat = adj_matrix.astype(float).copy()
        np.fill_diagonal(mat, 0.0)
        row_sums = mat.sum(axis=1, keepdims=True)
        # Handle dangling nodes with uniform jumps.
        transition = np.where(row_sums > 0, mat / np.where(row_sums > 0, row_sums, 1.0), 1.0 / n)

        scores = np.full(n, 1.0 / n, dtype=float)
        teleport = (1.0 - damping) / n
        for _ in range(max_iter):
            scores = teleport + damping * (transition.T @ scores)
        max_val = float(scores.max()) if scores.size else 1.0
        return scores / (max_val or 1.0)

    def _compute_textrank_word_scores(self, cleaned_text, window_size=4):
        """Compute TextRank centrality scores over a word co-occurrence graph."""
        tokens = [
            tok for tok in re.findall(r"\b[a-zA-Z][a-zA-Z0-9'-]{2,}\b", cleaned_text)
            if tok not in ENGLISH_STOP_WORDS and tok not in self.STOP_PHRASES
        ]
        if not tokens:
            return {}

        vocab = sorted(set(tokens))
        idx_map = {word: idx for idx, word in enumerate(vocab)}
        adj = np.zeros((len(vocab), len(vocab)), dtype=float)

        for i, word in enumerate(tokens):
            u = idx_map[word]
            end = min(len(tokens), i + window_size)
            for j in range(i + 1, end):
                v = idx_map[tokens[j]]
                if u != v:
                    adj[u, v] += 1.0
                    adj[v, u] += 1.0

        ranks = self._pagerank(adj)
        return {word: float(ranks[idx]) for word, idx in idx_map.items()}

    def extract_keyphrases(self, text, top_n=12):
        """
        Extract keyphrases by blending sentence-level TF-IDF with TextRank
        co-occurrence centrality.
        """
        cleaned = self.clean_text(text)
        if len(cleaned.split()) < 4:
            return []

        sentences = [self.clean_text(s) for s in self.split_sentences(text)]
        sentences = [s for s in sentences if len(s.split()) >= 3]
        corpus = sentences if len(sentences) >= 2 else [cleaned]

        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 3),
            max_features=300,
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9'-]+\b",
            sublinear_tf=True,
        )
        try:
            matrix = vectorizer.fit_transform(corpus)
        except ValueError:
            return []

        terms = vectorizer.get_feature_names_out()
        # Aggregate TF-IDF across sentences using max + mean to reward central concepts.
        arr = matrix.toarray()
        tfidf_scores = 0.6 * arr.mean(axis=0) + 0.4 * arr.max(axis=0)
        max_tfidf = float(tfidf_scores.max()) if tfidf_scores.size else 1.0
        tfidf_scores = tfidf_scores / (max_tfidf or 1.0)

        tr_scores = self._compute_textrank_word_scores(cleaned)

        scored_phrases = []
        for phrase, tfidf_val in zip(terms, tfidf_scores):
            phrase = phrase.strip()
            words = phrase.split()
            if len(words) == 1 and (len(words[0]) < 4 or words[0] in self.STOP_PHRASES):
                continue
            if any(word in self.STOP_PHRASES for word in words):
                continue

            tr_vals = [tr_scores.get(w, 0.0) for w in words]
            tr_val = sum(tr_vals) / len(tr_vals) if tr_vals else 0.0
            phrase_bonus = 1.08 if len(words) >= 2 else 1.0
            hybrid = (0.65 * float(tfidf_val) + 0.35 * tr_val) * phrase_bonus
            scored_phrases.append((phrase, float(hybrid)))

        scored_phrases.sort(key=lambda item: item[1], reverse=True)
        phrases, seen = [], set()
        for phrase, score in scored_phrases:
            if phrase not in seen:
                phrases.append((phrase, score))
                seen.add(phrase)
            if len(phrases) >= top_n:
                break
        return phrases

    def summarize_text(self, text, top_n=3):
        """Extract top representative sentences using TextRank sentence similarity."""
        sentences = self.split_sentences(text)
        if not sentences:
            return []
        if len(sentences) <= top_n:
            return [{"sentence": s, "centrality": 100.0} for s in sentences]

        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        try:
            matrix = vectorizer.fit_transform(sentences)
            sim = cosine_similarity(matrix)
        except ValueError:
            return [{"sentence": s, "centrality": 100.0} for s in sentences[:top_n]]

        ranks = self._pagerank(sim)
        ranked_indices = sorted(range(len(sentences)), key=lambda i: ranks[i], reverse=True)[:top_n]
        ordered_indices = sorted(ranked_indices)
        return [
            {"sentence": sentences[i], "centrality": round(float(ranks[i]) * 100, 1)}
            for i in ordered_indices
        ]

    def analyze_readability(self, text):
        """Compute lexical diversity and sentence-length readability telemetry."""
        tokens = re.findall(r"\b[a-zA-Z0-9'-]+\b", str(text).lower())
        sentences = self.split_sentences(text)
        total_words = len(tokens)
        unique_words = len(set(tokens))
        lexical_diversity = round((unique_words / total_words) * 100, 1) if total_words else 0.0
        sentence_count = max(1, len(sentences)) if total_words else 0
        avg_sentence_len = round(total_words / sentence_count, 1) if sentence_count else 0.0
        reading_time_sec = max(1, math.ceil((total_words / 200.0) * 60)) if total_words else 0
        return {
            "unique_words": unique_words,
            "lexical_diversity": lexical_diversity,
            "avg_sentence_length": avg_sentence_len,
            "reading_time_sec": reading_time_sec,
        }

    def predict_intent(self, text):
        """Predict intent label and confidence percentage for a text or question."""
        if not self.has_classifier or self.intent_model is None:
            return "context-derived", 0.0
        try:
            label = str(self.intent_model.predict([str(text)])[0])
            probs = self.intent_model.predict_proba([str(text)])[0]
            confidence = round(float(probs.max()) * 100, 1)
            return label, confidence
        except Exception:
            return "context-derived", 0.0

    def _get_sbert_model(self):
        """Lazily load Sentence-BERT only when requested and installed."""
        if not self._sbert_attempted:
            self._sbert_attempted = True
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore
                self._sbert_model = SentenceTransformer("all-MiniLM-L6-v2")
            except Exception:
                self._sbert_model = None
        return self._sbert_model

    def generate_candidates(self, text):
        sentences = self.split_sentences(text)
        phrases = self.extract_keyphrases(text)
        candidates = []

        for phrase, importance in phrases:
            candidates.extend([
                (f"What is {phrase}, and how does it relate to the topic?", importance, "Definition"),
                (f"How does {phrase} work?", importance * 0.96, "Mechanism"),
                (f"Why is {phrase} important in this context?", importance * 0.93, "Reasoning"),
                (f"What are the main applications or examples of {phrase}?", importance * 0.88, "Application"),
            ])

        for sentence in sentences[:8]:
            short_sentence = sentence.strip()
            if len(short_sentence) > 220:
                short_sentence = short_sentence[:217].rsplit(" ", 1)[0] + "..."
            candidates.append((
                f"Can you explain this point in more detail: “{short_sentence}”?",
                0.55,
                "Context clarification",
            ))

        # Ensure enough diverse candidates are available for Top-8 / Top-10 requests.
        if len(candidates) < 10 and phrases:
            extra_templates = [
                ("What are the key assumptions or limitations of {phrase}?", 0.82, "Evaluation"),
                ("How can {phrase} be evaluated or measured in practice?", 0.78, "Evaluation"),
                ("What challenges arise when implementing {phrase}?", 0.74, "Mechanism"),
            ]
            for phrase, importance in phrases:
                for template, factor, kind in extra_templates:
                    candidates.append((template.format(phrase=phrase), importance * factor, kind))
                    if len(candidates) >= 12:
                        break
                if len(candidates) >= 12:
                    break

        unique, seen = [], set()
        for question, importance, kind in candidates:
            key = question.lower()
            if key not in seen:
                unique.append((question, importance, kind))
                seen.add(key)
        return unique

    @staticmethod
    def _mmr_rerank(relevance_scores, candidate_sim_matrix, top_k, lambda_param=0.72):
        """
        Maximal Marginal Relevance (MMR) selection balancing relevance against
        redundancy among already-selected questions.
        """
        n = len(relevance_scores)
        if n == 0:
            return []
        selected = []
        remaining = list(range(n))

        while remaining and len(selected) < top_k:
            if not selected:
                best_idx = max(remaining, key=lambda idx: relevance_scores[idx])
            else:
                best_idx = max(
                    remaining,
                    key=lambda idx: (
                        lambda_param * relevance_scores[idx]
                        - (1.0 - lambda_param) * max(float(candidate_sim_matrix[idx, s]) for s in selected)
                    ),
                )
            selected.append(best_idx)
            remaining.remove(best_idx)
        return selected

    def _compute_semantic_similarities(self, context, sentences, questions):
        """
        Compute semantic similarity using Sentence-BERT if available, otherwise
        project TF-IDF vectors into a latent semantic subspace via TruncatedSVD (LSA).
        """
        sbert = self._get_sbert_model()
        if sbert is not None:
            try:
                ctx_emb = sbert.encode([context], normalize_embeddings=True)
                q_embs = sbert.encode(questions, normalize_embeddings=True)
                sims = cosine_similarity(q_embs, ctx_emb).ravel()
                q_sim_matrix = cosine_similarity(q_embs)
                return sims, q_sim_matrix, "Sentence-BERT + MMR semantic ranking"
            except Exception:
                pass

        corpus = [context] + sentences + questions
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        matrix = vectorizer.fit_transform(corpus)
        n_samples, n_features = matrix.shape
        n_components = min(24, max(2, n_samples - 1), max(2, n_features - 1))

        if n_components >= 2:
            svd = TruncatedSVD(n_components=n_components, random_state=42)
            latent = svd.fit_transform(matrix)
            ctx_vec = latent[0:1]
            q_start = 1 + len(sentences)
            q_vecs = latent[q_start:]
            sims = np.clip(cosine_similarity(q_vecs, ctx_vec).ravel(), 0.0, 1.0)
            q_sim_matrix = np.clip(cosine_similarity(q_vecs), 0.0, 1.0)
            return sims, q_sim_matrix, "LSA (TruncatedSVD) + MMR semantic ranking"

        ctx_vec = matrix[0:1]
        q_start = 1 + len(sentences)
        q_vecs = matrix[q_start:]
        return (
            cosine_similarity(q_vecs, ctx_vec).ravel(),
            cosine_similarity(q_vecs),
            "TF-IDF + MMR hybrid ranking",
        )

    def recommend(self, context, method="hybrid_mmr", top_k=5):
        context = str(context).strip()
        if len(context.split()) < 5:
            return []

        candidates = self.generate_candidates(context)
        if not candidates:
            return []

        questions = [item[0] for item in candidates]
        sentences = self.split_sentences(context)

        if method == "semantic":
            try:
                similarities, q_sim_matrix, score_type = self._compute_semantic_similarities(
                    context, sentences, questions
                )
            except ValueError:
                n = len(candidates)
                similarities = np.zeros(n)
                q_sim_matrix = np.eye(n)
                score_type = "Semantic fallback ranking"
        else:
            corpus = [context] + sentences + questions
            vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
            try:
                matrix = vectorizer.fit_transform(corpus)
                context_vector = matrix[0:1]
                question_start = 1 + len(sentences)
                question_matrix = matrix[question_start:]
                similarities = cosine_similarity(question_matrix, context_vector).ravel()
                q_sim_matrix = cosine_similarity(question_matrix)
            except ValueError:
                n = len(candidates)
                similarities = np.zeros(n)
                q_sim_matrix = np.eye(n)
            score_type = (
                "TF-IDF + MMR diversity ranking"
                if method == "hybrid_mmr"
                else "TF-IDF baseline ranking"
            )

        max_importance = max((x[1] for x in candidates), default=1.0) or 1.0
        relevance_scores = []
        for i, (_question, importance, _kind) in enumerate(candidates):
            importance_score = importance / max_importance
            similarity_score = float(similarities[i]) if i < len(similarities) else 0.0
            relevance = 0.65 * importance_score + 0.35 * similarity_score
            relevance_scores.append(relevance)

        if method in {"hybrid_mmr", "semantic"}:
            selected_indices = self._mmr_rerank(
                relevance_scores, q_sim_matrix, top_k=top_k, lambda_param=0.72
            )
        else:
            selected_indices = sorted(
                range(len(candidates)), key=lambda i: relevance_scores[i], reverse=True
            )[:top_k]

        results = []
        for idx in selected_indices:
            question, _importance, kind = candidates[idx]
            intent_label, intent_conf = self.predict_intent(question)
            results.append({
                "question": question,
                "topic": kind,
                "intent": intent_label,
                "intent_confidence": intent_conf,
                "score": round(relevance_scores[idx] * 100, 2),
                "score_type": score_type,
            })

        return results
