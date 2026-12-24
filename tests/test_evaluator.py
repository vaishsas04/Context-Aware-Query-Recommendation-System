from unittest.mock import patch

from evaluator import _match_concepts, benchmark_ranking_methods


def test_match_concepts_uses_whole_tokens_and_normalizes_punctuation():
    matches = _match_concepts(
        "Prim's algorithm uses TF IDF and a union find structure.",
        ["prim", "primary", "tf-idf", "union-find"],
    )

    assert matches == ["prim", "tf-idf", "union-find"]


def test_precision_at_k_uses_requested_k_when_fewer_results_are_returned():
    class OneResultRecommender:
        def recommend(self, context, method, top_k):
            return [{"question": "What is the target concept?"}]

    suite = [{
        "domain": "Test",
        "context": "A test context with enough words to generate a result.",
        "expected_concepts": ["target concept"],
    }]
    with patch("evaluator.RANKING_BENCHMARK_SUITE", suite):
        report = benchmark_ranking_methods(OneResultRecommender(), top_k=5)

    assert all(row["precision_at_k"] == 20.0 for row in report["strategies"])
