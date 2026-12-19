from src.config import PAPER_BENCHMARK_PATH
from src.data_generator import DEVELOPMENT_PARAPHRASES, HOLDOUT_PARAPHRASES
from src.evaluation import evaluate_paper_aligned_benchmark
from src.minilm_service import domain_intent_hint
from src.paper_benchmark_generator import BENCHMARK_COMMANDS, generate_paper_aligned_benchmark
from src.rules import GridState, evaluate_intent


def test_domain_constraints_resolve_all_declared_paraphrases():
    for bank in (DEVELOPMENT_PARAPHRASES, HOLDOUT_PARAPHRASES, BENCHMARK_COMMANDS):
        for expected, phrases in bank.items():
            for phrase in phrases:
                got, score, _ = domain_intent_hint(phrase)
                assert got == expected, phrase
                assert score >= 0.95


def test_paper_aligned_benchmark_counts_and_independent_labels(tmp_path):
    path = tmp_path / "paper_benchmark.csv"
    df = generate_paper_aligned_benchmark(path, normal_per_case=1320, abnormal_per_case=620, seed=2025)
    assert len(df) == 3880
    for case in ["case1", "case2"]:
        sub = df[df["case"] == case]
        assert len(sub) == 1940
        assert (sub["binary_label"] == "normal").sum() == 1320
        assert (sub["binary_label"] == "abnormal").sum() == 620
        assert set(sub["label_source"]) == {"independent_scenario_specification"}

    # The benchmark labels are authored in the independent scenario generator,
    # but should remain consistent with the production physical-logic rules.
    for _, row in df.iterrows():
        state = GridState.from_dict(row.to_dict())
        assert evaluate_intent(str(row["intent"]), state).label == row["label"]


def test_fallback_can_measure_benchmark_but_is_not_certified_minilm(tmp_path):
    path = tmp_path / "paper_benchmark.csv"
    generate_paper_aligned_benchmark(path, normal_per_case=30, abnormal_per_case=20, seed=3)
    summary, details = evaluate_paper_aligned_benchmark(path)
    # In the test container sentence-transformers may be absent; the evaluation
    # can still execute, but it must not claim the MiniLM benchmark was passed.
    if not summary["minilm_active"]:
        assert summary["all_metrics_surpassed"] is False
    assert len(details) == 100
