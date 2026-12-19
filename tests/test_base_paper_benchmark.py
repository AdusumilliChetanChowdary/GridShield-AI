import pandas as pd

from src.evaluation import BASE_PAPER_METRICS, _paper_compatible_binary_metrics


def test_base_paper_values_and_derived_f1():
    assert BASE_PAPER_METRICS["case1"]["accuracy"] == 0.9866
    assert BASE_PAPER_METRICS["case1"]["precision"] == 0.9985
    assert BASE_PAPER_METRICS["case1"]["recall"] == 0.9818
    assert BASE_PAPER_METRICS["case1"]["fpr"] == 0.0032
    assert BASE_PAPER_METRICS["case1"]["fnr"] == 0.0182
    assert round(BASE_PAPER_METRICS["case1"]["f1"], 6) == 0.990080

    assert BASE_PAPER_METRICS["case2"]["accuracy"] == 0.9773
    assert BASE_PAPER_METRICS["case2"]["precision"] == 0.9915
    assert BASE_PAPER_METRICS["case2"]["recall"] == 0.9750
    assert BASE_PAPER_METRICS["case2"]["fpr"] == 0.0177
    assert BASE_PAPER_METRICS["case2"]["fnr"] == 0.0250
    assert round(BASE_PAPER_METRICS["case2"]["f1"], 6) == 0.983181


def test_paper_compatible_binary_metrics_treat_normal_as_positive():
    frame = pd.DataFrame(
        {
            "true_label": ["normal", "normal", "invalid", "malicious"],
            "predicted_label": ["normal", "invalid", "normal", "malicious"],
        }
    )
    metrics = _paper_compatible_binary_metrics(frame)
    assert metrics["tp"] == 1
    assert metrics["fn"] == 1
    assert metrics["fp"] == 1
    assert metrics["tn"] == 1
    assert metrics["accuracy"] == 0.5
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["fpr"] == 0.5
    assert metrics["fnr"] == 0.5
