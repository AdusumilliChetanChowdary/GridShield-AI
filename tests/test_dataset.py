from src.data_generator import generate_balanced_dataset


def test_generated_dataset_has_balanced_holdout(tmp_path):
    path = tmp_path / "commands.csv"
    df = generate_balanced_dataset(path, per_class=30, seed=7, holdout_fraction=0.2)
    assert {"development", "holdout"} == set(df["split"])
    overall = df["label"].value_counts().to_dict()
    assert overall == {"normal": 30, "invalid": 30, "malicious": 30}
    holdout = df[df["split"] == "holdout"]["label"].value_counts().to_dict()
    assert holdout == {"normal": 6, "invalid": 6, "malicious": 6}
