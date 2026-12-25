import numpy as np
import pandas as pd
import pytest

from icu_mortality.data import (LATER_COLUMNS, OUTCOME_COLUMNS, TARGET, VALID_RANGES,
                                features, load)
from icu_mortality.experiment import evaluate, leakage_check
from icu_mortality.models import MODELS


@pytest.fixture
def synthetic(tmp_path):
    """Made-up patients in the dataset's format. Contains no real data."""
    rng = np.random.default_rng(0)
    n = 200
    died = (np.arange(n) % 5 == 0).astype(int)
    frame = pd.DataFrame({c: rng.uniform(low, high, n) for c, (low, high) in VALID_RANGES.items()})
    frame["age"] = 50 + 15 * died + rng.normal(0, 10, n)
    frame["service_unit"], frame["day_icu_intime"] = "MICU", "Monday"
    frame[TARGET] = frame["hosp_exp_flg"] = frame["day_28_flg"] = died
    frame["censor_flg"] = 1 - died
    frame["mort_day_censored"] = np.where(died, 3.0, 731.0)
    for column in LATER_COLUMNS:
        frame[column] = rng.integers(0, 2, n)
    frame.loc[0, "sodium_first"] = 0
    path = tmp_path / "patients.csv"
    frame.to_csv(path, index=False)
    return load(path)


def test_first_day_features_hide_the_outcome(synthetic):
    columns = set(features(synthetic, "first_day"))
    assert not columns & {TARGET, *OUTCOME_COLUMNS, *LATER_COLUMNS}
    assert "age" in columns


def test_zero_filled_values_become_missing(synthetic):
    assert np.isnan(synthetic.loc[0, "sodium_first"])


def test_unknown_feature_set_is_rejected(synthetic):
    with pytest.raises(ValueError):
        features(synthetic, "everything")


def test_outcome_columns_make_the_task_trivial(synthetic):
    assert (leakage_check(synthetic)["died in ICU"] == 1).all()
    simple = {"Logistic regression": MODELS["Logistic regression"]}
    scores = evaluate(synthetic, units=("MICU",), repeats=1, models=simple)
    means = scores.groupby("features")["auroc"].mean()
    assert means["dissertation"] > 0.99
    assert means["first_day"] < means["dissertation"]
