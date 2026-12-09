import pandas as pd
import pytest

from clinical_trials.risk import features


def test_allowed_and_leaky_disjoint():
    assert not set(features.ALLOWED) & set(features.LEAKY)
    assert {"overall_status", "why_stopped", "enrollment_count"} <= set(features.LEAKY)


def test_model_frame_rejects_leaky_column():
    df = pd.DataFrame({c: [1] for c in features.ALLOWED})
    assert list(features.model_frame(df.assign(target=0)).columns)[-1] == "target"
    with pytest.raises(ValueError):
        features.model_frame(df.assign(enrollment_count=10))


def test_split_by_time_no_overlap():
    df = pd.DataFrame({"start_year": range(2005, 2021)})
    train, test = features.split_by_time(df)
    assert train.start_year.min() == 2008 and train.start_year.max() == 2014
    assert test.start_year.min() == 2015 and test.start_year.max() == 2018
    assert not set(train.index) & set(test.index)
    assert len(train) + len(test) == 11
