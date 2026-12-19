import joblib
import pandas as pd
import numpy as np
import pytest


def test_performance_model_prediction():
    model = joblib.load("models/performance_model.joblib")
    preprocessor = joblib.load("models/performance_preprocessor.joblib")

    sample = pd.DataFrame([{
        "school": "GP",
        "sex": "F",
        "age": 17,
        "address": "U",
        "famsize": "GT3",
        "Pstatus": "A",
        "Medu": 4,
        "Fedu": 4,
        "Mjob": "teacher",
        "Fjob": "services",
        "reason": "course",
        "guardian": "mother",
        "traveltime": 2,
        "studytime": 2,
        "failures": 0,
        "schoolsup": "no",
        "famsup": "yes",
        "paid": "no",
        "activities": "yes",
        "nursery": "yes",
        "higher": "yes",
        "internet": "yes",
        "romantic": "no",
        "famrel": 4,
        "freetime": 3,
        "goout": 3,
        "Dalc": 1,
        "Walc": 1,
        "health": 3,
        "absences": 4
    }])

    processed = preprocessor.transform(sample)
    prediction = model.predict(processed)[0]

    assert 0 <= prediction <= 20


PERFORMANCE_COLUMNS = [
    "school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu",
    "Mjob", "Fjob", "reason", "guardian", "traveltime", "studytime", "failures",
    "schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet",
    "romantic", "famrel", "freetime", "goout", "Dalc", "Walc", "health",
    "absences",
]

PLACEMENT_COLUMNS = [
    "College_ID", "IQ", "Prev_Sem_Result", "CGPA", "Academic_Performance",
    "Internship_Experience", "Extra_Curricular_Score", "Communication_Skills",
    "Projects_Completed", "Placement",
]

PLACEMENT_INPUT_COLUMNS = [
    "IQ", "Prev_Sem_Result", "CGPA", "Academic_Performance",
    "Internship_Experience", "Extra_Curricular_Score", "Communication_Skills",
    "Projects_Completed",
]


def test_placement_model_prediction():
    model = joblib.load("models/placement_model.joblib")
    preprocessor = joblib.load("models/placement_preprocessor.joblib")

    sample = pd.DataFrame([{
        "IQ": 100,
        "Prev_Sem_Result": 70.0,
        "CGPA": 7.0,
        "Academic_Performance": 5,
        "Internship_Experience": "Yes",
        "Extra_Curricular_Score": 5,
        "Communication_Skills": 5,
        "Projects_Completed": 2,
    }])

    # Column order must match the preprocessor's expected input features.
    sample = sample[PLACEMENT_INPUT_COLUMNS]

    processed = preprocessor.transform(sample)
    prediction = model.predict(processed)[0]

    assert prediction in list(model.classes_)

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(processed)[0]
        assert np.all(np.isfinite(probabilities))
        assert np.all(probabilities >= 0.0)
        assert np.all(probabilities <= 1.0)
        # A full class-probability vector must sum to approximately 1.
        assert np.isclose(probabilities.sum(), 1.0, atol=1e-6)


def test_raw_datasets_load_and_integrity():
    performance_df = pd.read_csv("data/raw/student_performance.csv")
    performance_targets = pd.read_csv("data/raw/student_performance_targets.csv")
    placement_df = pd.read_csv("data/raw/placement_data.csv")

    # Datasets must be non-empty.
    assert not performance_df.empty
    assert not performance_targets.empty
    assert not placement_df.empty

    # Expected columns must be present in the expected order.
    assert list(performance_df.columns) == PERFORMANCE_COLUMNS
    assert list(performance_targets.columns) == ["G1", "G2", "G3"]
    assert list(placement_df.columns) == PLACEMENT_COLUMNS

    # Datasets currently expected to be complete must have no missing values.
    assert int(performance_df.isnull().sum().sum()) == 0
    assert int(performance_targets.isnull().sum().sum()) == 0
    assert int(placement_df.isnull().sum().sum()) == 0

    # Performance features and targets must align by row count before
    # their row-order-based combination.
    assert len(performance_df) == len(performance_targets)
    assert len(performance_df) > 0

def test_performance_data_alignment_limitation():
    # There is no shared student ID or key between the feature and target files,
    # so their rows can only be combined by position. This test documents that
    # limitation rather than claiming the alignment is correct.
    performance_df = pd.read_csv("data/raw/student_performance.csv")
    performance_targets = pd.read_csv("data/raw/student_performance_targets.csv")

    shared_columns = set(performance_df.columns) & set(performance_targets.columns)
    assert not shared_columns, (
        "Unexpected shared columns that could act as a join key: "
        f"{sorted(shared_columns)}"
    )

    # Row counts must still match for the position-based combination to be valid.
    assert len(performance_df) == len(performance_targets)


def test_placement_unknown_category_is_handled():
    """Preprocessor uses handle_unknown='ignore'; an unseen category must not crash."""
    model = joblib.load("models/placement_model.joblib")
    preprocessor = joblib.load("models/placement_preprocessor.joblib")

    sample = pd.DataFrame([{
        "IQ": 100,
        "Prev_Sem_Result": 70.0,
        "CGPA": 7.0,
        "Academic_Performance": 5,
        "Internship_Experience": "Maybe",  # unseen category
        "Extra_Curricular_Score": 5,
        "Communication_Skills": 5,
        "Projects_Completed": 2,
    }])[PLACEMENT_INPUT_COLUMNS]

    processed = preprocessor.transform(sample)
    prediction = model.predict(processed)[0]
    probabilities = model.predict_proba(processed)[0]

    assert prediction in list(model.classes_)
    assert np.all(np.isfinite(probabilities))
    assert np.all(probabilities >= 0.0) and np.all(probabilities <= 1.0)
    assert np.isclose(probabilities.sum(), 1.0, atol=1e-6)


def test_placement_missing_column_raises():
    """A missing required feature must raise rather than silently mispredict."""
    preprocessor = joblib.load("models/placement_preprocessor.joblib")

    incomplete = pd.DataFrame([{
        "Prev_Sem_Result": 70.0,
        "CGPA": 7.0,
        "Academic_Performance": 5,
        "Internship_Experience": "Yes",
        "Extra_Curricular_Score": 5,
        "Communication_Skills": 5,
        "Projects_Completed": 2,
    }])

    with pytest.raises(ValueError):
        preprocessor.transform(incomplete)


def test_performance_unknown_category_is_handled():
    """OneHotEncoder uses handle_unknown='ignore' for performance features too."""
    model = joblib.load("models/performance_model.joblib")
    preprocessor = joblib.load("models/performance_preprocessor.joblib")

    sample = pd.DataFrame([{
        "school": "GP",
        "sex": "F",
        "age": 17,
        "address": "U",
        "famsize": "GT3",
        "Pstatus": "T",
        "Medu": 4,
        "Fedu": 4,
        "Mjob": "unknown_job",  # unseen category
        "Fjob": "services",
        "reason": "course",
        "guardian": "mother",
        "traveltime": 2,
        "studytime": 2,
        "failures": 0,
        "schoolsup": "no",
        "famsup": "yes",
        "paid": "no",
        "activities": "yes",
        "nursery": "yes",
        "higher": "yes",
        "internet": "yes",
        "romantic": "no",
        "famrel": 4,
        "freetime": 3,
        "goout": 3,
        "Dalc": 1,
        "Walc": 1,
        "health": 3,
        "absences": 4,
    }])

    processed = preprocessor.transform(sample)
    prediction = model.predict(processed)[0]

    assert np.isfinite(prediction)
    assert 0 <= prediction <= 20
