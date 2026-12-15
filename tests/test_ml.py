# AI-assisted (ChatGPT): review, understand and verify this code before submission.
import pandas as pd
import pytest
import ml_utils
import prep
import tickets
import train

@pytest.fixture(scope="module")
def customers():
    return prep.clean_customers(prep.load_raw("data/customers.csv"))

def test_clean_customers_row_count(customers):
    assert len(customers) == 600

def test_threshold_equal_counts_as_churn():
    assert ml_utils.apply_threshold([0.5]) == [1]

def test_clean_text():
    assert tickets.clean_text("Net NOT working!!") == "net not working"

def test_baseline_model(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    model = train.DummyClassifier(strategy="most_frequent")
    pipe = train.build_pipeline(model).fit(X_train, y_train)
    assert train.evaluate(pipe, X_test, y_test)["accuracy"] == 0.733

def test_load_raw_keeps_text():
    raw = prep.load_raw("data/customers.csv")
    assert all(pd.api.types.is_string_dtype(dt) for dt in raw.dtypes)


def test_clean_input_unchanged():
    raw = prep.load_raw("data/customers.csv")
    original = raw.copy(deep=True)
    prep.clean_customers(raw)
    pd.testing.assert_frame_equal(raw, original)

def test_clean_types(customers):
    assert customers["tenure_months"].dtype.kind in "iu"
    assert customers["avg_speed_mbps"].dtype.kind == "f"

def test_churn_rate_sorted(customers):
    rates = prep.churn_rate_by(customers, "payment_mode")
    assert list(rates.index) == sorted(rates.index)
    assert rates["AutoPay"] == 15.9

def test_split_sizes(customers):
    a, b, c, d = train.split_data(customers)
    assert len(a) == 450 and len(b) == 150

def test_pipeline_predicts(customers):
    a, b, c, d = train.split_data(customers)
    pipe = train.build_pipeline(train.LogisticRegression(max_iter=1000)).fit(a, c)
    assert len(pipe.predict(b)) == 150

def test_evaluate_keys(customers):
    a, b, c, d = train.split_data(customers)
    pipe = train.build_pipeline(train.DummyClassifier()).fit(a, c)
    assert set(train.evaluate(pipe, b, d)) == {"accuracy", "precision", "recall", "f1", "confusion"}

def test_group_report():
    report = train.group_report([1,0,0,1,1], [1,1,0,0,1], ["B","A","A","B","B"])
    assert list(report.index) == ["A", "B"]
    assert report.loc["A", "recall"] == 0.0

def test_ticket_model_metrics():
    df = pd.read_csv("data/tickets.csv")
    model, metrics, xt, yt = tickets.train_and_evaluate(df)
    assert len(xt) == 60
    assert metrics["accuracy"] == 0.967

def test_top_words():
    df = pd.read_csv("data/tickets.csv")
    model, *_ = tickets.train_and_evaluate(df)
    assert tickets.top_words(model, "billing")[0] == "bill"

def test_predict_ticket_confidence():
    df = pd.read_csv("data/tickets.csv")
    model = tickets.build_text_model().fit(df.text, df.category)
    assert tickets.predict_ticket(model, "hello")[0] == "needs_human"

def test_encode_labels_normalizes():
    assert ml_utils.encode_labels(["Yes", " no ", "YES", "No"]) == [1,0,1,0]

def test_encode_labels_invalid_raises():
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["maybe"])

def test_confusion_counts():
    assert ml_utils.confusion_counts([1,0,1,1,0,0,1,0], [1,0,0,1,1,0,0,0]) == (3,1,2,2)

def test_precision_recall_zero_division():
    assert ml_utils.precision_recall([1,1,0], [0,0,0]) == (0.0, 0.0)

def test_f1_harmonic_mean():
    assert ml_utils.f1(1.0, 0.5) == 0.667
    assert ml_utils.f1(0, 0) == 0.0

def test_threshold_custom():
    assert ml_utils.apply_threshold([0.3, 0.29], 0.3) == [1, 0]

def test_prep_main_creates_outputs(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    import shutil, os
    shutil.copytree(os.path.join(os.path.dirname(__file__), "..", "data"), "data")
    assert prep.main([]) == 0
    assert (tmp_path / "out" / "customers_clean.csv").exists()
    assert (tmp_path / "out" / "eda.png").exists()
    assert "Clean rows: 600" in capsys.readouterr().out

def test_ticket_main_usage(monkeypatch, capsys):
    assert tickets.main([]) == 1
    assert "Usage:" in capsys.readouterr().err
