import pytest

from ai.inference.text_runtime import (
    TextRuntime,
    prepare_text,
)


@pytest.mark.parametrize("kind", ["email", "sms"])
def test_text_normalization(kind):
    assert prepare_text(
        "Hello   world\n", kind
    ) == "Hello world"


@pytest.mark.parametrize(
    "kind,limit",
    [("email", 4000), ("sms", 2000)],
)
def test_long_text_processing(kind, limit):
    result = prepare_text("x" * 50000, kind)

    assert len(result) <= limit + 1


def test_invalid_analysis_type():
    with pytest.raises(ValueError):
        TextRuntime("invalid")


@pytest.fixture(scope="module", params=["email", "sms"])
def runtime(request):
    return TextRuntime(request.param)


def test_prediction_range(runtime):
    result = runtime.analyze(
        "Please attend the meeting tomorrow."
    )

    assert 0 <= result["risk_score"] <= 100


def test_prediction_structure(runtime):
    result = runtime.analyze(
        "Verify your account immediately."
    )

    assert isinstance(result["phishing_flag"], bool)
    assert result["model_version"] == 1
    assert "notice" in result


def test_reject_empty_input(runtime):
    with pytest.raises(ValueError):
        runtime.analyze("   ")


def test_reject_invalid_input(runtime):
    with pytest.raises(ValueError):
        runtime.analyze(None)


def test_reject_excessive_input(runtime):
    with pytest.raises(ValueError):
        runtime.analyze("x" * 50000)
