from ai.inference.review_policy import review_fields


def test_advisory_warning():
    assert review_fields({'phishing_flag': False, 'risk_score': 75}, 94, 60)['review_recommended'] is True


def test_no_warning_below_review_threshold():
    assert review_fields({'phishing_flag': False, 'risk_score': 30}, 94, 60)['review_recommended'] is False


def test_high_warning_not_overwritten():
    result = {'phishing_flag': True, 'risk_score': 99}
    assert review_fields(result, 94, 60)['review_recommended'] is False
    assert result['phishing_flag'] is True


def test_missing_policy_is_unknown():
    assert review_fields({'phishing_flag': False, 'risk_score': 50}, 94, None)['review_recommended'] is None
