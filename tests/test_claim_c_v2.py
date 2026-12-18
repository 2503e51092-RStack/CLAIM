import numpy as np
import pytest

from sims.claim_c_v2 import (
    balance_check,
    marginal_sensitivity_lower_scores,
    nc_check,
    run_claim_c_gate_v2,
)


def _gate_args():
    X = np.zeros((8, 1))
    T = np.array([0, 1] * 4)
    Y = np.zeros(8)
    return X, T, Y, X, T, Y, X, T, Y


def test_observational_mode_requires_negative_control_and_gamma():
    args = _gate_args()

    missing_nc = run_claim_c_gate_v2(*args, mode="observational", gamma=1.5)
    missing_gamma = run_claim_c_gate_v2(
        *args, mode="observational", gamma=None, Y_nc=np.zeros(8)
    )

    assert missing_nc["decision"].startswith("ABSTAIN (observational mode requires a negative-control")
    assert missing_gamma["decision"].startswith("ABSTAIN (observational mode requires a pre-registered gamma)")


@pytest.mark.parametrize("gamma", [0.9, np.nan, np.inf, -np.inf])
def test_gamma_must_be_finite_and_at_least_one(gamma):
    with pytest.raises(ValueError, match="gamma must be finite and >= 1"):
        run_claim_c_gate_v2(*_gate_args(), gamma=gamma)


def test_balance_check_detects_perfect_observed_imbalance():
    T = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    X = T.reshape(-1, 1)

    passed, p_value = balance_check(T, X, p_thresh=0.001)

    assert not passed
    assert p_value < 0.001


def test_negative_control_with_perfect_fit_fails_when_effect_is_nonzero():
    T = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    X = np.zeros((8, 1))
    Y_nc = T.astype(float)

    passed, estimate, z_score = nc_check(T, Y_nc, X, z_crit=2.58)

    assert not passed
    assert estimate == pytest.approx(1.0)
    assert z_score > 2.58


def test_negative_control_with_no_residual_degrees_of_freedom_abstains():
    T = np.array([0, 1])
    X = np.zeros((2, 0))
    Y_nc = np.zeros(2)

    passed, _, z_score = nc_check(T, Y_nc, X, z_crit=2.58)

    assert not passed
    assert np.isinf(z_score)


def test_msm_lower_score_matches_aipw_at_gamma_one():
    T = np.array([1, 0, 1, 0])
    Y = np.array([0.8, 0.2, 0.3, 0.9])
    e_hat = np.array([0.4, 0.4, 0.6, 0.6])
    mu1 = np.array([0.6, 0.6, 0.5, 0.5])
    mu0 = np.array([0.3, 0.3, 0.4, 0.4])

    scores, score_range = marginal_sensitivity_lower_scores(T, Y, e_hat, mu1, mu0, gamma=1.0)
    expected = mu1 - mu0 + T * (Y - mu1) / e_hat - (1 - T) * (Y - mu0) / (1 - e_hat)

    np.testing.assert_allclose(scores, expected)
    assert score_range > 0


def test_msm_worst_case_scores_are_no_greater_than_nominal_scores():
    T = np.array([1, 0, 1, 0])
    Y = np.array([0.8, 0.2, 0.3, 0.9])
    e_hat = np.array([0.4, 0.4, 0.6, 0.6])
    mu1 = np.array([0.6, 0.6, 0.5, 0.5])
    mu0 = np.array([0.3, 0.3, 0.4, 0.4])

    nominal, _ = marginal_sensitivity_lower_scores(T, Y, e_hat, mu1, mu0, gamma=1.0)
    robust, _ = marginal_sensitivity_lower_scores(T, Y, e_hat, mu1, mu0, gamma=1.5)

    assert np.all(robust <= nominal)


def test_observational_gate_uses_msm_decision_and_lcb():
    args = _gate_args()
    result = run_claim_c_gate_v2(
        *args, mode="observational", gamma=1.0, Y_nc=np.zeros(8)
    )

    assert result["decision"] == result["decision_msm"]
    assert result["lcb_gamma"] == result["lcb_gamma_msm"]
    assert result["sensitivity_method"] == "marginal_sensitivity_model_outer_bound"
    assert not result["gamma_is_heuristic"]
