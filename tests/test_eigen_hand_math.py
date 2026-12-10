import numpy as np
import pytest

from src.eigen_uncertainty import EigenDiagnostics as ED


def test_evaluate_eigen_uncertainty_populates_diagnostics():
    X_hist = np.array([[2.0, 2.0], [-2.0, -2.0], [1.0, -1.0], [-1.0, 1.0]]) #Past observations
    """"Given the historical patterns in X_hist,
        how unusual or risky is this new observation? X new
    """
    x_new = np.array([2.0, 0.5])
    y_ref = np.array([1.0, 0.0, 1.0, 0.0])

    diagnostics = ED.evaluate_eigen_uncertainty(
        X_hist,
        x_new,
        y_ref,
        alpha=0.2,
        eigen_floor=1e-8,
        beta_energy=0.5,
        beta_cond=0.15,
        u_min=1.0,
        u_max=3.0,
    )

    print("Eigen uncertainty diagnostics: \n Results:")
    print(f"  Eigenvalues: {diagnostics.eigenvalues}")
    print(f"  Eigenvectors:\n{diagnostics.eigenvectors}")
    print(f"  Variance explained: {diagnostics.variance_explained}")
    print(f"  Condition number: {diagnostics.condition_number}")
    print(f"  Eigen energy: {diagnostics.eigen_energy}")
    print(f"  Subspace residual norm: {diagnostics.subspace_residual_norm}")
    print(f"  Uncertainty multiplier: {diagnostics.uncertainty_u}")

    assert np.allclose( diagnostics.eigenvalues, [74.0 / 15.0, 26.0 / 15.0]
                       ), "Eigenvalues should match the hand-calculated values."

    sigma = ED.compute_shrunk_covariance(X_hist, alpha=0.2)

    assert np.allclose(sigma @ diagnostics.eigenvectors, diagnostics.eigenvectors * diagnostics.eigenvalues,
                       ), "Each eigenvector should map to its eigenvalue under the covariance matrix."

    assert np.allclose(diagnostics.variance_explained, [0.74, 0.26]
                       ), "Variance explained should match the expected proportions."

    assert diagnostics.condition_number == pytest.approx(37.0 / 13.0
                                                         ), "Condition number should match the hand-calculated value."

    assert diagnostics.eigen_energy == pytest.approx(4935.0 / 3848.0
                                                     ), "Eigen energy should match the hand-calculated value."

    assert diagnostics.subspace_residual_norm == pytest.approx(1.0
                                                               ), "Subspace residual norm should be 1.0 for this reference."

    assert diagnostics.uncertainty_u == pytest.approx(
        1.0
        + 0.5 * ((4935.0 / 3848.0) / 2)
        + 0.15 * np.log(37.0 / 13.0),
    ), "Uncertainty multiplier should match the hand-calculated value."


def test_evaluate_eigen_uncertainty_handles_missing_reference_and_invalid_features(
    capfd,
):
    X_hist = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 1.0], [2.0, 1.0]])

    diagnostics = ED.evaluate_eigen_uncertainty(
        X_hist,
        np.array([2.0, 0.5]),
        None,
    )

    assert np.isnan(
        diagnostics.subspace_residual_norm
    ), "Residual norm should be NaN when no reference values are provided."
    clamped = ED.evaluate_eigen_uncertainty(
        X_hist,
        np.array([2.0, 0.5]),
        None,
        beta_energy=100.0,
        u_max=1.5,
    )
    print(f"Clamped uncertainty multiplier: {clamped.uncertainty_u}")
    assert clamped.uncertainty_u == pytest.approx(
        1.5
    ), "Uncertainty multiplier should not exceed the configured maximum."

    invalid = ED.evaluate_eigen_uncertainty(X_hist, np.array([1.0]), None)
    assert invalid is None
    assert "x_new must be a 1D array with exactly 2 values" in capfd.readouterr().out

    invalid_reference = ED.evaluate_eigen_uncertainty(
        X_hist,
        np.array([2.0, 0.5]),
        np.array([1.0]),
    )
    assert invalid_reference is None
    assert "y_ref must be a 1D array" in capfd.readouterr().out

print("hello world") #test if code runs and print output

""" assert condition, message in quotes"""
