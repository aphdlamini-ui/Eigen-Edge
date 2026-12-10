from dataclasses import dataclass
from pyclbr import Class
from statistics import covariance
from typing import Optional
import numpy as np

@dataclass(frozen=True)
class EigenDiagnostics:
    # Immutable diagnostics class for Eigen settings

    eigenvalues: Optional[np.ndarray] = None
    eigenvectors: Optional[np.ndarray] = None
    variance_explained: Optional[np.ndarray] = None
    condition_number: Optional[float] = None # c 
    eigen_energy: Optional[float] = None # eigen uncertainty energy
    subspace_residual_norm: Optional[float] = None #orthogonal residual norm
    uncertainty_u: Optional[float] = None # eigen uncertainty in the subspace

    
    @staticmethod
    def compute_shrunk_covariance(X_hist: np.ndarray, alpha: float) -> np.ndarray:

        """Compute the shrunk covariance matrix using Ledoit-Wolf shrinkage.
        Parameters:
        X_hist (np.ndarray): Historical data matrix (observations x features).
        alpha (float): Shrinkage parameter (0 <= alpha <= 1).
        Returns: np.ndarray: Shrunk covariance matrix.
        """

        sample_cov = np.cov(X_hist, rowvar=False) # Compute the sample covariance matrix
        avg_var = np.mean(np.diag(sample_cov)) # # Compute the mean of the diagonal elements (average variance)
        shrinkage_target = avg_var * np.eye(sample_cov.shape[0]) # Create the shrinkage target (scaled identity matrix)
        shrunk_cov = (1 - alpha) * sample_cov + alpha * shrinkage_target # Compute the shrunk covariance matrix
        return shrunk_cov

    @staticmethod
    def eigen_decompose_covariance(sigma, eigen_floor):
        """Decompose a symmetric covariance matrix into descending eigenmodes."""
        """Break down a data relationship table into its main patterns, ordered from strongest to weakest."""
        eigenvalues, eigenvectors = np.linalg.eigh(sigma)
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = np.maximum(eigenvalues[order], eigen_floor)
        eigenvectors = eigenvectors[:, order]

        variance_explained = eigenvalues / np.sum(eigenvalues)
        condition_number = float(eigenvalues[0] / eigenvalues[-1])

        return eigenvalues, eigenvectors, variance_explained, condition_number

    @staticmethod
    def subspace_orthogonal_residual(X_bar, y_ref) -> Optional[float]:
        if y_ref is None:
            return float("nan")
        y_ref = np.asarray(y_ref)
        if y_ref.ndim != 1 or y_ref.shape[0] != X_bar.shape[0]:
            print("y_ref must be a 1D array with one value per row of X_bar")
            return None

        beta_hat, _, _, _ = np.linalg.lstsq(X_bar, y_ref, rcond=None)
        y_proj = X_bar @ beta_hat
        residual = y_ref - y_proj
        return float(np.linalg.norm(residual, ord=2))

    @staticmethod
    def evaluate_eigen_uncertainty(
        X_hist: np.ndarray,
        x_new: np.ndarray,
        y_ref: Optional[np.ndarray] = None,
        alpha: float = 0.20,
        eigen_floor: float = 1e-8,
        beta_energy: float = 0.50,
        beta_cond: float = 0.15,
        u_min: float = 1.0,
        u_max: float = 3.0,
    ) -> Optional["EigenDiagnostics"]:
        try:
            X_hist = np.asarray(X_hist, dtype=float)
            x_new = np.asarray(x_new, dtype=float)
        except (TypeError, ValueError):
            print("X_hist and x_new must contain valid numeric data")
            return None

        if X_hist.ndim != 2:
            print("X_hist must be a 2D array of historical features")
            return None
        if x_new.ndim != 1 or x_new.shape[0] != X_hist.shape[1]:
            print(
                "x_new must be a 1D array with exactly "
                f"{X_hist.shape[1]} values (one per X_hist feature); "
                f"got shape {x_new.shape}"
            )
            return None

        X_mean = np.mean(X_hist, axis=0)
        X_bar = X_hist - X_mean
        sigma = EigenDiagnostics.compute_shrunk_covariance(X_hist, alpha)
        (
            eigenvalues,
            eigenvectors,
            variance_explained,
            condition_number,
        ) = EigenDiagnostics.eigen_decompose_covariance(sigma, eigen_floor)

        x_centered = x_new - X_mean
        z = eigenvectors.T @ x_centered
        eigen_energy = float(np.sum((z**2) / eigenvalues))
        raw_uncertainty = (
            1.0
            + beta_energy * (eigen_energy / X_hist.shape[1])
            + beta_cond * np.log(condition_number)
        )
        uncertainty_u = float(np.clip(raw_uncertainty, u_min, u_max))
        residual_norm = EigenDiagnostics.subspace_orthogonal_residual(X_bar, y_ref)
        if residual_norm is None:
            return None

        return EigenDiagnostics(
            eigenvalues=eigenvalues,
            eigenvectors=eigenvectors,
            variance_explained=variance_explained,
            condition_number=condition_number,
            eigen_energy=eigen_energy,
            subspace_residual_norm=residual_norm,
            uncertainty_u=uncertainty_u,
        )