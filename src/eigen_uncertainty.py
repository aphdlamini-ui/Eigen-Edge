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

    def __init__(self):
        object.__setattr__(self, 'eigenvalues', None)
        object.__setattr__(self, 'eigenvectors', None)
        object.__setattr__(self, 'variance_explained', None)
        object.__setattr__(self, 'condition_number', None)
        object.__setattr__(self, 'eigen_energy', None)
        object.__setattr__(self, 'subspace_residual_norm', None)
        object.__setattr__(self, 'uncertainty_u', None)
    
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