from dataclasses import dataclass
from pyclbr import Class
from typing import Optional

@dataclass(frozen=True)
class EigenEdgeConfig:
    # Immutabe configuration class for Eigen settings

    warmup_window: int = 20
    shrinkage_alpha: float = 0.20
    eigen_floor: float = 1e-8
    beta_energy: float = 0.50
    beta_cond: float = 0.15
    u_min: float = 1.0
    u_max: float = 3.0
    kelly_fraction_c: float = 0.25
    f_max: float = 0.05
    f_flat: float = 0.02
    initial_bankroll: float = 1000.0
    bankroll_floor: float = 1e-3
    prob_clip_eps: float = 1e-4