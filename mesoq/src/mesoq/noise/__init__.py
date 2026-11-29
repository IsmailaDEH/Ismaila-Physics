"""Realistic noise: spectra, Markovian models, Kraus channels, stochastic processes."""

from .channels import (
    amplitude_damping,
    apply_kraus,
    choi_matrix,
    depolarizing,
    is_cptp,
    kraus_to_super,
    phase_damping,
    thermal_relaxation,
)
from .models import NoiseModel
from .spectra import (
    Lorentzian,
    NoiseSpectrum,
    Ohmic,
    OneOverF,
    SumSpectrum,
    WhiteNoise,
    coherence_decay,
    dephasing_exponent,
    filter_function,
)
from .stochastic import (
    OrnsteinUhlenbeck,
    RandomTelegraph,
    StochasticProcess,
    TelegraphEnsemble,
    simulate_coherence,
)

__all__ = [
    "Lorentzian",
    "NoiseModel",
    "NoiseSpectrum",
    "Ohmic",
    "OneOverF",
    "OrnsteinUhlenbeck",
    "RandomTelegraph",
    "StochasticProcess",
    "SumSpectrum",
    "TelegraphEnsemble",
    "WhiteNoise",
    "amplitude_damping",
    "apply_kraus",
    "choi_matrix",
    "coherence_decay",
    "dephasing_exponent",
    "depolarizing",
    "filter_function",
    "is_cptp",
    "kraus_to_super",
    "phase_damping",
    "simulate_coherence",
    "thermal_relaxation",
]
