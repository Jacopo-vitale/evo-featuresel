"""evo-featuresel: High-performance evolutionary feature and model selection."""

__version__ = "0.2.0"

from evo.fitness import FITNESS_PRESETS, UnsafeFitnessError, compile_safe_fitness, validate_fitness_code
from evo.individual import Individual
from evo.population import Population
from evo.runner import Runner, execute_experiment
from evo.sklearn import EvoClassifier, EvoFeatureSelector
from evo.utils import HAS_CYTHON_CORE, Setup, get_default_individual_config, preprocessing_general

__all__ = [
    "__version__",
    "HAS_CYTHON_CORE",
    "FITNESS_PRESETS",
    "UnsafeFitnessError",
    "compile_safe_fitness",
    "validate_fitness_code",
    "EvoClassifier",
    "EvoFeatureSelector",
    "Individual",
    "Population",
    "Runner",
    "Setup",
    "execute_experiment",
    "get_default_individual_config",
    "preprocessing_general",
]
