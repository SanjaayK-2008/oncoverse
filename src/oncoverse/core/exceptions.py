class OncoVerseError(Exception):
    """Base exception for OncoVerse research infrastructure."""


class ConfigurationError(OncoVerseError, ValueError):
    pass


class DataValidationError(OncoVerseError, ValueError):
    pass


class ModelError(OncoVerseError):
    pass


class TrainingError(OncoVerseError):
    pass


class CheckpointError(OncoVerseError):
    pass


class InferenceError(OncoVerseError):
    pass


class ExplainabilityError(OncoVerseError):
    pass


class DependencyError(OncoVerseError, ImportError):
    pass


class RegistryError(OncoVerseError, KeyError):
    pass
