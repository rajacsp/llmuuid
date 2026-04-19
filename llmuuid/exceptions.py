"""Custom exceptions for the llmuuid library."""


class LLMUUIDError(Exception):
    """Base exception for all llmuuid errors."""


class ConfigurationError(LLMUUIDError):
    """Raised when an algorithm or model configuration is invalid."""


class AlgorithmNameMismatchError(ConfigurationError):
    """Raised when a config file's algorithm_name doesn't match the expected class.

    Attributes:
        expected: The algorithm name the config class expects.
        actual: The algorithm name found in the config file.
    """

    def __init__(self, expected: str, actual: str) -> None:
        self.expected = expected
        self.actual = actual
        super().__init__(
            f"Algorithm name mismatch: expected '{expected}', got '{actual}'"
        )


class InvalidTextSourceModeError(LLMUUIDError):
    """Raised when an unsupported text source mode is specified."""

    def __init__(self, mode: str, valid_modes: list[str] | None = None) -> None:
        self.mode = mode
        self.valid_modes = valid_modes
        msg = f"Invalid text source mode: '{mode}'"
        if valid_modes:
            msg += f". Valid modes: {valid_modes}"
        super().__init__(msg)


class EmptyTextError(LLMUUIDError, ValueError):
    """Raised when detection or analysis receives empty text."""

    def __init__(self, operation: str = "detection") -> None:
        self.operation = operation
        super().__init__(f"{operation} requires non-empty text")
