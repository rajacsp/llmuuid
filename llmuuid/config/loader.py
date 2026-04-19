"""Configuration file loader utility."""

import json


class ConfigLoader:
    """Static utility for loading JSON configuration files."""

    @staticmethod
    def load(path: str) -> dict:
        """Load a JSON config file and return it as a dictionary.

        Args:
            path: Path to the JSON configuration file.

        Returns:
            Dictionary of configuration parameters.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file contains invalid JSON.
        """
        try:
            with open(path, "r") as f:
                return json.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"Config file not found: {path}")
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in config file '{path}': {e}")
