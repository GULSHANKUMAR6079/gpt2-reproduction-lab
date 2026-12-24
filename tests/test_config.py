"""Minimal validation tests for the GPT-2 Small configuration file."""

import json
import math
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "gpt2_small.json"

REQUIRED_FIELDS = (
    "vocab_size",
    "context_length",
    "embedding_dim",
    "num_layers",
    "num_heads",
    "head_dim",
    "mlp_dim",
    "dropout",
    "layer_norm_epsilon",
)

EXPECTED_GPT2_SMALL_INT_FIELDS = {
    "vocab_size": 50257,
    "context_length": 1024,
    "embedding_dim": 768,
    "num_layers": 12,
    "num_heads": 12,
    "head_dim": 64,
    "mlp_dim": 3072,
}

EXPECTED_GPT2_SMALL_FLOAT_FIELDS = {
    "dropout": 0.1,
    "layer_norm_epsilon": 0.00001,
}


class TestGPT2SmallConfig(unittest.TestCase):
    """Verify structural and architectural invariants of configs/gpt2_small.json."""

    def _load_config(self) -> dict:
        self.assertTrue(
            CONFIG_PATH.is_file(),
            f"Configuration file not found at {CONFIG_PATH}",
        )
        raw_text = CONFIG_PATH.read_text(encoding="utf-8")
        data = json.loads(raw_text)
        self.assertIsInstance(
            data,
            dict,
            "Configuration JSON root must be an object (dictionary).",
        )
        return data

    def test_config_is_valid_json(self) -> None:
        """The configuration file exists and parses cleanly as a JSON object."""
        config = self._load_config()
        self.assertGreater(len(config), 0)

    def test_all_required_fields_exist(self) -> None:
        """All required GPT-2 Small configuration keys are present."""
        config = self._load_config()
        missing = [field for field in REQUIRED_FIELDS if field not in config]
        self.assertEqual(
            missing,
            [],
            f"Missing required configuration fields: {missing}",
        )

    def test_embedding_dim_equals_num_heads_times_head_dim(self) -> None:
        """embedding_dim must equal num_heads * head_dim."""
        config = self._load_config()
        self.assertEqual(
            config["embedding_dim"],
            config["num_heads"] * config["head_dim"],
        )

    def test_mlp_dim_equals_four_times_embedding_dim(self) -> None:
        """mlp_dim must equal 4 * embedding_dim."""
        config = self._load_config()
        self.assertEqual(
            config["mlp_dim"],
            4 * config["embedding_dim"],
        )

    def test_expected_gpt2_small_dimensions(self) -> None:
        """Configuration matches all canonical GPT-2 Small (124M) hyperparameters."""
        config = self._load_config()

        for field, expected_value in EXPECTED_GPT2_SMALL_INT_FIELDS.items():
            actual_value = config[field]
            self.assertIs(
                type(actual_value),
                int,
                f"Field '{field}' must be an int, got {type(actual_value).__name__}",
            )
            self.assertEqual(
                actual_value,
                expected_value,
                f"Field '{field}' expected {expected_value}, got {actual_value}",
            )

        for field, expected_value in EXPECTED_GPT2_SMALL_FLOAT_FIELDS.items():
            actual_value = config[field]
            self.assertIsInstance(
                actual_value,
                (int, float),
                f"Field '{field}' must be numeric, got {type(actual_value).__name__}",
            )
            self.assertNotIsInstance(
                actual_value,
                bool,
                f"Field '{field}' must not be a boolean",
            )
            self.assertTrue(
                math.isclose(actual_value, expected_value, rel_tol=0.0, abs_tol=1e-12),
                f"Field '{field}' expected {expected_value}, got {actual_value}",
            )


if __name__ == "__main__":
    unittest.main()
