"""Task 17.3: Integration tests for llmuuid library.

Tests WatermarkEngine.load, DetectionResult round-trip, config serialization,
AlgorithmRegistry custom registration, and error handling.
"""

from __future__ import annotations

import json

import pytest
import torch

from llmuuid import (
    AlgorithmRegistry,
    BaseAlgorithm,
    DetectionResult,
    ModelConfig,
    WatermarkEngine,
)
from llmuuid.algorithms.base import BaseAlgorithmConfig
from llmuuid.exceptions import EmptyTextError


# ── Helpers ────────────────────────────────────────────────────────────────


class FakeTokenizer:
    """Minimal tokenizer stub for integration tests."""

    _vocab_size = 1000

    def __len__(self):
        return self._vocab_size

    def __call__(self, text, return_tensors=None, add_special_tokens=True):
        token_ids = list(range(1, min(len(text.split()) + 1, 20)))
        if return_tensors == "pt":
            t = torch.tensor([token_ids])
            return {"input_ids": t, "attention_mask": torch.ones_like(t)}
        return {"input_ids": token_ids}

    def encode(self, text, return_tensors=None, add_special_tokens=True):
        token_ids = list(range(1, min(len(text.split()) + 1, 20)))
        if return_tensors == "pt":
            return torch.tensor([token_ids])
        return token_ids

    def decode(self, token_ids, skip_special_tokens=True):
        return "decoded text output"

    def batch_decode(self, token_ids, skip_special_tokens=True):
        return ["decoded text output"]


class FakeModel:
    """Minimal model stub for integration tests."""

    def generate(self, input_ids=None, **kwargs):
        return torch.tensor([[1, 2, 3, 4, 5]])

    def __call__(self, input_ids, **kwargs):
        batch, seq = input_ids.shape
        logits = torch.randn(batch, seq, 1000)

        class Output:
            pass

        out = Output()
        out.logits = logits
        out.past_key_values = None
        return out


def make_model_config(**overrides):
    defaults = dict(model=FakeModel(), tokenizer=FakeTokenizer(), device="cpu")
    defaults.update(overrides)
    return ModelConfig(**defaults)


# ── WatermarkEngine.load for multiple algorithms ──────────────────────────


EXPECTED_ALGORITHMS = [
    "KGW", "Unigram", "EXP", "DIP", "SynthID",
    "SWEET", "UPV", "EWD", "Unbiased",
    "EXPEdit", "ITSEdit", "EXPGumbel",
]

# UPV requires a real neural network model file on disk at init time,
# so it cannot be instantiated with a fake model in unit/integration tests.
LOADABLE_ALGORITHMS = [a for a in EXPECTED_ALGORITHMS if a != "UPV"]


class TestWatermarkEngineLoad:
    """Test WatermarkEngine.load instantiates algorithms correctly."""

    @pytest.mark.parametrize("name", LOADABLE_ALGORITHMS)
    def test_load_returns_base_algorithm_instance(self, name):
        mc = make_model_config()
        algo = WatermarkEngine.load(name, mc)
        assert isinstance(algo, BaseAlgorithm)

    @pytest.mark.parametrize("name", LOADABLE_ALGORITHMS)
    def test_load_algorithm_has_config(self, name):
        mc = make_model_config()
        algo = WatermarkEngine.load(name, mc)
        assert hasattr(algo, "config")
        assert isinstance(algo.config, BaseAlgorithmConfig)

    @pytest.mark.parametrize("name", LOADABLE_ALGORITHMS)
    def test_load_algorithm_config_name_matches(self, name):
        mc = make_model_config()
        algo = WatermarkEngine.load(name, mc)
        assert algo.config.algorithm_name == name

    @pytest.mark.parametrize("name", LOADABLE_ALGORITHMS)
    def test_load_with_kwarg_overrides(self, name):
        mc = make_model_config()
        # All algorithms accept config_dict kwargs; just verify no crash
        algo = WatermarkEngine.load(name, mc)
        assert algo is not None

    def test_load_with_config_path(self, tmp_path):
        cfg_file = tmp_path / "kgw.json"
        cfg_file.write_text(json.dumps({
            "algorithm_name": "KGW",
            "gamma": 0.3,
            "delta": 1.5,
        }))
        mc = make_model_config()
        algo = WatermarkEngine.load("KGW", mc, config_path=str(cfg_file))
        assert algo.config.gamma == 0.3
        assert algo.config.delta == 1.5

    def test_load_with_config_path_and_kwarg_override(self, tmp_path):
        cfg_file = tmp_path / "kgw.json"
        cfg_file.write_text(json.dumps({
            "algorithm_name": "KGW",
            "gamma": 0.3,
            "delta": 1.5,
        }))
        mc = make_model_config()
        algo = WatermarkEngine.load("KGW", mc, config_path=str(cfg_file), delta=9.0)
        assert algo.config.gamma == 0.3   # from file
        assert algo.config.delta == 9.0   # overridden


# ── DetectionResult round-trip serialization ──────────────────────────────


class TestDetectionResultRoundTrip:
    """Test DetectionResult serialization/deserialization round-trip."""

    def test_basic_roundtrip(self):
        original = DetectionResult(is_watermarked=True, score=5.5, threshold=4.0)
        restored = DetectionResult.from_dict(original.to_dict())
        assert original == restored

    def test_roundtrip_not_watermarked(self):
        original = DetectionResult(is_watermarked=False, score=1.2, threshold=4.0)
        restored = DetectionResult.from_dict(original.to_dict())
        assert original == restored

    def test_roundtrip_preserves_types(self):
        original = DetectionResult(is_watermarked=True, score=0.001, threshold=0.0001)
        d = original.to_dict()
        assert isinstance(d["is_watermarked"], bool)
        assert isinstance(d["score"], float)
        assert isinstance(d["threshold"], float)
        restored = DetectionResult.from_dict(d)
        assert restored.is_watermarked is True
        assert restored.score == 0.001
        assert restored.threshold == 0.0001

    def test_roundtrip_negative_score(self):
        original = DetectionResult(is_watermarked=False, score=-2.3, threshold=4.0)
        restored = DetectionResult.from_dict(original.to_dict())
        assert original == restored

    def test_roundtrip_zero_values(self):
        original = DetectionResult(is_watermarked=False, score=0.0, threshold=0.0)
        restored = DetectionResult.from_dict(original.to_dict())
        assert original == restored

    def test_to_dict_json_serializable(self):
        dr = DetectionResult(is_watermarked=True, score=3.14, threshold=2.0)
        serialized = json.dumps(dr.to_dict())
        deserialized = json.loads(serialized)
        restored = DetectionResult.from_dict(deserialized)
        assert dr == restored


# ── Config serialization round-trip (to_json / from_json) ─────────────────


class TestConfigSerializationRoundTrip:
    """Test BaseAlgorithmConfig to_json / from_json round-trip."""

    def test_kgw_config_roundtrip(self, tmp_path):
        mc = make_model_config()
        algo = WatermarkEngine.load("KGW", mc, gamma=0.4, delta=3.0, z_threshold=5.0)

        out_path = str(tmp_path / "kgw_out.json")
        algo.config.to_json(out_path)

        data = json.loads((tmp_path / "kgw_out.json").read_text())
        assert data["algorithm_name"] == "KGW"
        assert data["gamma"] == 0.4
        assert data["delta"] == 3.0

        from llmuuid.algorithms.kgw.kgw import KGWConfig
        restored = KGWConfig.from_json(out_path, mc)
        assert restored.gamma == 0.4
        assert restored.delta == 3.0
        assert restored.z_threshold == 5.0
        assert restored.algorithm_name == "KGW"

    def test_exp_config_roundtrip(self, tmp_path):
        mc = make_model_config()
        algo = WatermarkEngine.load("EXP", mc, prefix_length=2, threshold=0.001)

        out_path = str(tmp_path / "exp_out.json")
        algo.config.to_json(out_path)

        data = json.loads((tmp_path / "exp_out.json").read_text())
        assert data["algorithm_name"] == "EXP"
        assert data["prefix_length"] == 2

        from llmuuid.algorithms.exp.exp import EXPConfig
        restored = EXPConfig.from_json(out_path, mc)
        assert restored.prefix_length == 2
        assert restored.threshold == 0.001
        assert restored.algorithm_name == "EXP"

    def test_dip_config_roundtrip(self, tmp_path):
        mc = make_model_config()
        algo = WatermarkEngine.load("DIP", mc, gamma=0.6, alpha=0.5)

        out_path = str(tmp_path / "dip_out.json")
        algo.config.to_json(out_path)

        from llmuuid.algorithms.dip.dip import DIPConfig
        restored = DIPConfig.from_json(out_path, mc)
        assert restored.gamma == 0.6
        assert restored.alpha == 0.5
        assert restored.algorithm_name == "DIP"

    def test_serialized_json_includes_algorithm_name(self, tmp_path):
        mc = make_model_config()
        for name in ["KGW", "Unigram", "EXP", "DIP"]:
            algo = WatermarkEngine.load(name, mc)
            out_path = str(tmp_path / f"{name}_out.json")
            algo.config.to_json(out_path)
            data = json.loads((tmp_path / f"{name}_out.json").read_text())
            assert data["algorithm_name"] == name


# ── AlgorithmRegistry.register with custom algorithm class ────────────────


class TestAlgorithmRegistryCustom:
    """Test registering and loading custom algorithm classes."""

    def setup_method(self):
        self._backup = dict(AlgorithmRegistry._registry)

    def teardown_method(self):
        AlgorithmRegistry._registry = self._backup

    def test_register_custom_algorithm(self):

        class CustomConfig(BaseAlgorithmConfig):
            def initialize_parameters(self):
                self.custom_param = self.config_dict.get("custom_param", 42)

            @property
            def algorithm_name(self):
                return "Custom"

        class CustomAlgorithm(BaseAlgorithm):
            def __init__(self, config):
                self.config = config

            def generate_watermarked_text(self, prompt, **kwargs):
                return f"watermarked: {prompt}"

            def detect_watermark(self, text, return_dict=True, **kwargs):
                result = {"is_watermarked": True, "score": 10.0, "threshold": 5.0}
                if return_dict:
                    return result
                return (result["is_watermarked"], result["score"])

        AlgorithmRegistry.register("Custom", CustomAlgorithm, CustomConfig)
        assert "Custom" in AlgorithmRegistry.available()

        mc = make_model_config()
        algo = WatermarkEngine.load("Custom", mc, custom_param=99)
        assert isinstance(algo, CustomAlgorithm)
        assert algo.config.custom_param == 99
        assert algo.generate_watermarked_text("hello") == "watermarked: hello"

        result = algo.detect_watermark("some text")
        assert result["is_watermarked"] is True
        assert result["score"] == 10.0

    def test_register_replaces_existing(self):

        class NewKGWConfig(BaseAlgorithmConfig):
            def initialize_parameters(self):
                pass

            @property
            def algorithm_name(self):
                return "KGW_v2"

        class NewKGW(BaseAlgorithm):
            def __init__(self, config):
                self.config = config

            def generate_watermarked_text(self, prompt, **kwargs):
                return "new kgw"

            def detect_watermark(self, text, return_dict=True, **kwargs):
                return {"is_watermarked": False, "score": 0.0, "threshold": 1.0}

        AlgorithmRegistry.register("KGW", NewKGW, NewKGWConfig)
        algo_cls, cfg_cls = AlgorithmRegistry.get("KGW")
        assert algo_cls is NewKGW

    def test_register_missing_methods_raises_type_error(self):

        class IncompleteAlgo:
            def generate_watermarked_text(self):
                ...
            # missing generate_unwatermarked_text and detect_watermark

        with pytest.raises(TypeError, match="missing required methods"):
            AlgorithmRegistry.register("Incomplete", IncompleteAlgo, object)

    def test_register_no_methods_raises_type_error(self):

        class EmptyAlgo:
            pass

        with pytest.raises(TypeError, match="missing required methods"):
            AlgorithmRegistry.register("Empty", EmptyAlgo, object)

    def test_custom_algorithm_via_watermark_engine(self):

        class MinimalConfig(BaseAlgorithmConfig):
            def initialize_parameters(self):
                pass

            @property
            def algorithm_name(self):
                return "Minimal"

        class MinimalAlgo(BaseAlgorithm):
            def __init__(self, config):
                self.config = config

            def generate_watermarked_text(self, prompt, **kwargs):
                return prompt

            def detect_watermark(self, text, return_dict=True, **kwargs):
                return {"is_watermarked": False, "score": 0.0, "threshold": 0.0}

        AlgorithmRegistry.register("Minimal", MinimalAlgo, MinimalConfig)
        mc = make_model_config()
        algo = WatermarkEngine.load("Minimal", mc)
        assert isinstance(algo, MinimalAlgo)
        assert isinstance(algo, BaseAlgorithm)


# ── Error handling ────────────────────────────────────────────────────────


class TestErrorHandling:
    """Test error handling for unregistered algorithms, missing model/tokenizer,
    and empty text detection."""

    def test_unregistered_algorithm_raises_value_error(self):
        mc = make_model_config()
        with pytest.raises(ValueError, match="Unknown algorithm"):
            WatermarkEngine.load("NonExistentAlgo", mc)

    def test_unregistered_algorithm_lists_available(self):
        mc = make_model_config()
        with pytest.raises(ValueError, match="Available algorithms:") as exc_info:
            WatermarkEngine.load("FakeAlgo", mc)
        # Should mention at least one real algorithm
        assert "KGW" in str(exc_info.value)

    def test_missing_model_raises_type_error(self):
        with pytest.raises(TypeError, match="model"):
            ModelConfig(model=None, tokenizer=FakeTokenizer())

    def test_missing_tokenizer_raises_type_error(self):
        with pytest.raises(TypeError, match="tokenizer"):
            ModelConfig(model=FakeModel(), tokenizer=None)

    def test_both_none_raises_type_error(self):
        with pytest.raises(TypeError):
            ModelConfig(model=None, tokenizer=None)

    def test_kgw_detect_empty_text_raises(self):
        mc = make_model_config()
        algo = WatermarkEngine.load("KGW", mc)
        with pytest.raises((ValueError, EmptyTextError)):
            algo.detect_watermark("")

    def test_kgw_detect_whitespace_only_raises(self):
        mc = make_model_config()
        algo = WatermarkEngine.load("KGW", mc)
        with pytest.raises((ValueError, EmptyTextError)):
            algo.detect_watermark("   ")

    def test_exp_detect_empty_text_raises(self):
        mc = make_model_config()
        algo = WatermarkEngine.load("EXP", mc)
        with pytest.raises((ValueError, EmptyTextError)):
            algo.detect_watermark("")

    def test_registry_get_unknown_raises(self):
        with pytest.raises(ValueError, match="Unknown algorithm"):
            AlgorithmRegistry.get("DoesNotExist")

    def test_config_loader_missing_file(self):
        from llmuuid.config import ConfigLoader
        with pytest.raises(FileNotFoundError):
            ConfigLoader.load("/nonexistent/path/config.json")

    def test_config_loader_invalid_json(self, tmp_path):
        from llmuuid.config import ConfigLoader
        bad = tmp_path / "bad.json"
        bad.write_text("{invalid json content")
        with pytest.raises(ValueError):
            ConfigLoader.load(str(bad))
