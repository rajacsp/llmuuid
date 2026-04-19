"""Checkpoint 5: Verify foundation — tasks 1–4."""

import json
import os
import tempfile

import pytest


# ── Task 1: Package structure ──────────────────────────────────────────────

class TestPackageStructure:
    def test_top_level_import(self):
        from llmuuid import WatermarkEngine, ModelConfig
        assert WatermarkEngine is not None
        assert ModelConfig is not None

    def test_submodule_imports(self):
        import llmuuid.algorithms
        import llmuuid.config
        import llmuuid.detection
        import llmuuid.evaluation
        import llmuuid.utils

    def test_py_typed_marker_exists(self):
        assert os.path.isfile("llmuuid/py.typed")


# ── Task 2: Config module ─────────────────────────────────────────────────

class TestConfigLoader:
    def test_load_valid_json(self, tmp_path):
        from llmuuid.config import ConfigLoader
        p = tmp_path / "cfg.json"
        p.write_text(json.dumps({"gamma": 0.5, "delta": 2.0}))
        result = ConfigLoader.load(str(p))
        assert result == {"gamma": 0.5, "delta": 2.0}

    def test_load_missing_file(self):
        from llmuuid.config import ConfigLoader
        with pytest.raises(FileNotFoundError):
            ConfigLoader.load("/nonexistent/path.json")

    def test_load_invalid_json(self, tmp_path):
        from llmuuid.config import ConfigLoader
        p = tmp_path / "bad.json"
        p.write_text("{not valid json")
        with pytest.raises(ValueError):
            ConfigLoader.load(str(p))


class TestModelConfig:
    def test_basic_creation(self):
        from llmuuid.config import ModelConfig

        class FakeTok:
            def __len__(self):
                return 32000

        mc = ModelConfig(model="m", tokenizer=FakeTok(), device="cpu")
        assert mc.model == "m"
        assert mc.vocab_size == 32000
        assert mc.device == "cpu"

    def test_explicit_vocab_size(self):
        from llmuuid.config import ModelConfig
        mc = ModelConfig(model="m", tokenizer=object(), vocab_size=50000, device="cpu")
        assert mc.vocab_size == 50000

    def test_none_model_raises(self):
        from llmuuid.config import ModelConfig
        with pytest.raises(TypeError, match="model"):
            ModelConfig(model=None, tokenizer="t")

    def test_none_tokenizer_raises(self):
        from llmuuid.config import ModelConfig
        with pytest.raises(TypeError, match="tokenizer"):
            ModelConfig(model="m", tokenizer=None)

    def test_gen_kwargs_stored(self):
        from llmuuid.config import ModelConfig
        mc = ModelConfig(model="m", tokenizer=object(), vocab_size=1, max_new_tokens=100)
        assert mc.gen_kwargs["max_new_tokens"] == 100


class TestBaseAlgorithmConfig:
    def _make_model_config(self):
        from llmuuid.config import ModelConfig

        class FakeTok:
            def __len__(self):
                return 100

        return ModelConfig(model="m", tokenizer=FakeTok(), device="cpu")

    def test_kwarg_override(self, tmp_path):
        from llmuuid.algorithms.base import BaseAlgorithmConfig

        p = tmp_path / "cfg.json"
        p.write_text(json.dumps({"gamma": 0.5, "delta": 1.0}))

        class DummyConfig(BaseAlgorithmConfig):
            def initialize_parameters(self):
                self.gamma = self.config_dict.get("gamma", 0.25)
                self.delta = self.config_dict.get("delta", 2.0)

            @property
            def algorithm_name(self):
                return "Dummy"

        mc = self._make_model_config()
        cfg = DummyConfig(str(p), mc, delta=9.9)
        assert cfg.gamma == 0.5      # from file
        assert cfg.delta == 9.9      # overridden by kwarg

    def test_to_json_from_json_roundtrip(self, tmp_path):
        from llmuuid.algorithms.base import BaseAlgorithmConfig

        class DummyConfig(BaseAlgorithmConfig):
            def initialize_parameters(self):
                self.gamma = self.config_dict.get("gamma", 0.25)

            @property
            def algorithm_name(self):
                return "Dummy"

        mc = self._make_model_config()
        cfg = DummyConfig(None, mc, gamma=0.7)

        out = tmp_path / "out.json"
        cfg.to_json(str(out))

        data = json.loads(out.read_text())
        assert data["algorithm_name"] == "Dummy"
        assert data["gamma"] == 0.7

        cfg2 = DummyConfig.from_json(str(out), mc)
        assert cfg2.gamma == 0.7


# ── Task 3: Algorithm base classes and registry ────────────────────────────

class TestAlgorithmRegistry:
    def setup_method(self):
        from llmuuid.algorithms.registry import AlgorithmRegistry
        self._backup = dict(AlgorithmRegistry._registry)

    def teardown_method(self):
        from llmuuid.algorithms.registry import AlgorithmRegistry
        AlgorithmRegistry._registry = self._backup

    def test_register_and_get(self):
        from llmuuid.algorithms.registry import AlgorithmRegistry

        class FakeAlgo:
            def generate_watermarked_text(self): ...
            def generate_unwatermarked_text(self): ...
            def detect_watermark(self): ...

        class FakeCfg:
            pass

        AlgorithmRegistry.register("TestAlgo", FakeAlgo, FakeCfg)
        algo_cls, cfg_cls = AlgorithmRegistry.get("TestAlgo")
        assert algo_cls is FakeAlgo
        assert cfg_cls is FakeCfg

    def test_get_unknown_raises(self):
        from llmuuid.algorithms.registry import AlgorithmRegistry
        with pytest.raises(ValueError, match="Unknown algorithm"):
            AlgorithmRegistry.get("NoSuchAlgo")

    def test_register_missing_methods_raises(self):
        from llmuuid.algorithms.registry import AlgorithmRegistry

        class BadAlgo:
            pass

        with pytest.raises(TypeError, match="missing required methods"):
            AlgorithmRegistry.register("Bad", BadAlgo, object)

    def test_available(self):
        from llmuuid.algorithms.registry import AlgorithmRegistry

        class FakeAlgo:
            def generate_watermarked_text(self): ...
            def generate_unwatermarked_text(self): ...
            def detect_watermark(self): ...

        AlgorithmRegistry.register("ZZZ", FakeAlgo, object)
        names = AlgorithmRegistry.available()
        assert "ZZZ" in names
        assert names == sorted(names)


class TestWatermarkEngine:
    def test_load_unregistered_raises(self):
        from llmuuid.algorithms.registry import WatermarkEngine
        from llmuuid.config import ModelConfig
        mc = ModelConfig(model="m", tokenizer=object(), vocab_size=1, device="cpu")
        with pytest.raises(ValueError, match="Unknown algorithm"):
            WatermarkEngine.load("NonExistent", mc)


# ── Task 4: DetectionResult and exceptions ─────────────────────────────────

class TestDetectionResult:
    def test_to_dict(self):
        from llmuuid.detection import DetectionResult
        dr = DetectionResult(is_watermarked=True, score=4.5, threshold=3.0)
        d = dr.to_dict()
        assert d == {"is_watermarked": True, "score": 4.5, "threshold": 3.0}

    def test_from_dict(self):
        from llmuuid.detection import DetectionResult
        dr = DetectionResult.from_dict({"is_watermarked": False, "score": 1.2, "threshold": 2.0})
        assert dr.is_watermarked is False
        assert dr.score == 1.2

    def test_roundtrip(self):
        from llmuuid.detection import DetectionResult
        original = DetectionResult(is_watermarked=True, score=5.5, threshold=4.0)
        restored = DetectionResult.from_dict(original.to_dict())
        assert original == restored


class TestExceptions:
    def test_algorithm_name_mismatch(self):
        from llmuuid.exceptions import AlgorithmNameMismatchError
        err = AlgorithmNameMismatchError("KGW", "EXP")
        assert err.expected == "KGW"
        assert err.actual == "EXP"
        assert "KGW" in str(err) and "EXP" in str(err)

    def test_invalid_text_source_mode(self):
        from llmuuid.exceptions import InvalidTextSourceModeError
        err = InvalidTextSourceModeError("bad", ["a", "b"])
        assert "bad" in str(err)

    def test_empty_text_error(self):
        from llmuuid.exceptions import EmptyTextError
        err = EmptyTextError("detection")
        assert "detection" in str(err)

    def test_configuration_error(self):
        from llmuuid.exceptions import ConfigurationError
        err = ConfigurationError("bad config")
        assert "bad config" in str(err)
