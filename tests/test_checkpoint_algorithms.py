"""Checkpoint 11: Verify all 12 algorithm implementations."""

import json
import os

import pytest

from llmuuid.algorithms import AlgorithmRegistry, BaseAlgorithm
from llmuuid.algorithms.base import BaseAlgorithmConfig
from llmuuid.config import ConfigLoader, ModelConfig


EXPECTED_ALGORITHMS = sorted([
    "KGW", "Unigram", "EXP", "DIP", "SynthID",
    "SWEET", "UPV", "EWD", "Unbiased",
    "EXPEdit", "ITSEdit", "EXPGumbel",
])


class TestAllAlgorithmsRegistered:
    def test_exactly_12_algorithms(self):
        available = AlgorithmRegistry.available()
        assert len(available) == 12, f"Expected 12, got {len(available)}: {available}"

    def test_all_expected_names_present(self):
        available = AlgorithmRegistry.available()
        assert available == EXPECTED_ALGORITHMS


class TestAlgorithmInterfaceCompliance:
    @pytest.mark.parametrize("name", EXPECTED_ALGORITHMS)
    def test_is_base_algorithm_subclass(self, name):
        algo_cls, _ = AlgorithmRegistry.get(name)
        assert issubclass(algo_cls, BaseAlgorithm)

    @pytest.mark.parametrize("name", EXPECTED_ALGORITHMS)
    def test_config_is_base_config_subclass(self, name):
        _, cfg_cls = AlgorithmRegistry.get(name)
        assert issubclass(cfg_cls, BaseAlgorithmConfig)

    @pytest.mark.parametrize("name", EXPECTED_ALGORITHMS)
    def test_has_generate_watermarked_text(self, name):
        algo_cls, _ = AlgorithmRegistry.get(name)
        assert hasattr(algo_cls, "generate_watermarked_text")
        assert callable(getattr(algo_cls, "generate_watermarked_text"))

    @pytest.mark.parametrize("name", EXPECTED_ALGORITHMS)
    def test_has_generate_unwatermarked_text(self, name):
        algo_cls, _ = AlgorithmRegistry.get(name)
        assert hasattr(algo_cls, "generate_unwatermarked_text")
        assert callable(getattr(algo_cls, "generate_unwatermarked_text"))

    @pytest.mark.parametrize("name", EXPECTED_ALGORITHMS)
    def test_has_detect_watermark(self, name):
        algo_cls, _ = AlgorithmRegistry.get(name)
        assert hasattr(algo_cls, "detect_watermark")
        assert callable(getattr(algo_cls, "detect_watermark"))

    @pytest.mark.parametrize("name", EXPECTED_ALGORITHMS)
    def test_config_has_algorithm_name(self, name):
        _, cfg_cls = AlgorithmRegistry.get(name)
        assert hasattr(cfg_cls, "algorithm_name")


class TestSampleConfigsLoadable:
    """Verify sample JSON configs can be loaded by ConfigLoader."""

    CONFIG_MAP = {
        "KGW": "sample/config/KGW.json",
        "Unigram": "sample/config/Unigram.json",
        "EXP": "sample/config/EXP.json",
        "DIP": "sample/config/DIP.json",
        "SynthID": "sample/config/SynthID.json",
        "SWEET": "sample/config/SWEET.json",
        "UPV": "sample/config/UPV.json",
        "EWD": "sample/config/EWD.json",
        "Unbiased": "sample/config/Unbiased.json",
        "EXPEdit": "sample/config/EXPEdit.json",
        "ITSEdit": "sample/config/ITSEdit.json",
        "EXPGumbel": "sample/config/EXPGumbel.json",
    }

    @pytest.mark.parametrize("name", EXPECTED_ALGORITHMS)
    def test_config_file_exists(self, name):
        path = self.CONFIG_MAP[name]
        assert os.path.isfile(path), f"Missing config: {path}"

    @pytest.mark.parametrize("name", EXPECTED_ALGORITHMS)
    def test_config_loads_valid_json(self, name):
        path = self.CONFIG_MAP[name]
        data = ConfigLoader.load(path)
        assert isinstance(data, dict)
        assert "algorithm_name" in data

    @pytest.mark.parametrize("name", EXPECTED_ALGORITHMS)
    def test_config_algorithm_name_matches(self, name):
        path = self.CONFIG_MAP[name]
        data = ConfigLoader.load(path)
        assert data["algorithm_name"] == name


class TestAlgorithmModuleImports:
    """Verify each algorithm submodule imports cleanly."""

    def test_kgw_import(self):
        from llmuuid.algorithms.kgw.kgw import KGW, KGWConfig
        assert KGW and KGWConfig

    def test_unigram_import(self):
        from llmuuid.algorithms.unigram.unigram import Unigram, UnigramConfig
        assert Unigram and UnigramConfig

    def test_exp_import(self):
        from llmuuid.algorithms.exp.exp import EXP, EXPConfig
        assert EXP and EXPConfig

    def test_dip_import(self):
        from llmuuid.algorithms.dip.dip import DIP, DIPConfig
        assert DIP and DIPConfig

    def test_synthid_import(self):
        from llmuuid.algorithms.synthid.synthid import SynthID, SynthIDConfig
        assert SynthID and SynthIDConfig

    def test_synthid_detector_import(self):
        from llmuuid.algorithms.synthid.detector import (
            SynthIDDetector,
        )
        assert SynthIDDetector

    def test_sweet_import(self):
        from llmuuid.algorithms.sweet.sweet import SWEET, SWEETConfig
        assert SWEET and SWEETConfig

    def test_upv_import(self):
        from llmuuid.algorithms.upv.upv import UPV, UPVConfig
        assert UPV and UPVConfig

    def test_ewd_import(self):
        from llmuuid.algorithms.ewd.ewd import EWD, EWDConfig
        assert EWD and EWDConfig

    def test_unbiased_import(self):
        from llmuuid.algorithms.unbiased.unbiased import Unbiased, UnbiasedConfig
        assert Unbiased and UnbiasedConfig

    def test_exp_edit_import(self):
        from llmuuid.algorithms.exp_edit.exp_edit import EXPEdit, EXPEditConfig
        assert EXPEdit and EXPEditConfig

    def test_its_edit_import(self):
        from llmuuid.algorithms.its_edit.its_edit import ITSEdit, ITSEditConfig
        assert ITSEdit and ITSEditConfig

    def test_exp_gumbel_import(self):
        from llmuuid.algorithms.exp_gumbel.exp_gumbel import EXPGumbel, EXPGumbelConfig
        assert EXPGumbel and EXPGumbelConfig
