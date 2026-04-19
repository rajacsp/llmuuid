# Implementation Plan: llmuuid Library

## Overview

Build the llmuuid PyPI-publishable Python library by incrementally creating the package structure, config system, algorithm base classes, registry/facade, 12 watermark algorithm implementations, detection result model, evaluation components (text editors, quality analyzers, pipelines), dataset abstraction, and custom exceptions. Each task builds on the previous, ending with full wiring and integration tests.

## Tasks

- [ ] 1. Set up package structure and pyproject.toml
  - Create the `llmuuid/` directory tree with all submodules: `algorithms/`, `config/`, `detection/`, `evaluation/` (with `pipelines/`, `editors/`, `analyzers/`, `metrics/`, `datasets/`), `utils/`
  - Create all `__init__.py` files (empty stubs initially)
  - Create `llmuuid/py.typed` marker file
  - Create `pyproject.toml` with name, version, description, requires-python>=3.10, and dependencies (torch, transformers, scipy, numpy, nltk, sentence-transformers, sacrebleu)
  - Include `[project.optional-dependencies] dev = ["pytest>=7.0", "pytest-cov"]`
  - _Requirements: 1.1, 1.2, 1.3, 1.4_

- [ ] 2. Implement config module
  - [ ] 2.1 Implement ConfigLoader in `llmuuid/config/loader.py`
    - Static `load(path: str) -> dict` method that reads JSON, raises FileNotFoundError for missing path, raises ValueError for invalid JSON
    - _Requirements: 2.1, 2.2, 2.3_

  - [ ] 2.2 Implement ModelConfig in `llmuuid/config/model_config.py`
    - Store model, tokenizer, vocab_size, device, gen_kwargs as attributes
    - Raise TypeError if model or tokenizer is None
    - Derive vocab_size from tokenizer if not provided
    - _Requirements: 2.6, 2.7, 17.3_

  - [ ] 2.3 Implement BaseAlgorithmConfig in `llmuuid/algorithms/base.py`
    - Accept config_path, model_config, **kwargs; load JSON via ConfigLoader; merge kwargs over file values
    - Abstract `initialize_parameters()` and `algorithm_name` property
    - Implement `to_json(path)` and `from_json(path, model_config)` for serialization round-trip, including algorithm_name in output
    - _Requirements: 2.4, 2.5, 16.1, 16.2, 16.3, 16.4_

  - [ ] 2.4 Wire config module `__init__.py` exports
    - Export ConfigLoader, ModelConfig, BaseAlgorithmConfig from `llmuuid/config/__init__.py`
    - _Requirements: 1.2_

- [ ] 3. Implement algorithm base classes and registry
  - [ ] 3.1 Implement BaseAlgorithm and BaseLogitsProcessor in `llmuuid/algorithms/base.py`
    - BaseAlgorithm: abstract `generate_watermarked_text(prompt)`, `detect_watermark(text, return_dict=True)`, concrete `generate_unwatermarked_text(prompt)`
    - BaseLogitsProcessor: base class for logits-modifying algorithms
    - _Requirements: 10.1, 10.2, 10.3, 10.4, 9.1, 15.3_

  - [ ] 3.2 Implement AlgorithmRegistry in `llmuuid/algorithms/registry.py`
    - Class-level `_registry` dict mapping name -> (algo_class, config_class)
    - `register(name, algorithm_class, config_class)` with interface validation (raises TypeError for missing methods)
    - `get(name)` returns tuple or raises ValueError listing available algorithms
    - `available()` returns list of registered names
    - _Requirements: 3.1, 3.4, 15.1, 15.4_

  - [ ] 3.3 Implement WatermarkEngine in `llmuuid/algorithms/registry.py`
    - Static `load(algorithm_name, model_config, config_path=None, **kwargs)` that uses AlgorithmRegistry.get() to instantiate
    - Raise ValueError for unregistered names
    - _Requirements: 3.2, 3.3, 3.5, 15.2_

  - [ ] 3.4 Wire algorithms module and top-level `__init__.py` exports
    - Export BaseAlgorithm, AlgorithmRegistry, WatermarkEngine from `llmuuid/algorithms/__init__.py`
    - Export WatermarkEngine, ModelConfig from `llmuuid/__init__.py`
    - _Requirements: 1.2, 1.5_

- [ ] 4. Implement DetectionResult and custom exceptions
  - [ ] 4.1 Implement DetectionResult dataclass in `llmuuid/detection/result.py`
    - Fields: is_watermarked (bool), score (float), threshold (float)
    - `to_dict()` and `from_dict(data)` class method
    - Export from `llmuuid/detection/__init__.py`
    - _Requirements: 9.2, 9.3, 9.4, 9.5, 9.6_

  - [ ] 4.2 Implement custom exceptions in `llmuuid/exceptions.py`
    - AlgorithmNameMismatchError, InvalidTextSourceModeError, ConfigurationError, and other needed exceptions
    - _Requirements: 17.1, 17.2, 17.3, 17.4_

- [ ] 5. Checkpoint - Verify foundation
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 6. Implement KGW and Unigram algorithms
  - [ ] 6.1 Implement KGW algorithm in `llmuuid/algorithms/kgw/kgw.py`
    - KGWConfig (gamma, delta, hash_key, prefix_length, z_threshold, f_scheme, window_scheme)
    - KGWUtils with green-list computation, f_scheme variants (time, additive, skip, min), window_scheme variants (left, self), z-score scoring
    - KGWLogitsProcessor that biases green-list token logits by delta
    - KGW class with generate_watermarked_text, detect_watermark returning Detection_Result dict
    - Register in AlgorithmRegistry
    - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5, 4.6_

  - [ ]* 6.2 Write unit tests for KGW algorithm
    - Test config loading, green-list computation for time/additive f_schemes, detection result format
    - _Requirements: 4.1, 4.2, 4.3, 4.4_

  - [ ] 6.3 Implement Unigram algorithm in `llmuuid/algorithms/unigram/unigram.py`
    - UnigramConfig (gamma, delta, hash_key, z_threshold)
    - Context-independent green-list using only hash_key
    - UnigramLogitsProcessor, Unigram class with generate/detect
    - Register in AlgorithmRegistry
    - _Requirements: 5.1, 5.2, 5.3, 5.4_

  - [ ]* 6.4 Write unit tests for Unigram algorithm
    - Test fixed green-list independence from context, detection result format
    - _Requirements: 5.1, 5.2, 5.3, 5.4_

- [ ] 7. Implement EXP and DIP algorithms
  - [ ] 7.1 Implement EXP algorithm in `llmuuid/algorithms/exp/exp.py`
    - EXPConfig (prefix_length, hash_key, threshold, sequence_length, top_k, temperature)
    - EXPUtils with seed_rng, exp_sampling (argmax of u^(1/p)), value_transformation
    - EXP class with custom token-by-token generation, p-value detection via gamma survival function
    - Register in AlgorithmRegistry
    - _Requirements: 6.1, 6.2, 6.3, 6.4, 6.5_

  - [ ] 7.2 Implement DIP algorithm in `llmuuid/algorithms/dip/dip.py`
    - DIPConfig (gamma, alpha, hash_key, prefix_length, z_threshold, ignore_history_generation, ignore_history_detection)
    - DIPUtils with seeded permutation, logit reweighting, green-token quantile scoring
    - DIPLogitsProcessor, DIP class with generate/detect
    - Register in AlgorithmRegistry
    - _Requirements: 7.1, 7.2, 7.3, 7.4_

  - [ ]* 7.3 Write unit tests for EXP and DIP algorithms
    - Test EXP exponential sampling logic, DIP permutation reweighting, detection result formats
    - _Requirements: 6.1, 6.3, 6.4, 7.1, 7.3, 7.4_

- [ ] 8. Implement SynthID algorithm
  - [ ] 8.1 Implement SynthID algorithm in `llmuuid/algorithms/synthid/`
    - SynthIDConfig (ngram_len, keys, sampling_table_size, sampling_table_seed, watermark_mode, num_leaves, context_history_size, detector_type, threshold)
    - SynthID class with tournament-based g-value generation and detection (mean, weighted_mean, bayesian)
    - Separate detector module in `llmuuid/algorithms/synthid/detector.py`
    - Register in AlgorithmRegistry
    - _Requirements: 8.1, 8.2, 8.3, 8.4_

- [ ] 9. Implement SWEET, UPV, EWD, Unbiased algorithms
  - [ ] 9.1 Implement SWEET algorithm in `llmuuid/algorithms/sweet/sweet.py`
    - SWEETConfig, semantic-aware green-list bias using secondary model
    - Register in AlgorithmRegistry
    - _Requirements: 18.1_

  - [ ] 9.2 Implement UPV algorithm in `llmuuid/algorithms/upv/`
    - UPVConfig, neural network-based detection, network_model.py for detector model
    - Register in AlgorithmRegistry
    - _Requirements: 18.2_

  - [ ] 9.3 Implement EWD algorithm in `llmuuid/algorithms/ewd/ewd.py`
    - EWDConfig, entropy-weighted detection sensitivity
    - Register in AlgorithmRegistry
    - _Requirements: 18.3_

  - [ ] 9.4 Implement Unbiased algorithm in `llmuuid/algorithms/unbiased/`
    - UnbiasedConfig, distribution-preserving watermark with reweight mode, strategy.py
    - Register in AlgorithmRegistry
    - _Requirements: 18.4_

- [ ] 10. Implement EXPEdit, ITSEdit, EXPGumbel algorithms
  - [ ] 10.1 Implement EXPEdit algorithm in `llmuuid/algorithms/exp_edit/`
    - EXPEditConfig, exponential watermark with Levenshtein edit-distance detection, mersenne.py helper
    - Register in AlgorithmRegistry
    - _Requirements: 19.1_

  - [ ] 10.2 Implement ITSEdit algorithm in `llmuuid/algorithms/its_edit/`
    - ITSEditConfig, inverse-transform-sampling with edit-distance detection, mersenne.py helper
    - Register in AlgorithmRegistry
    - _Requirements: 19.2_

  - [ ] 10.3 Implement EXPGumbel algorithm in `llmuuid/algorithms/exp_gumbel/exp_gumbel.py`
    - EXPGumbelConfig, Gumbel noise for adjustable watermark strength via temperature
    - Register in AlgorithmRegistry
    - _Requirements: 19.3_

- [ ] 11. Checkpoint - Verify all algorithms
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 12. Implement text editor components
  - [ ] 12.1 Implement BaseTextEditor in `llmuuid/evaluation/editors/base.py`
    - Abstract `edit(text, reference=None)` method
    - _Requirements: 11.1_

  - [ ] 12.2 Implement WordDeletion editor in `llmuuid/evaluation/editors/word_deletion.py`
    - Accept ratio parameter, randomly delete that fraction of words
    - Return unchanged text when ratio=0.0, return empty string when ratio=1.0
    - _Requirements: 11.2, 11.5, 11.6_

  - [ ] 12.3 Implement SynonymSubstitution editor in `llmuuid/evaluation/editors/synonym_substitution.py`
    - Accept ratio parameter, replace fraction of words with WordNet synonyms
    - _Requirements: 11.3, 11.5_

  - [ ] 12.4 Implement TruncatePrompt editor in `llmuuid/evaluation/editors/truncate.py`
    - Remove original prompt prefix from generated text
    - _Requirements: 11.4_

  - [ ] 12.5 Implement BackTranslation editor in `llmuuid/evaluation/editors/back_translation.py`
    - Translate to intermediary language and back
    - _Requirements: 11.1_

  - [ ] 12.6 Wire editors module `__init__.py` exports
    - Export all editors from `llmuuid/evaluation/editors/__init__.py`
    - _Requirements: 11.1_

- [ ] 13. Implement quality analyzer components
  - [ ] 13.1 Implement BaseQualityAnalyzer in `llmuuid/evaluation/analyzers/base.py`
    - Abstract `analyze(text)` method returning numeric score
    - _Requirements: 12.1_

  - [ ] 13.2 Implement PPLCalculator in `llmuuid/evaluation/analyzers/ppl.py`
    - Compute perplexity using specified language model
    - Raise ValueError on empty text
    - _Requirements: 12.2, 12.5_

  - [ ] 13.3 Implement LogDiversityAnalyzer in `llmuuid/evaluation/analyzers/diversity.py`
    - Compute log-diversity across configurable n-gram sizes (default: 2, 3, 4)
    - _Requirements: 12.3_

  - [ ] 13.4 Implement BLEUCalculator in `llmuuid/evaluation/analyzers/bleu.py`
    - Compute BLEU score between generated text and reference
    - _Requirements: 12.4_

  - [ ] 13.5 Wire analyzers module `__init__.py` exports
    - Export all analyzers from `llmuuid/evaluation/analyzers/__init__.py`
    - _Requirements: 12.1_

- [ ] 14. Implement dataset abstraction
  - [ ] 14.1 Implement BaseDataset in `llmuuid/evaluation/datasets/base.py`
    - Abstract `get_prompt(index)`, `get_natural_text(index)`, `prompt_nums`, `natural_text_nums`
    - Raise IndexError with invalid index and dataset size for out-of-range access
    - _Requirements: 20.1, 20.3_

  - [ ] 14.2 Implement C4Dataset in `llmuuid/evaluation/datasets/c4.py`
    - Load prompts and natural text from JSON file, implement BaseDataset interface
    - _Requirements: 20.2_

  - [ ] 14.3 Wire datasets module `__init__.py` exports
    - Export BaseDataset, C4Dataset from `llmuuid/evaluation/datasets/__init__.py`
    - _Requirements: 20.1_

- [ ] 15. Checkpoint - Verify components
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 16. Implement evaluation pipelines and metrics
  - [ ] 16.1 Implement DetectionPipeline in `llmuuid/evaluation/pipelines/detection.py`
    - Accept dataset, text_editors list, show_progress flag, return_type (full, scores, is_watermarked)
    - Iterate dataset entries, generate/retrieve text, apply editors in sequence, run detection
    - Subclasses: WatermarkedTextDetectionPipeline, UnWatermarkedTextDetectionPipeline
    - _Requirements: 13.1, 13.2, 13.3, 13.4_

  - [ ] 16.2 Implement QualityPipeline in `llmuuid/evaluation/pipelines/quality.py`
    - Accept dataset, analyzer, editor lists, return_type (full, scores, mean_scores)
    - Generate watermarked/unwatermarked text, compute quality scores
    - _Requirements: 14.1, 14.2, 14.3_

  - [ ] 16.3 Implement DynamicThresholdSuccessRateCalculator in `llmuuid/evaluation/metrics/success_rate.py`
    - Accept watermarked and non-watermarked scores, compute TPR, FPR, F1, accuracy at optimal or FPR-constrained threshold
    - _Requirements: 13.5_

  - [ ] 16.4 Wire evaluation module `__init__.py` exports
    - Export pipelines, metrics from `llmuuid/evaluation/__init__.py`
    - _Requirements: 1.2_

- [ ] 17. Integration wiring and final exports
  - [ ] 17.1 Wire all algorithm registrations
    - Ensure all 12 algorithms are registered in AlgorithmRegistry at import time via `llmuuid/algorithms/__init__.py`
    - Verify `WatermarkEngine.load(name, model_config)` works for all registered algorithms
    - _Requirements: 3.1, 3.2, 15.2_

  - [ ] 17.2 Finalize top-level `llmuuid/__init__.py`
    - Export WatermarkEngine, ModelConfig, DetectionResult, AlgorithmRegistry, BaseAlgorithm
    - Ensure `from llmuuid import WatermarkEngine` works
    - _Requirements: 1.2, 1.5_

  - [ ]* 17.3 Write integration tests
    - Test WatermarkEngine.load for multiple algorithms
    - Test DetectionResult round-trip serialization
    - Test config serialization round-trip (to_json / from_json)
    - Test AlgorithmRegistry.register with custom algorithm class
    - Test error handling: unregistered algorithm, missing model/tokenizer, empty text detection
    - _Requirements: 3.2, 3.3, 9.6, 15.2, 16.3, 17.1, 17.2, 17.3_

- [ ] 18. Final checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for faster MVP
- Each task references specific requirements for traceability
- Checkpoints ensure incremental validation
- All algorithm implementations adapt functional logic from the `sample/` reference code into the new `llmuuid/` package structure
- Use `/opt/miniconda3/envs/test12/bin/python` for all test execution
