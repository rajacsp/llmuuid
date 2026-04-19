# Design Document: llmuuid Library

## Overview

llmuuid is a PyPI-publishable Python library that provides a clean, extensible API for embedding and detecting statistical watermarks in LLM-generated text. It adapts the functional logic from the MarkLLM reference implementation into a modern, well-structured package with clear separation of concerns, a plugin-friendly registry, and evaluation pipelines for detection and quality analysis.

The library targets Python ≥3.10 and exposes five submodules: `algorithms`, `detection`, `evaluation`, `config`, and `utils`. Users interact primarily through a `WatermarkEngine` facade that loads algorithms by name, and through evaluation pipelines that orchestrate detection and quality measurement across datasets.

### Key Design Decisions

1. **Facade pattern via `WatermarkEngine`** — single entry point for loading any algorithm by name, hiding dynamic import complexity.
2. **Registry + plugin architecture** — algorithms self-register; third-party algorithms register via `AlgorithmRegistry.register()` without modifying library source.
3. **Config-first approach** — every algorithm is configured via a JSON file and/or keyword overrides, with a `BaseAlgorithmConfig` that handles loading, merging, and serialization.
4. **Uniform interfaces** — `BaseAlgorithm.generate_watermarked_text()`, `BaseAlgorithm.detect_watermark()`, and `BaseTextEditor.edit()` provide consistent contracts across all implementations.
5. **Evaluation pipelines** — `DetectionPipeline` and `QualityPipeline` orchestrate batch evaluation with pluggable text editors and quality analyzers.

## Architecture

```mermaid
graph TB
    subgraph "llmuuid Package"
        WE[WatermarkEngine] --> AR[AlgorithmRegistry]
        AR --> |dynamic import| ALGO[Algorithm Instances]
        
        subgraph "algorithms"
            BA[BaseAlgorithm]
            BC[BaseAlgorithmConfig]
            BLP[BaseLogitsProcessor]
            
            BA --> KGW[KGW]
            BA --> UNI[Unigram]
            BA --> EXP_A[EXP]
            BA --> DIP_A[DIP]
            BA --> SID[SynthID]
            BA --> SWEET_A[SWEET]
            BA --> UPV_A[UPV]
            BA --> EWD_A[EWD]
            BA --> UB[Unbiased]
            BA --> EE[EXPEdit]
            BA --> IE[ITSEdit]
            BA --> EG[EXPGumbel]
        end
        
        subgraph "config"
            CL[ConfigLoader]
            MC[ModelConfig]
            BC
        end
        
        subgraph "detection"
            DR[DetectionResult]
        end
        
        subgraph "evaluation"
            DP[DetectionPipeline]
            QP[QualityPipeline]
            TE[TextEditors]
            QA[QualityAnalyzers]
            SRC[SuccessRateCalculator]
            DS[BaseDataset]
        end
        
        subgraph "utils"
            UT[Utilities]
        end
    end
    
    USER[User Code] --> WE
    USER --> DP
    USER --> QP
    
    ALGO --> |generate/detect| LLM[HuggingFace Model + Tokenizer]
```

### Data Flow: Watermark Generation

```mermaid
sequenceDiagram
    participant User
    participant WE as WatermarkEngine
    participant Algo as Algorithm
    participant LP as LogitsProcessor
    participant Model as HF Model

    User->>WE: WatermarkEngine.load("KGW", model_config)
    WE->>WE: Registry lookup + dynamic import
    WE-->>User: algorithm instance
    User->>Algo: generate_watermarked_text(prompt)
    Algo->>Model: model.generate(prompt, logits_processor=[LP])
    loop For each token
        Model->>LP: __call__(input_ids, scores)
        LP->>LP: Compute green-list / modify logits
        LP-->>Model: modified scores
    end
    Model-->>Algo: encoded watermarked text
    Algo-->>User: decoded watermarked text string
```

### Data Flow: Watermark Detection

```mermaid
sequenceDiagram
    participant User
    participant Algo as Algorithm
    participant Det as Detector Logic
    participant Tok as Tokenizer

    User->>Algo: detect_watermark(text)
    Algo->>Tok: encode(text)
    Tok-->>Algo: token_ids
    Algo->>Det: score_sequence(token_ids)
    Det->>Det: Compute z-score / p-value
    Det-->>Algo: (score, flags)
    Algo-->>User: DetectionResult{is_watermarked, score, threshold}
```

## Components and Interfaces

### 1. `llmuuid.config` Module

#### `ConfigLoader`
Static utility for loading JSON config files.

```python
class ConfigLoader:
    @staticmethod
    def load(path: str) -> dict:
        """Load JSON config file. Raises FileNotFoundError or ValueError."""
        ...
```

#### `ModelConfig`
Wraps the HuggingFace model, tokenizer, and generation settings.

```python
class ModelConfig:
    def __init__(self, model, tokenizer, vocab_size: int | None = None,
                 device: str = 'cuda', **gen_kwargs):
        if model is None:
            raise TypeError("model is required")
        if tokenizer is None:
            raise TypeError("tokenizer is required")
        self.model = model
        self.tokenizer = tokenizer
        self.vocab_size = vocab_size if vocab_size is not None else len(tokenizer)
        self.device = device
        self.gen_kwargs = gen_kwargs
```

#### `BaseAlgorithmConfig`
Base class for all algorithm configurations. Handles JSON loading, kwarg merging, and serialization.

```python
class BaseAlgorithmConfig:
    def __init__(self, config_path: str | None, model_config: ModelConfig, **kwargs):
        self.config_dict = ConfigLoader.load(config_path) if config_path else {}
        self.config_dict.update(kwargs)  # kwargs override file values
        self.model_config = model_config
        # Delegate model attributes
        self.generation_model = model_config.model
        self.generation_tokenizer = model_config.tokenizer
        self.vocab_size = model_config.vocab_size
        self.device = model_config.device
        self.gen_kwargs = model_config.gen_kwargs
        self.initialize_parameters()

    def initialize_parameters(self) -> None:
        """Override in subclasses to extract algorithm-specific params."""
        raise NotImplementedError

    @property
    def algorithm_name(self) -> str:
        raise NotImplementedError

    def to_json(self, path: str) -> None:
        """Serialize config to JSON file, including algorithm_name."""
        ...

    @classmethod
    def from_json(cls, path: str, model_config: ModelConfig) -> "BaseAlgorithmConfig":
        """Deserialize config from JSON file."""
        ...
```

### 2. `llmuuid.algorithms` Module

#### `BaseAlgorithm`
Abstract base class defining the uniform interface for all watermark algorithms.

```python
class BaseAlgorithm(ABC):
    config: BaseAlgorithmConfig

    @abstractmethod
    def generate_watermarked_text(self, prompt: str, **kwargs) -> str: ...

    def generate_unwatermarked_text(self, prompt: str, **kwargs) -> str:
        """Default: generate with model without watermark logits processor."""
        ...

    @abstractmethod
    def detect_watermark(self, text: str, return_dict: bool = True, **kwargs) -> dict | tuple: ...
```

#### `AlgorithmRegistry`
Central registry mapping algorithm names to their module paths.

```python
class AlgorithmRegistry:
    _registry: dict[str, tuple[str, str]]  # name -> (algo_module_path, config_module_path)

    @classmethod
    def register(cls, name: str, algorithm_class, config_class) -> None:
        """Register a new algorithm. Validates interface compliance."""
        required = {'generate_watermarked_text', 'generate_unwatermarked_text', 'detect_watermark'}
        missing = required - set(dir(algorithm_class))
        if missing:
            raise TypeError(f"Algorithm class missing methods: {missing}")
        ...

    @classmethod
    def get(cls, name: str) -> tuple[type, type]:
        """Return (algorithm_class, config_class) or raise ValueError."""
        ...

    @classmethod
    def available(cls) -> list[str]:
        """List registered algorithm names."""
        ...
```

#### `WatermarkEngine`
Facade for loading algorithms by name.

```python
class WatermarkEngine:
    @staticmethod
    def load(algorithm_name: str, model_config: ModelConfig,
             config_path: str | None = None, **kwargs) -> BaseAlgorithm:
        """Load algorithm by name from registry."""
        algo_cls, config_cls = AlgorithmRegistry.get(algorithm_name)
        config = config_cls(config_path, model_config, **kwargs)
        return algo_cls(config)
```

#### Algorithm Implementations (12 algorithms)

Each algorithm follows the same internal pattern adapted from the sample code:

| Algorithm | Family | Config Class | Key Parameters |
|-----------|--------|-------------|----------------|
| KGW | Green-list | `KGWConfig` | gamma, delta, hash_key, prefix_length, z_threshold, f_scheme, window_scheme |
| Unigram | Green-list | `UnigramConfig` | gamma, delta, hash_key, z_threshold |
| EXP | Exponential | `EXPConfig` | prefix_length, hash_key, threshold, sequence_length, top_k, temperature |
| DIP | Distribution-preserving | `DIPConfig` | gamma, alpha, hash_key, prefix_length, z_threshold, ignore_history_* |
| SynthID | Tournament | `SynthIDConfig` | ngram_len, keys, sampling_table_size, watermark_mode, detector_type, threshold |
| SWEET | Semantic green-list | `SWEETConfig` | gamma, delta, hash_key, prefix_length, z_threshold, entropy_threshold |
| UPV | Neural green-list | `UPVConfig` | gamma, delta, hash_key, prefix_length, z_threshold, generator/detector model paths |
| EWD | Entropy-weighted | `EWDConfig` | gamma, delta, hash_key, prefix_length, z_threshold |
| Unbiased | Distribution-preserving | `UnbiasedConfig` | prefix_length, p_threshold, type (delta/gamma), ignore_history_*, n_grid |
| EXPEdit | Edit-distance | `EXPEditConfig` | pseudo_length, sequence_length, n_runs, p_threshold, key, top_k |
| ITSEdit | Edit-distance | `ITSEditConfig` | pseudo_length, sequence_length, n_runs, p_threshold, key, top_k |
| EXPGumbel | Gumbel noise | `EXPGumbelConfig` | prefix_length, eps, threshold, sequence_length, temperature, seed |

Each algorithm class:
- Extends `BaseAlgorithm`
- Accepts either a config path string or a pre-built config object
- Contains a `Utils` class for algorithm-specific helper functions
- Contains a `LogitsProcessor` (for logits-based algorithms) or custom sampling logic (for EXP-family)

### 3. `llmuuid.detection` Module

#### `DetectionResult`
Structured result from watermark detection.

```python
@dataclass
class DetectionResult:
    is_watermarked: bool
    score: float
    threshold: float

    def to_dict(self) -> dict:
        return {"is_watermarked": self.is_watermarked, "score": self.score, "threshold": self.threshold}

    @classmethod
    def from_dict(cls, data: dict) -> "DetectionResult":
        return cls(is_watermarked=data["is_watermarked"], score=data["score"], threshold=data["threshold"])
```

### 4. `llmuuid.evaluation` Module

#### Text Editors

```python
class BaseTextEditor(ABC):
    @abstractmethod
    def edit(self, text: str, reference: str | None = None) -> str: ...

class WordDeletion(BaseTextEditor):
    def __init__(self, ratio: float): ...

class SynonymSubstitution(BaseTextEditor):
    def __init__(self, ratio: float): ...

class TruncatePrompt(BaseTextEditor): ...
class BackTranslation(BaseTextEditor): ...
```

#### Quality Analyzers

```python
class BaseQualityAnalyzer(ABC):
    @abstractmethod
    def analyze(self, text: str, **kwargs) -> float: ...

class PPLCalculator(BaseQualityAnalyzer):
    def __init__(self, model, tokenizer, device='cuda'): ...

class LogDiversityAnalyzer(BaseQualityAnalyzer):
    def __init__(self, ngram_sizes: list[int] = [2, 3, 4]): ...

class BLEUCalculator(BaseQualityAnalyzer):
    def analyze(self, text: str, reference: str) -> float: ...
```

#### Pipelines

```python
class DetectionPipeline:
    def __init__(self, dataset: BaseDataset, text_editors: list[BaseTextEditor] = [],
                 show_progress: bool = True, return_type: str = "scores"):
        ...

    def evaluate(self, algorithm: BaseAlgorithm) -> list:
        """Run detection across dataset, applying editors, returning scores/bools/full results."""
        ...

class QualityPipeline:
    def __init__(self, dataset: BaseDataset, analyzer: BaseQualityAnalyzer,
                 watermarked_editors: list[BaseTextEditor] = [],
                 unwatermarked_editors: list[BaseTextEditor] = [],
                 return_type: str = "mean_scores"):
        ...

    def evaluate(self, algorithm: BaseAlgorithm) -> dict:
        ...
```

#### Success Rate Calculator

```python
class DynamicThresholdSuccessRateCalculator:
    def __init__(self, rule: str = 'best', target_fpr: float | None = None, reverse: bool = False): ...
    def calculate(self, watermarked_scores: list[float], non_watermarked_scores: list[float]) -> dict:
        """Returns TPR, FPR, F1, ACC at optimal or FPR-constrained threshold."""
        ...
```

#### Dataset Abstraction

```python
class BaseDataset(ABC):
    @abstractmethod
    def get_prompt(self, index: int) -> str: ...
    @abstractmethod
    def get_natural_text(self, index: int) -> str: ...
    @property
    @abstractmethod
    def prompt_nums(self) -> int: ...
    @property
    @abstractmethod
    def natural_text_nums(self) -> int: ...

class C4Dataset(BaseDataset):
    def __init__(self, data_source: str, max_samples: int = 200): ...
```


## Data Models

### Configuration JSON Schema

All algorithm configs share a common structure with an `algorithm_name` discriminator field:

```json
{
    "algorithm_name": "KGW",
    "gamma": 0.5,
    "delta": 2.0,
    "hash_key": 15485863,
    "prefix_length": 1,
    "z_threshold": 4.0,
    "f_scheme": "time",
    "window_scheme": "left"
}
```

The `algorithm_name` field is used for validation (must match the config class's `algorithm_name` property) and is included in serialized output.

### DetectionResult Schema

```python
{
    "is_watermarked": bool,   # Whether watermark was detected
    "score": float,           # Algorithm-specific score (z-score, p-value, etc.)
    "threshold": float        # Threshold used for the decision
}
```

### Pipeline Return Types

**DetectionPipeline:**
- `"full"` → `list[WatermarkDetectionResult]` (text + edited text + detection dict)
- `"scores"` → `list[float]` (raw detection scores)
- `"is_watermarked"` → `list[bool]` (boolean decisions)

**QualityPipeline:**
- `"full"` → `list[TextQualityComparisonResult]`
- `"scores"` → `list[dict]` with watermarked/unwatermarked scores per analyzer
- `"mean_scores"` → `dict` with mean watermarked/unwatermarked scores

### Package Structure

```
llmuuid/
├── __init__.py              # Exports WatermarkEngine, ModelConfig
├── py.typed                 # PEP 561 marker
├── algorithms/
│   ├── __init__.py          # Exports BaseAlgorithm, AlgorithmRegistry
│   ├── base.py              # BaseAlgorithm, BaseAlgorithmConfig, BaseLogitsProcessor
│   ├── registry.py          # AlgorithmRegistry, WatermarkEngine
│   ├── kgw/
│   │   ├── __init__.py
│   │   └── kgw.py           # KGWConfig, KGWUtils, KGWLogitsProcessor, KGW
│   ├── unigram/
│   │   ├── __init__.py
│   │   └── unigram.py
│   ├── exp/
│   │   ├── __init__.py
│   │   └── exp.py
│   ├── dip/
│   │   ├── __init__.py
│   │   └── dip.py
│   ├── synthid/
│   │   ├── __init__.py
│   │   ├── synthid.py
│   │   └── detector.py
│   ├── sweet/
│   │   ├── __init__.py
│   │   └── sweet.py
│   ├── upv/
│   │   ├── __init__.py
│   │   ├── upv.py
│   │   └── network_model.py
│   ├── ewd/
│   │   ├── __init__.py
│   │   └── ewd.py
│   ├── unbiased/
│   │   ├── __init__.py
│   │   ├── unbiased.py
│   │   └── strategy.py
│   ├── exp_edit/
│   │   ├── __init__.py
│   │   ├── exp_edit.py
│   │   └── mersenne.py
│   ├── its_edit/
│   │   ├── __init__.py
│   │   ├── its_edit.py
│   │   └── mersenne.py
│   └── exp_gumbel/
│       ├── __init__.py
│       └── exp_gumbel.py
├── config/
│   ├── __init__.py          # Exports ConfigLoader, ModelConfig, BaseAlgorithmConfig
│   ├── loader.py            # ConfigLoader
│   └── model_config.py      # ModelConfig
├── detection/
│   ├── __init__.py          # Exports DetectionResult
│   └── result.py            # DetectionResult dataclass
├── evaluation/
│   ├── __init__.py
│   ├── pipelines/
│   │   ├── __init__.py
│   │   ├── detection.py     # DetectionPipeline
│   │   └── quality.py       # QualityPipeline
│   ├── editors/
│   │   ├── __init__.py
│   │   ├── base.py          # BaseTextEditor
│   │   ├── word_deletion.py
│   │   ├── synonym_substitution.py
│   │   ├── truncate.py
│   │   └── back_translation.py
│   ├── analyzers/
│   │   ├── __init__.py
│   │   ├── base.py          # BaseQualityAnalyzer
│   │   ├── ppl.py           # PPLCalculator
│   │   ├── diversity.py     # LogDiversityAnalyzer
│   │   └── bleu.py          # BLEUCalculator
│   ├── metrics/
│   │   ├── __init__.py
│   │   └── success_rate.py  # DynamicThresholdSuccessRateCalculator
│   └── datasets/
│       ├── __init__.py
│       ├── base.py          # BaseDataset
│       └── c4.py            # C4Dataset
├── utils/
│   ├── __init__.py
│   └── helpers.py
└── exceptions.py            # All custom exceptions
```

### `pyproject.toml` Key Fields

```toml
[project]
name = "llmuuid"
version = "0.1.0"
description = "LLM watermarking library for embedding and detecting statistical watermarks"
requires-python = ">=3.10"
dependencies = [
    "torch>=2.0",
    "transformers>=4.30",
    "scipy>=1.10",
    "numpy>=1.24",
    "nltk>=3.8",
    "sentence-transformers>=2.2",
    "sacrebleu>=2.3",
]

[project.optional-dependencies]
dev = ["pytest>=7.0", "hypothesis>=6.0", "pytest-cov"]
```

