"""Model configuration wrapper for HuggingFace models."""


class ModelConfig:
    """Wraps the HuggingFace model, tokenizer, and generation settings.

    Args:
        model: The HuggingFace model object.
        tokenizer: The HuggingFace tokenizer object.
        vocab_size: Vocabulary size. Derived from tokenizer if not provided.
        device: Device string (default: 'cuda').
        **gen_kwargs: Additional generation keyword arguments.

    Raises:
        TypeError: If model or tokenizer is None.
    """

    def __init__(
        self,
        model,
        tokenizer,
        vocab_size: int | None = None,
        device: str = "cuda",
        **gen_kwargs,
    ):
        if model is None:
            raise TypeError("model is required and cannot be None")
        if tokenizer is None:
            raise TypeError("tokenizer is required and cannot be None")

        self.model = model
        self.tokenizer = tokenizer
        self.vocab_size = vocab_size if vocab_size is not None else len(tokenizer)
        self.device = device
        self.gen_kwargs = gen_kwargs
