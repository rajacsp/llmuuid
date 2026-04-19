"""Perplexity calculator for text quality analysis."""

import torch

from llmuuid.evaluation.analyzers.base import BaseQualityAnalyzer


class PPLCalculator(BaseQualityAnalyzer):
    """Compute perplexity of text using a specified language model.

    Perplexity measures how well a language model predicts the text.
    Lower perplexity indicates the text is more natural/expected by the model.
    """

    def __init__(self, model, tokenizer, device: str = "cuda") -> None:
        """Initialize the perplexity calculator.

        Args:
            model: The language model for perplexity calculation.
            tokenizer: The tokenizer for the language model.
            device: The device to use for computation.
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device

    def analyze(self, text: str, **kwargs) -> float:
        """Calculate the perplexity of the given text.

        Args:
            text: The input text to evaluate.

        Returns:
            The perplexity score as a float.

        Raises:
            ValueError: If the input text is empty.
        """
        if not text or not text.strip():
            raise ValueError("Perplexity cannot be computed on empty text.")

        criterion = torch.nn.CrossEntropyLoss()
        encoded_text = self.tokenizer(
            text, return_tensors="pt", add_special_tokens=False
        )["input_ids"][0].to(self.device)
        logits = self.model(
            torch.unsqueeze(encoded_text, 0), return_dict=True
        ).logits[0]
        loss = criterion(logits[:-1], encoded_text[1:])
        ppl = torch.exp(loss)
        return ppl.item()
