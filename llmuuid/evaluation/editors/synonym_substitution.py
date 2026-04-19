"""Synonym substitution text editor for robustness testing."""

import random

import nltk
from nltk.corpus import wordnet

from llmuuid.evaluation.editors.base import BaseTextEditor

# Ensure wordnet data is available
nltk.download("wordnet", quiet=True)


class SynonymSubstitution(BaseTextEditor):
    """Replace a fraction of words with WordNet synonyms.

    Args:
        ratio: Fraction of words to replace (0.0 to 1.0).
    """

    def __init__(self, ratio: float) -> None:
        self.ratio = ratio

    def edit(self, text: str, reference: str | None = None) -> str:
        """Randomly replace words with synonyms from WordNet."""
        words = text.split()
        num_words = len(words)
        if num_words == 0:
            return text

        # Cache synonyms and find replaceable word indices
        word_synonyms: dict[str, list] = {}
        replaceable_indices: list[int] = []

        for i, word in enumerate(words):
            if word not in word_synonyms:
                synsets = [s for s in wordnet.synsets(word) if len(s.lemmas()) > 1]
                word_synonyms[word] = synsets
            if word_synonyms[word]:
                replaceable_indices.append(i)

        num_to_replace = min(int(self.ratio * num_words), len(replaceable_indices))

        if num_to_replace > 0:
            indices_to_replace = random.sample(replaceable_indices, num_to_replace)
            for i in indices_to_replace:
                synsets = word_synonyms[words[i]]
                chosen_syn = random.choice(synsets)
                new_word = random.choice(chosen_syn.lemmas()[1:]).name().replace("_", " ")
                words[i] = new_word

        return " ".join(words)
