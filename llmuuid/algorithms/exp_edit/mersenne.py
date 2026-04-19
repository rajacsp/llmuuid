"""Mersenne Twister RNG implementation for EXPEdit algorithm."""

from __future__ import annotations


class MersenneRNG:
    """Mersenne Twister pseudo-random number generator.

    A pure-Python implementation used by the EXPEdit and ITSEdit algorithms
    to generate deterministic random sequences from a given seed.
    """

    def __init__(self, seed: int = 42) -> None:
        self.state = [0] * 624
        self.f = 1812433253
        self.m = 397
        self.u = 11
        self.s = 7
        self.b = 0x9D2C5680
        self.t = 15
        self.c = 0xEFC60000
        self.l = 18
        self.index = 624
        self.lower_mask = (1 << 31) - 1
        self.upper_mask = 1 << 31

        self.state[0] = seed
        for i in range(1, 624):
            self.state[i] = self._int_32(
                self.f * (self.state[i - 1] ^ (self.state[i - 1] >> 30)) + i
            )

    def twist(self) -> None:
        """Generate the next 624 values in the series."""
        for i in range(624):
            temp = self._int_32(
                (self.state[i] & self.upper_mask)
                + (self.state[(i + 1) % 624] & self.lower_mask)
            )
            temp_shift = temp >> 1
            if temp % 2 != 0:
                temp_shift = temp_shift ^ 0x9908B0DF
            self.state[i] = self.state[(i + self.m) % 624] ^ temp_shift
        self.index = 0

    def _int_32(self, number: int) -> int:
        """Truncate to 32-bit integer."""
        return int(0xFFFFFFFF & number)

    def randint(self) -> int:
        """Return a random 32-bit integer."""
        if self.index >= 624:
            self.twist()
        y = self.state[self.index]
        y = y ^ (y >> self.u)
        y = y ^ ((y << self.s) & self.b)
        y = y ^ ((y << self.t) & self.c)
        y = y ^ (y >> self.l)
        self.index += 1
        return self._int_32(y)

    def rand(self) -> float:
        """Return a random float in [0, 1)."""
        return self.randint() * (1.0 / 4294967296.0)

    def randperm(self, n: int) -> list[int]:
        """Return a random permutation of ``range(n)`` via Fisher-Yates shuffle."""
        p = list(range(n))
        for i in range(n - 1, 0, -1):
            j = self.randint() % i
            p[i], p[j] = p[j], p[i]
        return p
