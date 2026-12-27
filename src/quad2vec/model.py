"""Shared outline representation and conversion errors."""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


class TraceError(Exception):
    """The scan cannot be converted reliably."""


@dataclass
class Outline:
    points: npt.NDArray[np.float64]
    edge_directions: npt.NDArray[np.complex128]
