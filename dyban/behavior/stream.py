from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TemporalEdgeStream:

    sources: np.ndarray
    destinations: np.ndarray
    timestamps: np.ndarray
    labels: np.ndarray | None = None
    edge_ids: np.ndarray | None = None
    edge_features: np.ndarray | None = None

    @property
    def num_events(self) -> int:
        return int(len(self.sources))

    @property
    def num_nodes(self) -> int:
        return int(len(set(self.sources.tolist()) | set(self.destinations.tolist())))
