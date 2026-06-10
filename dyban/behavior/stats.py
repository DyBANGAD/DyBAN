from __future__ import annotations

from collections import defaultdict

import numpy as np

from .stream import TemporalEdgeStream


class BehaviorStatsExtractor:

    def transform_stream(
        self,
        data: TemporalEdgeStream,
        include_edge_features: bool = True,
        max_edge_feature_dim: int | None = None,
    ) -> tuple[np.ndarray, list[str]]:
        stats = self.transform(
            sources=data.sources,
            destinations=data.destinations,
            timestamps=data.timestamps,
        )

        feature_names = list(stats.keys())
        feature_blocks = [stats[name][:, None] for name in feature_names]

        if include_edge_features and data.edge_features is not None:
            edge_features = data.edge_features
            if max_edge_feature_dim is not None:
                edge_features = edge_features[:, :max_edge_feature_dim]

            feature_blocks.append(edge_features)
            feature_names.extend(
                [f"edge_feat_{idx}" for idx in range(edge_features.shape[1])]
            )

        features = np.concatenate(feature_blocks, axis=1).astype(np.float32)
        return features, feature_names

    def extract_time_delta_matrix(
        self,
        data: TemporalEdgeStream,
    ) -> tuple[np.ndarray, list[str]]:
        stats = self._compute_statistics(
            sources=data.sources,
            destinations=data.destinations,
            timestamps=data.timestamps,
        )
        time_feature_names = ["src_delta_raw", "dst_delta_raw", "pair_delta_raw"]
        time_matrix = np.stack(
            [stats[name] for name in time_feature_names], axis=1
        ).astype(np.float32)
        return time_matrix, time_feature_names

    def transform(
        self,
        sources: np.ndarray,
        destinations: np.ndarray,
        timestamps: np.ndarray,
    ) -> dict[str, np.ndarray]:
        stats = self._compute_statistics(sources, destinations, timestamps)
        return {
            "src_recency": stats["src_recency"],
            "dst_recency": stats["dst_recency"],
            "pair_recency": stats["pair_recency"],
            "src_activity": stats["src_activity"],
            "dst_activity": stats["dst_activity"],
            "src_partner_diversity": stats["src_partner_diversity"],
            "dst_partner_diversity": stats["dst_partner_diversity"],
            "src_repeat_partner_ratio": stats["src_repeat_partner_ratio"],
            "dst_repeat_partner_ratio": stats["dst_repeat_partner_ratio"],
            "pair_count_before": stats["pair_count_before"],
            "src_interarrival_change": stats["src_interarrival_change"],
            "dst_interarrival_change": stats["dst_interarrival_change"],
        }

    def _compute_statistics(
        self,
        sources: np.ndarray,
        destinations: np.ndarray,
        timestamps: np.ndarray,
    ) -> dict[str, np.ndarray]:
        last_seen = defaultdict(float)
        last_pair_seen = defaultdict(float)
        prev_delta = defaultdict(float)
        degree_count = defaultdict(int)
        pair_count = defaultdict(int)
        partner_sets = defaultdict(set)
        repeated_partner_count = defaultdict(int)

        src_recency = np.zeros(len(sources), dtype=np.float32)
        dst_recency = np.zeros(len(sources), dtype=np.float32)
        pair_recency = np.zeros(len(sources), dtype=np.float32)
        src_activity = np.zeros(len(sources), dtype=np.float32)
        dst_activity = np.zeros(len(sources), dtype=np.float32)
        src_partner_diversity = np.zeros(len(sources), dtype=np.float32)
        dst_partner_diversity = np.zeros(len(sources), dtype=np.float32)
        src_repeat_partner_ratio = np.zeros(len(sources), dtype=np.float32)
        dst_repeat_partner_ratio = np.zeros(len(sources), dtype=np.float32)
        pair_count_before = np.zeros(len(sources), dtype=np.float32)
        src_interarrival_change = np.zeros(len(sources), dtype=np.float32)
        dst_interarrival_change = np.zeros(len(sources), dtype=np.float32)
        src_delta_raw = np.zeros(len(sources), dtype=np.float32)
        dst_delta_raw = np.zeros(len(sources), dtype=np.float32)
        pair_delta_raw = np.zeros(len(sources), dtype=np.float32)

        for idx, (src, dst, ts) in enumerate(zip(sources, destinations, timestamps)):
            pair_key = (int(src), int(dst))

            src_delta = float(ts - last_seen[src]) if last_seen[src] else 0.0
            dst_delta = float(ts - last_seen[dst]) if last_seen[dst] else 0.0
            pair_delta = (
                float(ts - last_pair_seen[pair_key])
                if last_pair_seen[pair_key]
                else 0.0
            )

            src_delta_raw[idx] = max(src_delta, 0.0)
            dst_delta_raw[idx] = max(dst_delta, 0.0)
            pair_delta_raw[idx] = max(pair_delta, 0.0)

            src_recency[idx] = np.log1p(max(src_delta, 0.0))
            dst_recency[idx] = np.log1p(max(dst_delta, 0.0))
            pair_recency[idx] = np.log1p(max(pair_delta, 0.0))

            src_activity[idx] = np.log1p(float(degree_count[src]))
            dst_activity[idx] = np.log1p(float(degree_count[dst]))
            src_partner_diversity[idx] = np.log1p(float(len(partner_sets[src])))
            dst_partner_diversity[idx] = np.log1p(float(len(partner_sets[dst])))
            pair_count_before[idx] = np.log1p(float(pair_count[pair_key]))

            src_repeat_partner_ratio[idx] = float(repeated_partner_count[src]) / max(
                float(degree_count[src]), 1.0
            )
            dst_repeat_partner_ratio[idx] = float(repeated_partner_count[dst]) / max(
                float(degree_count[dst]), 1.0
            )

            if prev_delta[src] > 0.0 and src_delta > 0.0:
                src_interarrival_change[idx] = np.log1p(
                    abs(src_delta - prev_delta[src])
                )
            if prev_delta[dst] > 0.0 and dst_delta > 0.0:
                dst_interarrival_change[idx] = np.log1p(
                    abs(dst_delta - prev_delta[dst])
                )

            if dst in partner_sets[src]:
                repeated_partner_count[src] += 1
            if src in partner_sets[dst]:
                repeated_partner_count[dst] += 1

            partner_sets[src].add(int(dst))
            partner_sets[dst].add(int(src))

            last_seen[src] = float(ts)
            last_seen[dst] = float(ts)
            last_pair_seen[pair_key] = float(ts)

            if src_delta > 0.0:
                prev_delta[src] = src_delta
            if dst_delta > 0.0:
                prev_delta[dst] = dst_delta

            degree_count[src] += 1
            degree_count[dst] += 1
            pair_count[pair_key] += 1

        return {
            "src_delta_raw": src_delta_raw,
            "dst_delta_raw": dst_delta_raw,
            "pair_delta_raw": pair_delta_raw,
            "src_recency": src_recency,
            "dst_recency": dst_recency,
            "pair_recency": pair_recency,
            "src_activity": src_activity,
            "dst_activity": dst_activity,
            "src_partner_diversity": src_partner_diversity,
            "dst_partner_diversity": dst_partner_diversity,
            "src_repeat_partner_ratio": src_repeat_partner_ratio,
            "dst_repeat_partner_ratio": dst_repeat_partner_ratio,
            "pair_count_before": pair_count_before,
            "src_interarrival_change": src_interarrival_change,
            "dst_interarrival_change": dst_interarrival_change,
        }
