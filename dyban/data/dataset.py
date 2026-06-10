import os
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch_geometric.datasets import JODIEDataset
from torch_geometric.transforms import BaseTransform

from .temporal_data import TemporalData

from ..behavior.stats import BehaviorStatsExtractor
from ..behavior.stream import TemporalEdgeStream


class TemporalSplit(BaseTransform):
    def __init__(
        self,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        train_ratio: Optional[float] = None,
        key: Optional[str] = "t",
    ):
        self.key = key
        if train_ratio is not None:
            self.val_ratio = val_ratio
            self.test_ratio = max(0.0, 1.0 - train_ratio - val_ratio)
        else:
            self.val_ratio = val_ratio
            self.test_ratio = test_ratio

    def forward(self, data):
        t = data[self.key].sort().values
        val_time, test_time = np.quantile(
            t.cpu().numpy(),
            [1.0 - self.val_ratio - self.test_ratio, 1.0 - self.test_ratio],
        )
        data.train_mask = data[self.key] < val_time
        data.val_mask = torch.logical_and(
            data[self.key] >= val_time, data[self.key] < test_time
        )
        data.test_mask = data[self.key] >= test_time
        return data

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(train={1.0 -self.val_ratio -self.test_ratio :.2f}, val={self.val_ratio}, test={self.test_ratio :.2f})"


def process_amazon(root):
    path = f"{root}/Reviews.csv"
    num_vote = 10

    df = pd.read_csv(path, delimiter=",")
    selected_columns = [
        "ProductId",
        "UserId",
        "HelpfulnessNumerator",
        "HelpfulnessDenominator",
        "Time",
    ]
    df = df[selected_columns]

    df["label"] = 2
    df["HelpfulnessRatio"] = df["HelpfulnessNumerator"] / df["HelpfulnessDenominator"]
    df["HelpfulnessRatio"] = df["HelpfulnessRatio"].fillna(0)
    df.loc[
        (df["HelpfulnessDenominator"] >= num_vote) & (df["HelpfulnessRatio"] >= 0.75),
        "label",
    ] = 0
    df.loc[
        (df["HelpfulnessDenominator"] >= num_vote) & (df["HelpfulnessRatio"] <= 0.25),
        "label",
    ] = 1
    df["label"] = df["label"].astype("float")

    df["idx"] = df.index + 1
    df = df[["UserId", "ProductId", "Time", "label", "idx"]]
    uid, uid_idx = np.unique(df["UserId"], return_inverse=True)
    pid, pid_idx = np.unique(df["ProductId"], return_inverse=True)
    num_u, num_p, nnodes = len(uid), len(pid), len(uid) + len(pid)
    df["UserId"] = uid_idx + 1
    df["ProductId"] = pid_idx + num_u + 1
    df.rename(columns={"UserId": "u", "ProductId": "i", "Time": "ts"}, inplace=True)
    df = df.sort_values(by="ts", ascending=True).reset_index(drop=True)
    df["idx"] = df.index + 1

    if not os.path.exists(f"{root}/amazon"):
        os.makedirs(f"{root}/amazon")
    df.to_csv(f"{root}/amazon/ml_amazon.csv")
    nnode = len(uid) + len(pid)
    nedge = len(df)
    node_feat = np.zeros((nnode + 1, 172))
    edge_feat = np.zeros((nedge + 1, 172))
    np.save(f"{root}/amazon/ml_amazon_node.npy", node_feat)
    np.save(f"{root}/amazon/ml_amazon.npy", edge_feat)
    print(f"num_u:{num_u}, num_p:{num_p}, num_nodes:{nnodes}, num_edges:{len (df)}")


def _select_behavior_features(
    stats_features: np.ndarray, feature_source: str
) -> np.ndarray:
    if feature_source == "stats":
        return stats_features.astype(np.float32)
    if feature_source == "stats6":
        selected_indices = np.asarray([0, 1, 2, 3, 4, 9], dtype=np.int64)
        return stats_features[:, selected_indices].astype(np.float32)
    raise ValueError(f"Unsupported behavior feature source: {feature_source}")


def _build_behavior_signals(
    data: TemporalData,
    feature_source: str = "stats6",
    root: str = "data",
    dataset: str = "",
) -> torch.Tensor:
    cache_path = os.path.join(
        root, "precomputed", f"{dataset}_{feature_source}_raw_behavior.npy"
    )

    if os.path.exists(cache_path):
        behavior_features = np.load(cache_path)
    else:
        extractor = BehaviorStatsExtractor()
        stream = TemporalEdgeStream(
            sources=data.src.cpu().numpy(),
            destinations=data.dst.cpu().numpy(),
            timestamps=data.t.cpu().numpy(),
        )
        stats_features, _ = extractor.transform_stream(
            stream, include_edge_features=False
        )
        behavior_features = _select_behavior_features(
            stats_features=stats_features, feature_source=feature_source
        )
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        np.save(cache_path, behavior_features)

    train_mask = data.train_mask.cpu().numpy().astype(bool)
    train_features = behavior_features[train_mask]
    mean = train_features.mean(axis=0, keepdims=True)
    std = train_features.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    behavior_features = (behavior_features - mean) / std
    return torch.from_numpy(behavior_features.astype(np.float32))


def load_dataset(
    dataset,
    val_ratio=0.15,
    test_ratio=0.15,
    train_ratio=None,
    zero_edge=False,
    root="data",
    use_behavior_msg: bool = False,
    behavior_feature_source: str = "stats6",
):
    def _load_preprocessed_jodie(dataset_name: str):
        csv_candidates = [
            f"{root}/ml_{dataset_name}.csv",
            f"{root}/{dataset_name}/ml_{dataset_name}.csv",
        ]
        edge_candidates = [
            f"{root}/ml_{dataset_name}.npy",
            f"{root}/{dataset_name}/ml_{dataset_name}.npy",
        ]
        node_candidates = [
            f"{root}/ml_{dataset_name}_node.npy",
            f"{root}/{dataset_name}/ml_{dataset_name}_node.npy",
        ]

        csv_path = next((path for path in csv_candidates if os.path.exists(path)), None)
        edge_path = next(
            (path for path in edge_candidates if os.path.exists(path)), None
        )
        node_path = next(
            (path for path in node_candidates if os.path.exists(path)), None
        )
        if csv_path is None:
            raise FileNotFoundError(
                f"Cannot find preprocessed dataset CSV under: {csv_candidates}"
            )

        graph_df = pd.read_csv(csv_path)
        row = torch.from_numpy(graph_df.u.values).to(torch.long)
        col = torch.from_numpy(graph_df.i.values).to(torch.long)
        edge_index = torch.stack([row, col], dim=0) - 1
        labels = torch.from_numpy(graph_df.label.values).to(torch.float)
        stamps = torch.from_numpy(graph_df.ts.values).long()
        num_nodes = int(edge_index.max().item()) + 1

        data = TemporalData(
            src=edge_index[0],
            dst=edge_index[1],
            t=stamps,
            y=labels,
            num_nodes=num_nodes,
        )
        data = TemporalSplit(
            val_ratio=val_ratio, test_ratio=test_ratio, train_ratio=train_ratio
        )(data)

        if node_path is not None:
            node_feat = np.load(node_path)
            selected_node_feat = (
                node_feat
                if node_feat.shape[0] == num_nodes
                else node_feat[1 : num_nodes + 1]
            )
            data.x = torch.from_numpy(selected_node_feat).to(torch.float)
        else:
            data.x = torch.zeros(data.num_nodes, 1)

        if zero_edge or edge_path is None:
            data.msg = torch.zeros(data.num_events, 1)
        else:
            edge_feat = np.load(edge_path)
            selected_edge_feat = (
                edge_feat
                if edge_feat.shape[0] == data.num_events
                else edge_feat[1 : data.num_events + 1]
            )
            data.msg = torch.from_numpy(selected_edge_feat).to(torch.float)
        return data

    if "amazon" in dataset:
        path = f"{root}/{dataset}/ml_amazon.csv"
        if not os.path.exists(path):
            process_amazon(root)
        graph_df = pd.read_csv(f"{root}/{dataset}/ml_amazon.csv")
        row = torch.from_numpy(graph_df.u.values).to(torch.long)
        col = torch.from_numpy(graph_df.i.values).to(torch.long)
        edge_index = torch.stack([row, col], dim=0) - 1
        labels = torch.from_numpy(graph_df.label.values).to(torch.float)
        t = torch.from_numpy(graph_df.ts.values).long()
        num_nodes = edge_index.max().item() + 1
        data = TemporalData(
            src=edge_index[0], dst=edge_index[1], t=t, y=labels, num_nodes=num_nodes
        )
        data = TemporalSplit(
            val_ratio=val_ratio, test_ratio=test_ratio, train_ratio=train_ratio
        )(data)
        data.x = torch.zeros(data.num_nodes, 1)
        data.msg = torch.zeros(data.num_events, 1)
    elif dataset in ["otc", "alpha"]:
        candidate_paths = [
            f"{root}/bitcoin{dataset}.csv",
            f"{root}/ml_bitcoin{dataset}.csv",
        ]
        graph_path = next(
            (path for path in candidate_paths if os.path.exists(path)), None
        )
        if graph_path is None:
            raise FileNotFoundError(
                f"Cannot find bitcoin dataset under: {candidate_paths}"
            )
        graph_df = pd.read_csv(graph_path)
        row = torch.from_numpy(graph_df.u.values).to(torch.long)
        col = torch.from_numpy(graph_df.i.values).to(torch.long)
        edge_index = torch.stack([row, col], dim=0) - 1
        labels = torch.from_numpy(graph_df.label.values).to(torch.float)
        t = torch.from_numpy(graph_df.ts.values).long()
        num_nodes = edge_index.max().item() + 1
        data = TemporalData(
            src=edge_index[0], dst=edge_index[1], t=t, y=labels, num_nodes=num_nodes
        )
        data = TemporalSplit(
            val_ratio=val_ratio, test_ratio=test_ratio, train_ratio=train_ratio
        )(data)
        data.x = torch.zeros(data.num_nodes, 1)
        data.msg = torch.zeros(data.num_events, 1)
    elif dataset in ["wikipedia", "reddit", "mooc"]:
        csv_candidates = [
            f"{root}/ml_{dataset}.csv",
            f"{root}/{dataset}/ml_{dataset}.csv",
        ]
        if any(os.path.exists(path) for path in csv_candidates):
            data = _load_preprocessed_jodie(dataset)
        else:
            data = JODIEDataset(
                root=f"{root}/",
                name=dataset,
                transform=TemporalSplit(
                    val_ratio=val_ratio, test_ratio=test_ratio, train_ratio=train_ratio
                ),
            )[0]
            data = TemporalData(**data.to_dict())
            data.x = torch.zeros(data.num_nodes, 1)
            if zero_edge:
                data.msg = torch.zeros(data.num_events, 1)
    else:
        data = JODIEDataset(
            root=f"{root}/",
            name=dataset,
            transform=TemporalSplit(
                val_ratio=val_ratio, test_ratio=test_ratio, train_ratio=train_ratio
            ),
        )[0]
        data = TemporalData(**data.to_dict())
        data.x = torch.zeros(data.num_nodes, 1)
        if zero_edge:
            data.msg = torch.zeros(data.num_events, 1)

    if use_behavior_msg:
        data.behavior_msg = _build_behavior_signals(
            data, feature_source=behavior_feature_source, root=root, dataset=dataset
        )
    else:
        data.behavior_msg = torch.zeros(data.num_events, 1)

    print("=" * 20, "Data statistics", "=" * 20)
    print(f"Name: {dataset}")
    print(f"Number of nodes: {data.num_nodes}")
    print(f"Number of edges: {data.num_events}")
    print(f"Number of node features: {data.x.size (1)}")
    print(f"Number of edge features: {data.msg.size (1)}")
    print(f"Number of behavior features: {data.behavior_msg.size (1)}")
    num_lbl = (data.y != 2).sum().item()
    num_abn = (data.y == 1).sum().item()
    print(f"Number of anomalies: {num_abn /num_lbl :.3%}")
    return data
