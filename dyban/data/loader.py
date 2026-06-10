import os
from typing import List, Optional

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torch_geometric.utils import index_sort
from torch_geometric.utils.sparse import index2ptr
from tqdm import tqdm

from .temporal_data import TemporalData


class EventLoader(DataLoader):

    def __init__(
        self,
        data: TemporalData,
        num_neighbors: List[int],
        input_events: Optional[Tensor] = None,
        input_time: Optional[Tensor] = None,
        batch_size: int = 1,
        replace: bool = False,
        context_sampling: str = "random",
        context_time_weight: float = 1.0,
        context_node_weight: float = 2.0,
        context_pair_weight: float = 3.0,
        **kwargs,
    ):

        if input_events is None:
            src = data.src
            input_events = torch.arange(src.size(0), device=src.device)
            input_time = data.t if input_time is None else input_time
        else:
            input_time = data.t[input_events] if input_time is None else input_time
            if input_events.dtype == torch.bool:
                assert input_events.dim() == 1
                input_events = input_events.nonzero().view(-1)

        if not isinstance(input_events, list):
            input_events = [input_events]

        if not isinstance(input_time, list):
            input_time = [input_time]

        assert len(input_events) == len(input_time)
        for i in range(1, len(input_events)):
            assert input_events[i].size() == input_events[0].size()
            assert input_time[i].size() == input_time[0].size()

        self.num_neighbors = num_neighbors

        dataset = EventBasedSamplingDataset(
            data,
            nodes_or_events=input_events,
            input_time=input_time,
            num_neighbors=num_neighbors,
            replace=replace,
            context_sampling=context_sampling,
            context_time_weight=context_time_weight,
            context_node_weight=context_node_weight,
            context_pair_weight=context_pair_weight,
        )
        super().__init__(
            dataset=dataset, batch_size=batch_size, collate_fn=Collater(data), **kwargs
        )

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.num_neighbors})"


class NodeLoader(DataLoader):

    def __init__(
        self,
        data: TemporalData,
        num_neighbors: List[int],
        input_nodes: Tensor,
        input_time: Tensor,
        batch_size: int = 1,
        replace: bool = False,
        context_sampling: str = "random",
        context_time_weight: float = 1.0,
        context_node_weight: float = 2.0,
        context_pair_weight: float = 3.0,
        **kwargs,
    ):

        if not isinstance(input_nodes, list):
            input_nodes = [input_nodes]

        if not isinstance(input_time, list):
            input_time = [input_time]

        assert len(input_nodes) == len(input_time)
        for i in range(1, len(input_nodes)):
            assert input_nodes[i].size() == input_nodes[0].size()
            assert input_time[i].size() == input_time[0].size()

        self.num_neighbors = num_neighbors

        dataset = NodeBasedSamplingDataset(
            data,
            nodes_or_events=input_nodes,
            input_time=input_time,
            num_neighbors=num_neighbors,
            replace=replace,
            context_sampling=context_sampling,
            context_time_weight=context_time_weight,
            context_node_weight=context_node_weight,
            context_pair_weight=context_pair_weight,
        )
        super().__init__(
            dataset=dataset, batch_size=batch_size, collate_fn=Collater(data), **kwargs
        )

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.num_neighbors})"


class SamplingDataset(Dataset):
    def __init__(
        self,
        data: TemporalData,
        num_neighbors: List[int],
        nodes_or_events: Optional[Tensor] = None,
        input_time: Optional[Tensor] = None,
        replace: bool = False,
        context_sampling: str = "random",
        context_time_weight: float = 1.0,
        context_node_weight: float = 2.0,
        context_pair_weight: float = 3.0,
    ):
        super().__init__()
        src, perm = index_sort(data.src, max_value=data.num_nodes)
        rowptr = index2ptr(src, data.num_nodes)
        self.src_time = data.t[perm]
        self.perm = perm
        self.rowptr = rowptr

        self.nodes_or_events = nodes_or_events
        self.input_time = input_time
        self.data = data
        self.num_neighbors = num_neighbors
        self.replace = replace
        self.context_sampling = context_sampling
        self.context_time_weight = context_time_weight
        self.context_node_weight = context_node_weight
        self.context_pair_weight = context_pair_weight

    def subgraph_events(
        self,
        root: int,
        time: float,
        anchor_src: Optional[int] = None,
        anchor_dst: Optional[int] = None,
        anchor_time: Optional[float] = None,
    ):
        root = [root]
        time = [time]
        event_ids = []
        if anchor_time is None:
            anchor_time = time[0]
        for num_neighbors in self.num_neighbors:
            event_id = self.sample(
                root,
                time,
                num_neighbors,
                anchor_src=anchor_src,
                anchor_dst=anchor_dst,
                anchor_time=anchor_time,
            )
            if len(event_id) == 0:

                break
            root = self.data.dst[event_id]
            event_ids.append(event_id)
            time = self.data.t[event_id]
        if len(event_ids) > 0:
            event_ids = torch.cat(event_ids, dim=0)
        else:
            event_ids = torch.empty(0, dtype=torch.long)
        return event_ids

    def sample(
        self,
        src,
        time,
        num_neighbors,
        anchor_src: Optional[int] = None,
        anchor_dst: Optional[int] = None,
        anchor_time: Optional[float] = None,
    ):
        event_ids = []

        rowptr = self.rowptr
        perm = self.perm
        src_time = self.src_time

        for root, root_time in zip(src, time):
            event_id = self.sample_from_ptr(root, rowptr, perm, root_time, src_time)
            num_events = event_id.size(0)
            if num_events == 0:
                continue
            if num_neighbors < 0:
                ...
            else:
                if self.context_sampling == "event_topk":
                    ranked_event_id = self.rank_event_context(
                        event_id,
                        anchor_src=anchor_src,
                        anchor_dst=anchor_dst,
                        anchor_time=anchor_time,
                    )
                    if num_neighbors <= num_events or not self.replace:
                        event_id = ranked_event_id[:num_neighbors]
                    else:
                        random_sampled = torch.randint(
                            0, num_events, size=(num_neighbors - num_events,)
                        )
                        event_id = torch.cat(
                            [ranked_event_id, ranked_event_id[random_sampled]],
                            dim=0,
                        )
                else:
                    if num_neighbors <= num_events or not self.replace:
                        random_samples = torch.randperm(num_events)[:num_neighbors]
                        event_id = event_id[random_samples]
                    else:
                        random_sampled = torch.randint(
                            0, num_events, size=(num_neighbors - num_events,)
                        )
                        event_id = torch.cat(
                            [event_id, event_id[random_sampled]], dim=0
                        )

            event_ids.append(event_id)

        if len(event_ids) > 0:
            event_ids = torch.cat(event_ids, dim=0)
        return event_ids

    @staticmethod
    def sample_from_ptr(root, ptr, perm, root_time, time):
        if ptr[root + 1] == ptr[root]:
            return ptr.new_empty(0)
        slice_ = slice(ptr[root], ptr[root + 1])
        mask = time[slice_] <= root_time
        event_id = perm[slice_][mask]
        return event_id

    def rank_event_context(
        self,
        event_id: Tensor,
        anchor_src: Optional[int],
        anchor_dst: Optional[int],
        anchor_time: Optional[float],
    ) -> Tensor:
        if event_id.numel() == 0:
            return event_id

        event_src = self.data.src[event_id]
        event_dst = self.data.dst[event_id]
        event_time = self.data.t[event_id].to(torch.float)

        if anchor_time is None:
            anchor_time = float(event_time.max().item())
        if not torch.is_tensor(anchor_time):
            anchor_time = event_time.new_full((event_id.size(0),), float(anchor_time))
        else:
            anchor_time = anchor_time.to(event_time.device, dtype=event_time.dtype)
            if anchor_time.numel() == 1:
                anchor_time = anchor_time.expand(event_id.size(0))

        time_score = -torch.log1p((anchor_time - event_time).clamp_min(0.0))

        node_score = torch.zeros_like(time_score)
        if anchor_src is not None:
            node_score = node_score + (event_src == anchor_src).to(time_score.dtype)
            node_score = node_score + (event_dst == anchor_src).to(time_score.dtype)
        if anchor_dst is not None:
            node_score = node_score + (event_src == anchor_dst).to(time_score.dtype)
            node_score = node_score + (event_dst == anchor_dst).to(time_score.dtype)

        pair_score = torch.zeros_like(time_score)
        if anchor_src is not None and anchor_dst is not None:
            pair_score = ((event_src == anchor_src) & (event_dst == anchor_dst)).to(
                time_score.dtype
            )

        score = (
            self.context_time_weight * time_score
            + self.context_node_weight * node_score
            + self.context_pair_weight * pair_score
        )
        rank = torch.argsort(score, descending=True)
        return event_id[rank]

    def __len__(self) -> int:
        return self.nodes_or_events[0].size(0)

    def __getitem__(self, index: int) -> Tensor:
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.num_neighbors})"


class EventBasedSamplingDataset(SamplingDataset):
    def __getitem__(self, index: int) -> Tensor:
        event_ids = []
        num_trials = len(self.nodes_or_events)
        for i in range(num_trials):
            time = self.input_time[i][index]
            index = self.nodes_or_events[i][index]
            root = self.data.src[index]
            dst = self.data.dst[index]
            index = index.unsqueeze(0)
            event_id = self.subgraph_events(
                root=root,
                time=time,
                anchor_src=root,
                anchor_dst=dst,
                anchor_time=time,
            )
            event_id = torch.cat([index, event_id])
            event_ids.append(event_id)
        return event_ids


class NodeBasedSamplingDataset(SamplingDataset):
    def __getitem__(self, index: int) -> Tensor:
        event_ids = []
        num_trials = len(self.nodes_or_events)
        for i in range(num_trials):
            time = self.input_time[i][index]
            root = self.nodes_or_events[i][index]
            event_id = self.subgraph_events(
                root=root,
                time=time,
                anchor_src=root,
                anchor_dst=None,
                anchor_time=time,
            )
            event_ids.append(event_id)
        return event_ids


class Collater:
    def __init__(self, data):
        self.data = data

    def gather(self, batch):
        root_event = []
        event_ids = []
        for event_id in batch:
            if event_id.numel() > 0:
                root_event.append(event_id[:1])
                event_ids.append(event_id[1:])
        root_event = torch.cat(root_event)
        event_ids = torch.cat(event_ids)
        event_ids = torch.cat([root_event, event_ids])
        data = self.data[event_ids]

        unique, (src, dst) = torch.unique(data.edge_index, return_inverse=True)
        data.src, data.dst = src, dst

        for key, val in data.stores[0].items():
            if key in ["n_id", "e_id", "input_id"]:
                continue
            if data.is_node_attr(key, val):
                data[key] = val[unique]

        data.n_id = unique
        data.e_id = event_ids
        data.input_id = root_event
        data.batch_size = root_event.size(0)
        return data

    def __call__(self, batch):
        first_batch = batch[0]
        outs = []
        for i in range(len(first_batch)):
            outs.append(self.gather([b[i] for b in batch]))
        if len(outs) == 1:
            (outs,) = outs
        return outs


class PrecomputedSamplingDataset(Dataset):

    def __init__(self, event_id_lists: List[List[Tensor]]):
        self.event_id_lists = event_id_lists

    def __len__(self) -> int:
        return len(self.event_id_lists)

    def __getitem__(self, index: int):
        return self.event_id_lists[index]


class PrecomputedEventLoader(DataLoader):

    def __init__(
        self,
        data: TemporalData,
        num_neighbors: List[int],
        input_events: Optional[Tensor] = None,
        input_time: Optional[Tensor] = None,
        batch_size: int = 1,
        replace: bool = False,
        context_sampling: str = "random",
        context_time_weight: float = 1.0,
        context_node_weight: float = 2.0,
        context_pair_weight: float = 3.0,
        cache_path: Optional[str] = None,
        **kwargs,
    ):
        if input_events is None:
            src = data.src
            input_events = torch.arange(src.size(0), device=src.device)
            input_time = data.t if input_time is None else input_time
        else:
            input_time = data.t[input_events] if input_time is None else input_time
            if input_events.dtype == torch.bool:
                assert input_events.dim() == 1
                input_events = input_events.nonzero().view(-1)

        if not isinstance(input_events, list):
            input_events = [input_events]
        if not isinstance(input_time, list):
            input_time = [input_time]

        self.num_neighbors = num_neighbors

        engine = EventBasedSamplingDataset(
            data,
            nodes_or_events=input_events,
            input_time=input_time,
            num_neighbors=num_neighbors,
            replace=replace,
            context_sampling=context_sampling,
            context_time_weight=context_time_weight,
            context_node_weight=context_node_weight,
            context_pair_weight=context_pair_weight,
        )

        event_id_lists = None
        if cache_path is not None and os.path.exists(cache_path):
            event_id_lists = torch.load(
                cache_path, map_location="cpu", weights_only=False
            )
        if event_id_lists is None:
            event_id_lists = self._precompute(engine, len(engine))
            if cache_path is not None:
                os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
                torch.save(event_id_lists, cache_path)

        dataset = PrecomputedSamplingDataset(event_id_lists)
        super().__init__(
            dataset=dataset, batch_size=batch_size, collate_fn=Collater(data), **kwargs
        )

    @staticmethod
    def _precompute(engine, total: int) -> List[List[Tensor]]:
        event_id_lists = []
        for i in tqdm(range(total), desc="Precomputing neighbors", unit="event"):
            event_id_lists.append(engine[i])
        return event_id_lists

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.num_neighbors})"
