import argparse
import logging
import os
import os.path as osp
import sys

import torch
from tqdm import tqdm

from dyban.behavior.event_buffer import RawEventBuffer
from dyban.behavior.tempo_encoder import TEMPOEncoder
from dyban.behavior.update_gate import BehaviorUpdateGate

from dyban.data.dataset import load_dataset
from dyban.data.loader import EventLoader, PrecomputedEventLoader

from dyban.encoder.behavior_tgat import MultiScaleBehaviorTGAT, TGAT
from dyban.encoder.time_encoder import TimeEncoder

from dyban.loss.dyban_loss import BehaviorProjectionHead, DyBANLoss, DyBANScore

from dyban.memory.history import History
from dyban.memory.behavior_aware_history import BehaviorAwareHistory
from dyban.memory.microcluster_history import MicroClusterHistory

from dyban.structure.context import StructureContextTracker, StructureEncoder

from dyban.utils.measure import Measure
from dyban.utils.seed import set_seed

def _compute_behavior_repr(
    batch,
    batch_size,
    behavior_update_gate,
    behavior_projection=None,
    tempo_encoder=None,
    event_buffer=None,
    history_node_ids=None,
    dst_ids=None,
    current_struct_feat=None,
):

    if tempo_encoder is not None and event_buffer is not None:
        if history_node_ids is None:
            history_node_ids = batch.src[:batch_size]
        if dst_ids is None:
            dst_ids = batch.dst[:batch_size]
        ts, pids, ef, sf, roles, valid_mask = event_buffer.get_raw_sequence(
            history_node_ids
        )
        return tempo_encoder(
            ts,
            pids,
            ef,
            sf,
            roles,
            valid_mask,
            dst_ids=dst_ids,
            current_struct_feat=current_struct_feat,
        )

    if behavior_update_gate is None:
        return None
    behavior_msg = batch.behavior_msg[:batch_size]
    _, behavior_repr = behavior_update_gate(behavior_msg, return_behavior_repr=True)
    if behavior_projection is not None:
        behavior_repr = behavior_projection(behavior_repr)
    return behavior_repr


def _encode_with_behavior(batch, model, history, global_src, args):

    if args.model == "baseline":
        x = batch.x
        if args.use_behavior_feat:
            B = batch.batch_size
            src = batch.src[:B]
            beh_aug = torch.zeros(x.size(0), batch.behavior_msg.size(1),
                                  device=x.device, dtype=x.dtype)
            beh_aug[src] = batch.behavior_msg[:B]
            x = torch.cat([x, beh_aug], dim=-1)
        return model.encode(x, batch.edge_index, batch.t, batch.msg)

    src = batch.src[:batch.batch_size]
    idx = batch.input_id
    root_behavior = batch.behavior_msg[:batch.batch_size]

    prev_mem = history.get_history(global_src[idx])
    return model.encode(
        batch.x,
        batch.edge_index,
        batch.t,
        batch.msg,
        root_index=src,
        root_history=prev_mem,
        root_behavior=root_behavior,
    )


def _build_history_input(
    batch,
    batch_size,
    device,
    history,
    history_time_encoder,
    global_src,
    global_dst,
    idx,
    behavior_repr=None,
    structure_repr=None,
    use_behavior_history_fusion=False,
):

    if not use_behavior_history_fusion or behavior_repr is None:
        return torch.zeros(batch_size, 1, device=device)

    dst_prev_mem = history.get_history(global_dst[idx])
    last_update, last_update_valid = history.get_last_update(global_src[idx])
    src_time_delta = batch.t[:batch_size] - last_update.to(device)
    src_time_delta = torch.where(
        last_update_valid.to(device),
        src_time_delta,
        torch.zeros_like(src_time_delta),
    ).unsqueeze(1)
    src_time_delta = history_time_encoder(src_time_delta)

    parts = [dst_prev_mem, src_time_delta]
    if structure_repr is not None:
        parts.append(structure_repr)
    parts.append(behavior_repr)
    return torch.cat(parts, dim=1)


def _compute_score_components(
    stru_enc,
    cur_mem,
    prev_mem,
    beh_repr,
):
    s_n = torch.nn.functional.normalize(stru_enc, p=2, dim=1)
    c_n = torch.nn.functional.normalize(cur_mem, p=2, dim=1)
    p_n = torch.nn.functional.normalize(prev_mem, p=2, dim=1)
    b_n = torch.nn.functional.normalize(beh_repr, p=2, dim=1)

    d_stru = 1 - (s_n * c_n).sum(dim=1)
    d_his = 1 - (c_n * p_n).sum(dim=1)
    d_beh = 1 - (s_n * b_n).sum(dim=1)

    return d_stru, d_his, d_beh

def train(
    loader,
    model,
    history,
    history_time_encoder,
    behavior_update_gate,
    behavior_projection,
    structure_tracker,
    structure_encoder,
    optimizer,
    device,
    global_src,
    global_dst,
    loss_fn,
    args,
    tempo_encoder=None,
    event_buffer=None,
):
    model.train()
    history.train()
    pbar = tqdm(loader, leave=False)
    total_loss = 0.0

    score_sums = {
        "stru_sum": 0.0,
        "stru_sq_sum": 0.0,
        "his_sum": 0.0,
        "his_sq_sum": 0.0,
        "beh_sum": 0.0,
        "beh_sq_sum": 0.0,
        "count": 0,
        "stru_values": [] if args.score_mode == "madsum" else None,
        "his_values": [] if args.score_mode == "madsum" else None,
        "beh_values": [] if args.score_mode == "madsum" else None,
    }

    for batch in pbar:
        batch = batch.to(device)
        optimizer.zero_grad(set_to_none=True)

        node_repr = _encode_with_behavior(batch, model, history, global_src, args)
        src = batch.src[:batch.batch_size]
        dst = batch.dst[:batch.batch_size]
        out = node_repr[src]
        dst_out = node_repr[dst]
        current_struct = out * dst_out
        idx = batch.input_id

        behavior_repr = _compute_behavior_repr(batch, batch.batch_size, behavior_update_gate,
                                              behavior_projection, tempo_encoder, event_buffer,
                                              history_node_ids=global_src[idx],
                                              dst_ids=global_dst[idx],
                                              current_struct_feat=current_struct)

        if behavior_repr is None:
            behavior_repr = torch.zeros_like(out)

        structure_repr = None
        if args.structure_history_fusion and structure_tracker is not None:
            struct_features = structure_tracker.get_features(
                global_src[idx], global_dst[idx], out.device
            )
            structure_repr = structure_encoder(struct_features)

        raw_msg = _build_history_input(
            batch, batch.batch_size, out.device,
            history, history_time_encoder, global_src, global_dst, idx,
            behavior_repr=behavior_repr,
            structure_repr=structure_repr,
            use_behavior_history_fusion=args.behavior_history_fusion,
        )

        update_gate = None
        if behavior_update_gate is not None and args.behavior_update_gate:
            update_gate = behavior_update_gate(batch.behavior_msg[:batch.batch_size])


        cur_mem, prev_mem = history(
            raw_msg, global_src[idx],
            timestamps=batch.t[:batch.batch_size],
            update_gate=update_gate,
            residual_strength=args.behavior_update_residual,
            behavior_repr=behavior_repr,
        )

        if args.structure_history_fusion and structure_tracker is not None:
            structure_tracker.update(global_src[idx], global_dst[idx])

        d_stru, d_his, d_beh = _compute_score_components(out, cur_mem, prev_mem, behavior_repr)
        score_sums["stru_sum"] += d_stru.detach().sum().item()
        score_sums["stru_sq_sum"] += (d_stru.detach() ** 2).sum().item()
        score_sums["his_sum"] += d_his.detach().sum().item()
        score_sums["his_sq_sum"] += (d_his.detach() ** 2).sum().item()
        score_sums["beh_sum"] += d_beh.detach().sum().item()
        score_sums["beh_sq_sum"] += (d_beh.detach() ** 2).sum().item()
        score_sums["count"] += d_stru.numel()
        if score_sums["stru_values"] is not None:
            score_sums["stru_values"].append(d_stru.detach().cpu())
            score_sums["his_values"].append(d_his.detach().cpu())
            score_sums["beh_values"].append(d_beh.detach().cpu())

        loss = loss_fn(out, cur_mem, prev_mem, behavior_repr, history, global_src[idx], device)
        loss.backward()
        if args.grad_clip > 0:
            all_params = []
            for pg in optimizer.param_groups:
                all_params.extend(pg["params"])
            torch.nn.utils.clip_grad_norm_(all_params, args.grad_clip)
        optimizer.step()

        if event_buffer is not None:
            bs = batch.batch_size
            t = batch.t[:bs]
            edge_attr = batch.msg[:bs]
            src_role = torch.zeros(bs, 2, device=device)
            src_role[:, 0] = 1.0
            dst_role = torch.zeros(bs, 2, device=device)
            dst_role[:, 1] = 1.0
            event_buffer.push(
                global_src[idx],
                t,
                global_dst[idx].long(),
                edge_attr,
                src_role,
                struct_feats=current_struct.detach(),
            )
            event_buffer.push(
                global_dst[idx],
                t,
                global_src[idx].long(),
                edge_attr,
                dst_role,
                struct_feats=current_struct.detach(),
            )

        total_loss += loss.item()
        pbar.set_description(f"Train Loss = {loss.item():.4f}")

    return total_loss / len(loader), DyBANScore.compute_stats(score_sums, args.score_eps)


@torch.no_grad()
def test(
    loader,
    model,
    history,
    history_time_encoder,
    behavior_update_gate,
    behavior_projection,
    structure_tracker,
    structure_encoder,
    measure,
    device,
    global_src,
    global_dst,
    score_fn,
    args,
    score_stats=None,
    tempo_encoder=None,
    event_buffer=None,
):

    preds = []
    labels = []
    model.eval()
    history.eval()

    for batch in tqdm(loader, leave=False):
        batch = batch.to(device)
        node_repr = _encode_with_behavior(batch, model, history, global_src, args)
        src = batch.src[:batch.batch_size]
        dst = batch.dst[:batch.batch_size]
        out = node_repr[src]
        dst_out = node_repr[dst]
        current_struct = out * dst_out
        label = batch.y[:batch.batch_size]
        idx = batch.input_id

        behavior_repr = _compute_behavior_repr(batch, batch.batch_size, behavior_update_gate,
                                              behavior_projection, tempo_encoder, event_buffer,
                                              history_node_ids=global_src[idx],
                                              dst_ids=global_dst[idx],
                                              current_struct_feat=current_struct)

        if behavior_repr is None:
            behavior_repr = torch.zeros_like(out)

        structure_repr = None
        if args.structure_history_fusion and structure_tracker is not None:
            struct_features = structure_tracker.get_features(
                global_src[idx], global_dst[idx], out.device
            )
            structure_repr = structure_encoder(struct_features)

        raw_msg = _build_history_input(
            batch, batch.batch_size, out.device,
            history, history_time_encoder, global_src, global_dst, idx,
            behavior_repr=behavior_repr,
            structure_repr=structure_repr,
            use_behavior_history_fusion=args.behavior_history_fusion,
        )

        cur_mem, prev_mem = history(
            raw_msg, global_src[idx],
            update=True,
            timestamps=batch.t[:batch.batch_size],
            behavior_repr=behavior_repr,
        )

        if args.structure_history_fusion and structure_tracker is not None:
            structure_tracker.update(global_src[idx], global_dst[idx])

        d_stru, d_his, d_beh = _compute_score_components(out, cur_mem, prev_mem, behavior_repr)
        pred = score_fn(d_stru, d_his, d_beh, stats=score_stats)

        if args.score_mode == "raw":
            preds.append(pred.sigmoid().detach().cpu())
        else:
            preds.append(pred.detach().cpu())
        labels.append(label.detach().cpu())

        if event_buffer is not None:
            bs = batch.batch_size
            t = batch.t[:bs]
            edge_attr = batch.msg[:bs]
            src_role = torch.zeros(bs, 2, device=device)
            src_role[:, 0] = 1.0
            dst_role = torch.zeros(bs, 2, device=device)
            dst_role[:, 1] = 1.0
            event_buffer.push(
                global_src[idx],
                t,
                global_dst[idx].long(),
                edge_attr,
                src_role,
                struct_feats=current_struct.detach(),
            )
            event_buffer.push(
                global_dst[idx],
                t,
                global_src[idx].long(),
                edge_attr,
                dst_role,
                struct_feats=current_struct.detach(),
            )

    preds = torch.cat(preds)
    preds[torch.isnan(preds)] = 0.0
    labels = torch.cat(labels)

    return measure(labels[labels != 2], preds[labels != 2])



def read_parser():
    parser = argparse.ArgumentParser(description="DyBAN: Dynamic Behavior-Aware Network for Graph Anomaly Detection")

    # ── 模型架构 ──
    parser.add_argument("--model", type=str, default="dyban", choices=["baseline", "dyban"])
    parser.add_argument("--hidden_channels", type=int, default=128)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--nums_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.7)
    parser.add_argument("--time_enc", type=str, default="tgat", choices=["tgat"])

    parser.add_argument("--dataset", type=str, default="wikipedia")
    parser.add_argument("--data_root", type=str, default="data")
    parser.add_argument("--num_neighbors", nargs="+", type=int, default=[15, 10])
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--context_sampling", type=str, default="random",
                        choices=["random", "event_topk"])
    parser.add_argument("--context_time_weight", type=float, default=1.0)
    parser.add_argument("--context_node_weight", type=float, default=2.0)
    parser.add_argument("--context_pair_weight", type=float, default=3.0)
    parser.add_argument("--zero_edge", action="store_true", default=False)
    parser.add_argument("--train_ratio", type=float, default=None,
                        help="Override training ratio (val fixed at 0.15, test = 1 - train - 0.15)")


    parser.add_argument("--num_timeslots", type=int, default=10)
    parser.add_argument("--recurrent", type=str, default="gru",
                        choices=["rnn", "gru", "lstm", "none"])
    parser.add_argument("--history_retrieve", type=str, default="mean",
                        choices=["last", "mean", "hybrid", "decay"])
    parser.add_argument("--history_last_weight", type=float, default=0.5)
    parser.add_argument("--history_decay_beta", type=float, default=0.5)
    parser.add_argument("--memory_type", type=str, default="history",
                        choices=["history", "bah", "microcluster"],
                        help="history=sliding window, bah=behavior-aware history, microcluster=prototype memory")
    parser.add_argument("--micro_num_clusters", type=int, default=4)
    parser.add_argument("--micro_radius", type=float, default=0.35)
    parser.add_argument("--micro_eta", type=float, default=0.2)
    parser.add_argument("--micro_decay", type=float, default=0.99)
    parser.add_argument("--micro_replace_policy", type=str, default="oldest_or_lightest",
                        choices=["oldest", "lightest", "oldest_or_lightest"])


    parser.add_argument("--tau", type=float, default=0.02)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--score_mode", type=str, default="raw",
                        choices=["raw", "zsum", "zmax", "madsum", "varw"])
    parser.add_argument("--score_eps", type=float, default=1e-6)
    parser.add_argument("--negative_sampling", type=str, default="global_random",
                        choices=["global_random", "batch_plus_global"])
    parser.add_argument("--num_negative_samples", type=int, default=64)

    parser.add_argument("--use_tempo", action="store_true", default=False)
    parser.add_argument("--tempo_buffer_size", type=int, default=32)
    parser.add_argument("--behavior_memory_gate", action="store_true", default=False)
    parser.add_argument("--behavior_memory_mode", type=str, default="retrieve_only",
                        choices=["both", "update_only", "retrieve_only"])
    parser.add_argument("--precompute_sampling", action="store_true", default=False)
    parser.add_argument("--behavior_feature_source", type=str, default="stats6",
                        choices=["stats", "stats6"])
    parser.add_argument("--behavior_update_gate", action="store_true", default=False)
    parser.add_argument("--behavior_update_hidden", type=int, default=64)
    parser.add_argument("--behavior_update_dropout", type=float, default=0.1)
    parser.add_argument("--behavior_update_residual", type=float, default=0.1)
    parser.add_argument("--behavior_history_fusion", action="store_true", default=False)
    parser.add_argument("--behavior_gate_scale", type=float, default=0.1)
    parser.add_argument("--behavior_attn_bias_scale", type=float, default=0.1)
    parser.add_argument("--behavior_pre_mod_scale", type=float, default=0.1)
    parser.add_argument("--behavior_no_cross_modal", action="store_true", default=False)
    parser.add_argument("--use_behavior_feat", action="store_true", default=False)
    parser.add_argument("--align_lambda", type=float, default=0.0)


    parser.add_argument("--structure_history_fusion", action="store_true", default=False)
    parser.add_argument("--structure_recent_window", type=int, default=32)
    parser.add_argument("--structure_hidden", type=int, default=64)

    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    print(args)
    return args


def main():
    args = read_parser()

    if not os.path.exists("log"):
        os.makedirs("log")

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(message)s",
        level=logging.INFO,
        filename=f"log/{osp.basename(__file__)[:-3]}_{args.dataset}.txt",
    )
    log = logging.getLogger()
    log.info("########################## START #########################")
    log.info("command: python %s", " ".join(sys.argv))
    log.info(f"\n{args.dataset}-param: {args.__dict__}")

    set_seed(args.seed)


    use_behavior = (args.model == "dyban") or args.behavior_update_gate or args.behavior_history_fusion or args.use_behavior_feat
    data = load_dataset(
        args.dataset,
        zero_edge=args.zero_edge,
        root=args.data_root,
        use_behavior_msg=use_behavior,
        behavior_feature_source=args.behavior_feature_source,
        train_ratio=args.train_ratio,
    )

    device = torch.device(f"cuda:{args.gpu}") if torch.cuda.is_available() else torch.device("cpu")
    print(f"Using {device}")
    global_src = data.src.to(device)
    global_dst = data.dst.to(device)


    sample_args = {
        "num_neighbors": args.num_neighbors,
        "num_workers": args.num_workers,
        "context_sampling": args.context_sampling,
        "context_time_weight": args.context_time_weight,
        "context_node_weight": args.context_node_weight,
        "context_pair_weight": args.context_pair_weight,
    }
    if args.precompute_sampling:
        import os as _os
        neighbor_str = "_".join(str(n) for n in args.num_neighbors)
        def _cache_path(split):
            return _os.path.join(args.data_root, "precomputed",
                                 f"{args.dataset}_{split}_{neighbor_str}.pt")
        train_loader = PrecomputedEventLoader(
            data, input_events=data.train_mask, shuffle=False,
            batch_size=args.batch_size, cache_path=_cache_path("train"),
            **sample_args)
        valid_loader = PrecomputedEventLoader(
            data, input_events=data.val_mask, shuffle=False,
            batch_size=args.batch_size, cache_path=_cache_path("val"),
            **sample_args)
        test_loader = PrecomputedEventLoader(
            data, input_events=data.test_mask, shuffle=False,
            batch_size=args.batch_size, cache_path=_cache_path("test"),
            **sample_args)
    else:
        train_loader = EventLoader(data, input_events=data.train_mask, shuffle=False, batch_size=args.batch_size, **sample_args)
        valid_loader = EventLoader(data, input_events=data.val_mask, shuffle=False, batch_size=args.batch_size, **sample_args)
        test_loader = EventLoader(data, input_events=data.test_mask, shuffle=False, batch_size=args.batch_size, **sample_args)


    memory_type = "bah" if args.behavior_memory_gate and args.memory_type == "history" else args.memory_type
    if memory_type == "bah":
        history = BehaviorAwareHistory(
            data.num_nodes, args.num_timeslots, args.hidden_channels,
            device=device, history_retrieve=args.history_retrieve,
            history_decay_beta=args.history_decay_beta,
            history_last_weight=args.history_last_weight,
            recurrent=args.recurrent,
            bah_mode=args.behavior_memory_mode,
        ).to(device)
    elif memory_type == "microcluster":
        history = MicroClusterHistory(
            data.num_nodes, args.num_timeslots, args.hidden_channels,
            device=device, history_retrieve=args.history_retrieve,
            history_decay_beta=args.history_decay_beta,
            history_last_weight=args.history_last_weight,
            recurrent=args.recurrent,
            num_clusters=args.micro_num_clusters,
            radius=args.micro_radius,
            eta=args.micro_eta,
            weight_decay=args.micro_decay,
            replace_policy=args.micro_replace_policy,
        ).to(device)
    else:
        history = History(
            data.num_nodes, args.num_timeslots, args.hidden_channels,
            device=device, history_retrieve=args.history_retrieve,
            history_decay_beta=args.history_decay_beta,
            history_last_weight=args.history_last_weight,
            recurrent=args.recurrent,
        ).to(device)
    history_time_encoder = TimeEncoder(args.hidden_channels).to(device)


    structure_tracker = None
    structure_encoder = None
    if args.structure_history_fusion:
        structure_tracker = StructureContextTracker(
            num_nodes=data.num_nodes, recent_window=args.structure_recent_window
        )
        structure_encoder = StructureEncoder(
            input_dim=3, hidden_dim=args.structure_hidden,
            output_dim=args.hidden_channels, dropout=args.behavior_update_dropout,
        ).to(device)


    behavior_update_gate = None
    if args.behavior_update_gate or args.behavior_history_fusion or (
        args.model == "dyban" and not args.behavior_no_cross_modal
    ):
        behavior_update_gate = BehaviorUpdateGate(
            behavior_dim=data.behavior_msg.size(1),
            hidden_dim=args.behavior_update_hidden,
            dropout=args.behavior_update_dropout,
            history_input_dim=args.hidden_channels,
        ).to(device)

    tempo_encoder = None
    event_buffer = None
    if args.use_tempo:
        tempo_encoder = TEMPOEncoder(
            num_nodes=data.num_nodes,
            behavior_dim=args.hidden_channels,
            d_model=args.hidden_channels,
            nhead=args.heads,
            num_layers=2,
            dropout=args.dropout,
            edge_feat_dim=data.msg.size(1),
            struct_feat_dim=args.hidden_channels,
        ).to(device)
        event_buffer = RawEventBuffer(
            num_nodes=data.num_nodes,
            buffer_size=args.tempo_buffer_size,
            edge_feat_dim=data.msg.size(1),
            struct_feat_dim=args.hidden_channels,
            device=device,
        )


    if args.model == "dyban":
        model = MultiScaleBehaviorTGAT(
            in_channels=data.x.size(1),
            out_channels=1,
            hidden_channels=args.hidden_channels,
            edge_dim=data.msg.size(1),
            behavior_dim=data.behavior_msg.size(1),
            heads=args.heads,
            num_layers=args.nums_layers,
            dropout=args.dropout,
            gate_scale=args.behavior_gate_scale,
            attn_bias_scale=args.behavior_attn_bias_scale,
            pre_mod_scale=args.behavior_pre_mod_scale,
        ).to(device)
    else:
        in_ch = data.x.size(1) + data.behavior_msg.size(1) if args.use_behavior_feat else data.x.size(1)
        model = TGAT(
            in_channels=in_ch,
            out_channels=1,
            hidden_channels=args.hidden_channels,
            edge_dim=data.msg.size(1),
            heads=args.heads,
            num_layers=args.nums_layers,
            dropout=args.dropout,
        ).to(device)

    print(model)
    print(history)


    loss_fn = DyBANLoss(
        tau=args.tau, alpha=args.alpha, gamma=args.gamma,
        negative_sampling=args.negative_sampling,
        num_negative_samples=args.num_negative_samples,
    )
    score_fn = DyBANScore(
        alpha=args.alpha, beta=args.beta, gamma=args.gamma,
        mode=args.score_mode, eps=args.score_eps,
    )


    behavior_projection = None
    if behavior_update_gate is not None:
        behavior_projection = BehaviorProjectionHead(
            hidden_dim=args.hidden_channels,
            dropout=args.behavior_update_dropout,
        ).to(device)


    parameter_groups = (
        list(model.parameters())
        + list(history.parameters())
        + list(history_time_encoder.parameters())
    )
    if behavior_update_gate is not None:
        parameter_groups += list(behavior_update_gate.parameters())
    if behavior_projection is not None:
        parameter_groups += list(behavior_projection.parameters())
    if structure_encoder is not None:
        parameter_groups += list(structure_encoder.parameters())
    if tempo_encoder is not None:
        parameter_groups += list(tempo_encoder.parameters())
    optimizer = torch.optim.Adam(parameter_groups, lr=args.lr, weight_decay=args.weight_decay)
    measure = Measure("auc")


    best = 0.0
    best_val = 0.0
    for epoch in range(1, 1 + args.epochs):
        loss, score_stats = train(
            train_loader, model, history, history_time_encoder,
            behavior_update_gate, behavior_projection,
            structure_tracker, structure_encoder,
            optimizer, device, global_src, global_dst, loss_fn, args,
            tempo_encoder=tempo_encoder, event_buffer=event_buffer,
        )
        val_auc = test(
            valid_loader, model, history, history_time_encoder,
            behavior_update_gate, behavior_projection,
            structure_tracker, structure_encoder,
            measure, device, global_src, global_dst, score_fn, args,
            score_stats=score_stats,
            tempo_encoder=tempo_encoder, event_buffer=event_buffer,
        )
        test_auc = test(
            test_loader, model, history, history_time_encoder,
            behavior_update_gate, behavior_projection,
            structure_tracker, structure_encoder,
            measure, device, global_src, global_dst, score_fn, args,
            score_stats=score_stats,
            tempo_encoder=tempo_encoder, event_buffer=event_buffer,
        )

        if val_auc > best_val:
            best_val = val_auc
            best = test_auc

        print(
            f"Epoch: {epoch:03d}, Loss: {loss:.4f}, "
            f"Val AUC: {val_auc:.2%}, Test AUC: {test_auc:.2%}, Best AUC: {best:.2%}"
        )
        log.info(
            f"Epoch: {epoch:03d}, Loss: {loss:.4f}, "
            f"Val AUC: {val_auc:.2%}, Test AUC: {test_auc:.2%}, Best AUC: {best:.2%}"
        )


if __name__ == "__main__":
    main()
