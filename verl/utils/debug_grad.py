"""
Debug gradient analysis: parameter-level decomposition of g_p (policy) vs g_wm (world model).

Two forward+backward passes in dp_actor.py:
  Loop A: forward + pg_loss.backward()           -> g_p   (FSDP-sharded, in .grad)
  Loop B: forward + total_loss.backward()        -> g_total (FSDP-sharded, in .grad, kept for optimizer)
  Then: g_wm = (g_total - g_p) / effective_coef

This module:
  - Builds a per-parameter layer assignment (transformer-block index, embed, final_norm,
    lm_head, other) plus a depth bucket (early/mid/late, transformer blocks only).
  - Computes global norms, global cosine, per-layer cosine, and depth-bucket cosine.
  - All stats are accumulated over FSDP shards via dist.all_reduce(SUM).
  - No per-layer norms (cosine only) — global norms only.
  - Caller passes entropy_coeff == 0 and use_kl_loss == False (asserted in dp_actor),
    so policy_loss == pg_loss and the decomposition is exact.

Usage:
    from verl.utils.debug_grad import compute_param_grad_stats
    metrics = compute_param_grad_stats(actor_module, g_total_list, g_p_list, effective_coef)
"""

import re
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist


# ---------------------------------------------------------------------------
# Layer-key assignment
# ---------------------------------------------------------------------------


_LAYER_RE = re.compile(r"layers\.(\d+)\.")


def _layer_key_for_param_name(name: str) -> Tuple[str, int]:
    """
    Map parameter name -> (layer_key, block_idx).

    block_idx is -1 for non-transformer-block params (embed/final_norm/lm_head/other).

    FSDP1 with use_orig_params=False note:
        named_parameters() returns FlatParamHandle aliases, not original names.
        - Per-block flat_param contains "layers.<i>." in its name -> still matched
          by _LAYER_RE via the "layers.<i>." substring.
        - Root flat_param packs model.embed_tokens.weight + model.norm.weight into
          one tensor. Its name has neither "layers.X" nor "embed_tokens".
          We detect it via the "_flat_param" suffix (after layer match has
          already been ruled out) and call it "embed_tied" — for tied-embedding
          models (e.g. Qwen2.5 <= 7B), this is the embedding/lm_head shared
          weight (with model.norm being numerically negligible at 1536 / 233M
          params for Qwen2.5-1.5B).
    """
    m = _LAYER_RE.search(name)
    if m:
        idx = int(m.group(1))
        return f"layer_{idx}", idx
    if "embed_tokens" in name:
        return "embed", -1
    if "lm_head" in name:
        return "lm_head", -1
    if "model.norm" in name or "final_layernorm" in name:
        return "final_norm", -1
    if "_flat_param" in name:
        # FSDP1 root flat_param: bundle of embed_tokens + final_norm.
        # For tied-embedding models this is also the lm_head shared weight.
        return "embed_tied", -1
    return "other", -1


def _build_param_layer_index(model: torch.nn.Module) -> Tuple[List[str], List[int], List[str]]:
    """
    Returns:
      layer_keys: parallel list to trainable params, each entry is the layer key
        ("layer_3", "embed", "lm_head", "final_norm", "other").
      depth_buckets: parallel list to trainable params, each entry is one of
        "early", "mid", "late", or "" (non-transformer-block params get "").
      unique_layer_keys: sorted unique layer keys actually present.
    """
    # First pass: find max layer index
    block_indices = set()
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        m = _LAYER_RE.search(name)
        if m:
            block_indices.add(int(m.group(1)))
    num_blocks = (max(block_indices) + 1) if block_indices else 0
    split1 = num_blocks // 3
    split2 = 2 * num_blocks // 3

    def depth_bucket(idx: int) -> str:
        if idx < split1:
            return "early"
        if idx < split2:
            return "mid"
        return "late"

    layer_keys: List[str] = []
    depth_buckets: List[str] = []
    unique_keys = set()
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        key, idx = _layer_key_for_param_name(name)
        layer_keys.append(key)
        depth_buckets.append(depth_bucket(idx) if idx >= 0 else "")
        unique_keys.add(key)

    # Sort: layer_0..layer_{N-1} numerically, then named keys alphabetically
    def sort_key(k: str):
        if k.startswith("layer_"):
            return (0, int(k.split("_", 1)[1]))
        return (1, k)

    unique_layer_keys = sorted(unique_keys, key=sort_key)
    return layer_keys, depth_buckets, unique_layer_keys


# Module-level cache so we don't rebuild every call
_LAYER_KEYS: List[str] = []
_DEPTH_BUCKETS: List[str] = []
_UNIQUE_LAYER_KEYS: List[str] = []


def _ensure_index(model: torch.nn.Module):
    global _LAYER_KEYS, _DEPTH_BUCKETS, _UNIQUE_LAYER_KEYS
    if not _LAYER_KEYS:
        _LAYER_KEYS, _DEPTH_BUCKETS, _UNIQUE_LAYER_KEYS = _build_param_layer_index(model)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _compute_layered_cosine(
    actor_module: torch.nn.Module,
    v1_list: List[torch.Tensor],
    v2_list: List[torch.Tensor],
    metric_prefix: str,
    cosine_suffix: str,
) -> Dict[str, float]:
    """
    Compute cosine(v1, v2) at three granularities, all from FSDP-sharded tensors:
      - global  -> {prefix}/param_{suffix}
      - per layer key (layer_0..N-1, embed_tied, etc.) -> {prefix}/{key}/{suffix}
      - depth bucket (early/mid/late, transformer blocks only) -> {prefix}/depth_{e/m/l}/{suffix}

    All accumulators are reduced across FSDP ranks via dist.all_reduce(SUM); for sharded grads,
    the sum of shard squared norms equals the global squared norm and the sum of shard dot
    products equals the global dot product.

    Zero-norm guard: if |v1| < eps or |v2| < eps within a bucket, that bucket reports 0.0.
    """
    _ensure_index(actor_module)
    assert len(v1_list) == len(v2_list) == len(_LAYER_KEYS), (
        f"grad list size {len(v1_list)} / {len(v2_list)} doesn't match "
        f"trainable param count {len(_LAYER_KEYS)}"
    )

    eps = 1e-8
    device = v1_list[0].device

    dot_g = torch.tensor(0.0, device=device)
    norm_v1_sq = torch.tensor(0.0, device=device)
    norm_v2_sq = torch.tensor(0.0, device=device)

    num_layers = len(_UNIQUE_LAYER_KEYS)
    layer_to_idx = {k: i for i, k in enumerate(_UNIQUE_LAYER_KEYS)}
    layer_stats = torch.zeros(num_layers, 3, device=device)  # [dot, v1_sq, v2_sq]

    depth_keys = ["early", "mid", "late"]
    depth_to_idx = {k: i for i, k in enumerate(depth_keys)}
    depth_stats = torch.zeros(3, 3, device=device)

    for i, (a, b) in enumerate(zip(v1_list, v2_list)):
        d = (a * b).sum()
        as_ = a.pow(2).sum()
        bs_ = b.pow(2).sum()

        dot_g += d
        norm_v1_sq += as_
        norm_v2_sq += bs_

        li = layer_to_idx[_LAYER_KEYS[i]]
        layer_stats[li, 0] += d
        layer_stats[li, 1] += as_
        layer_stats[li, 2] += bs_

        db = _DEPTH_BUCKETS[i]
        if db:
            di = depth_to_idx[db]
            depth_stats[di, 0] += d
            depth_stats[di, 1] += as_
            depth_stats[di, 2] += bs_

    if dist.is_initialized():
        global_pack = torch.stack([dot_g, norm_v1_sq, norm_v2_sq])
        packed = torch.cat([global_pack, layer_stats.flatten(), depth_stats.flatten()])
        dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        dot_g, norm_v1_sq, norm_v2_sq = packed[0], packed[1], packed[2]
        offset = 3
        layer_stats = packed[offset : offset + num_layers * 3].reshape(num_layers, 3)
        offset += num_layers * 3
        depth_stats = packed[offset : offset + 3 * 3].reshape(3, 3)

    metrics: Dict[str, float] = {}

    # Global cosine
    v1n = norm_v1_sq.sqrt().item()
    v2n = norm_v2_sq.sqrt().item()
    if v1n > eps and v2n > eps:
        metrics[f"{metric_prefix}/param_{cosine_suffix}"] = (
            dot_g / (norm_v1_sq.sqrt() * norm_v2_sq.sqrt() + eps)
        ).item()
    else:
        metrics[f"{metric_prefix}/param_{cosine_suffix}"] = 0.0

    # Per-layer cosine
    for i, key in enumerate(_UNIQUE_LAYER_KEYS):
        d = layer_stats[i, 0].item()
        ps = layer_stats[i, 1].item()
        ws = layer_stats[i, 2].item()
        pn = ps ** 0.5
        wn = ws ** 0.5
        if pn > eps and wn > eps:
            metrics[f"{metric_prefix}/{key}/{cosine_suffix}"] = d / (pn * wn + eps)
        else:
            metrics[f"{metric_prefix}/{key}/{cosine_suffix}"] = 0.0

    # Depth-bucket cosine
    for i, key in enumerate(depth_keys):
        d = depth_stats[i, 0].item()
        ps = depth_stats[i, 1].item()
        ws = depth_stats[i, 2].item()
        pn = ps ** 0.5
        wn = ws ** 0.5
        if pn > eps and wn > eps:
            metrics[f"{metric_prefix}/depth_{key}/{cosine_suffix}"] = d / (pn * wn + eps)
        else:
            metrics[f"{metric_prefix}/depth_{key}/{cosine_suffix}"] = 0.0

    return metrics


def _compute_global_norms(
    g_total_list: List[torch.Tensor],
    g_p_list: List[torch.Tensor],
    effective_coef: float,
) -> Dict[str, float]:
    """
    Compute global ||g_p||, ||g_wm||, ||coef * g_wm||, ||g_total|| via all_reduce.
    g_wm = (g_total - g_p) / effective_coef.
    """
    device = g_total_list[0].device
    norm_p_sq = torch.tensor(0.0, device=device)
    norm_wm_sq = torch.tensor(0.0, device=device)
    norm_total_sq = torch.tensor(0.0, device=device)

    for gt, gp in zip(g_total_list, g_p_list):
        gwm = (gt - gp) / effective_coef if effective_coef != 0 else torch.zeros_like(gp)
        norm_p_sq += gp.pow(2).sum()
        norm_wm_sq += gwm.pow(2).sum()
        norm_total_sq += gt.pow(2).sum()

    if dist.is_initialized():
        packed = torch.stack([norm_p_sq, norm_wm_sq, norm_total_sq])
        dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        norm_p_sq, norm_wm_sq, norm_total_sq = packed[0], packed[1], packed[2]

    gp_norm = norm_p_sq.sqrt().item()
    gwm_norm = norm_wm_sq.sqrt().item()
    gtotal_norm = norm_total_sq.sqrt().item()
    return {
        "debug_grad/param_g_p_norm": gp_norm,
        "debug_grad/param_g_wm_raw_norm": gwm_norm,
        "debug_grad/param_g_wm_scaled_norm": effective_coef * gwm_norm,
        "debug_grad/param_g_total_norm": gtotal_norm,
    }


def compute_param_grad_stats(
    actor_module: torch.nn.Module,
    g_total_list: List[torch.Tensor],
    g_p_list: List[torch.Tensor],
    effective_coef: float,
    g_p_prev_list: Optional[List[torch.Tensor]] = None,
) -> Dict[str, float]:
    """
    Compute global norms + per-layer cosines + depth-bucket cosines.

    Args:
        actor_module: model to derive layer-key assignment from. Iteration order
            of .parameters() is assumed identical to the order used to build
            g_total_list / g_p_list (caller does
            ``[p.grad.clone() for p in [p for p in model.parameters() if p.requires_grad]]``).
        g_total_list: per-parameter sharded grads from total_loss.backward()
        g_p_list: per-parameter sharded grads from pg_loss.backward()
        effective_coef: WM coefficient. g_wm = (g_total - g_p) / effective_coef.
        g_p_prev_list: optional g_p from the previous debug step. When provided,
            computes a baseline cosine(g_p, g_p_prev) at the same granularities
            (param / per-layer / depth) under the metric prefix "debug_grad/baseline"
            with suffix "cosine_pg_self". Skipped on the first debug step (None).

    Returns:
        Dict of debug_grad/* metrics for wandb.

    Layer keys: layer_0 .. layer_{N-1}, embed, final_norm, lm_head, embed_tied, other.
    Depth buckets: depth_early, depth_mid, depth_late (transformer blocks only).

    Zero-grad guard: cosine reported as 0.0 when |v1| < eps or |v2| < eps in a bucket.
    """
    metrics: Dict[str, float] = {}

    # Global norms
    metrics.update(_compute_global_norms(g_total_list, g_p_list, effective_coef))

    # Cosine(g_p, g_wm) at all granularities
    g_wm_list = [
        (gt - gp) / effective_coef if effective_coef != 0 else torch.zeros_like(gp)
        for gt, gp in zip(g_total_list, g_p_list)
    ]
    metrics.update(
        _compute_layered_cosine(
            actor_module,
            v1_list=g_p_list,
            v2_list=g_wm_list,
            metric_prefix="debug_grad",
            cosine_suffix="cosine_p_wm",
        )
    )
    del g_wm_list

    # Baseline: cosine(g_p, g_p_prev) at all granularities. Skipped on first debug step.
    if g_p_prev_list is not None:
        metrics.update(
            _compute_layered_cosine(
                actor_module,
                v1_list=g_p_list,
                v2_list=g_p_prev_list,
                metric_prefix="debug_grad/baseline",
                cosine_suffix="cosine_pg_self",
            )
        )

    return metrics
