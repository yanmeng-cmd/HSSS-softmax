"""CUDA execution of the public block8 Q7 reference model."""
import torch
import torch.nn.functional as F
from collections import OrderedDict

from .hardware_softmax import DEFAULT_SOFTMAX_PROFILE, HardwareSoftmaxRuntime

# Training creates a runtime for each microbatch. Reuse immutable lookup tables
# and configurations across those contexts, with a bounded number of shapes.
_MODEL_CACHE = OrderedDict()
_REFERENCE_CALL = HardwareSoftmaxRuntime.__call__


def _online_update(local_maximum, block_sum, skipped_blocks):
    try:
        from .cuda_online import online_update
    except ImportError:
        online_update = None
    if online_update is not None:
        return online_update(local_maximum, block_sum, skipped_blocks)
    row_max = local_maximum[:, 0]
    row_sum = block_sum[:, 0]
    for block in range(1, local_maximum.shape[1]):
        local = local_maximum[:, block]
        new_max = torch.maximum(row_max, local)
        merged = (row_sum >> (new_max - row_max).clamp_max(31)) + (
            block_sum[:, block] >> (new_max - local).clamp_max(31))
        row_sum = torch.where(skipped_blocks[:, block], row_sum, merged)
        row_max = torch.where(skipped_blocks[:, block], row_max, new_max)
    return row_max, row_sum


def simulate_q7_cuda(model, rows):
    """Mirror the NumPy HSSS8 recurrence and its fixed-point lookup tables."""
    cfg = model.cfg
    width = cfg.y_frac_width
    unit = 1 << width
    block_size = cfg.block_size_effective
    row_count, row_depth = rows.shape
    block_count = row_depth // block_size
    device = rows.device
    integer = torch.int32
    tables = getattr(model, "_cuda_q7_tables", {})
    if device not in tables:
        tables[device] = tuple(torch.as_tensor(table, device=device, dtype=integer) for table in (
            model._fp16_to_fx_lut_np, model._get_exp_lut_np(width), model._get_delta_lut_np(width),
        ))
        model._cuda_q7_tables = tables
    fx_lut, exp_lut, delta_lut = tables[device]
    # NumPy's reference accepts float32 and quantizes to FP16 before LUT indexing.
    bits = rows.float().to(torch.float16).view(torch.int16).to(integer) & 0xFFFF
    blocks = fx_lut[bits].reshape(row_count, block_count, block_size)
    maximum = blocks.amax(dim=2)
    local_maximum = (maximum >> cfg.fx_frac_width) + (
        (maximum & ((1 << cfg.fx_frac_width) - 1)) != 0
    ).to(integer)

    compare = model._fast_path_compare_values_torch(blocks, integer)
    elem_threshold, block_threshold, aggressive = model._resolve_fast_path_tau_torch(
        compare, local_maximum, cfg.block_clog2, integer,
    )
    skipped_blocks = torch.zeros_like(local_maximum, dtype=torch.bool)
    if cfg.block_prune_enabled and block_count > 1:
        previous_max = torch.cummax(local_maximum[:, :-1], dim=1).values
        skipped_blocks[:, 1:] = local_maximum[:, 1:] - previous_max <= block_threshold[:, 1:]
    skipped_values = compare < (local_maximum + elem_threshold).unsqueeze(2)
    skipped = skipped_blocks.unsqueeze(2) | skipped_values

    offsets = ((local_maximum.unsqueeze(2) << cfg.fx_frac_width) - blocks
               + (1 << (cfg.fx_frac_width - width)) - 1) >> (cfg.fx_frac_width - width)
    offsets = torch.where(skipped, 0, offsets.clamp(0, 4 * unit - 1))
    shift = (offsets + unit - 1) >> width
    frac = (shift << width) - offsets
    block_sum = torch.where(skipped, 0, exp_lut[frac] >> shift).sum(dim=2, dtype=integer)

    row_max, row_sum = _online_update(local_maximum, block_sum, skipped_blocks)

    normal = row_sum >= unit
    # frexp gives an exact integer exponent even at a power-of-two boundary.
    highest_bit = torch.frexp(row_sum.clamp_min(1).double()).exponent - 1
    denom_exp = torch.where(normal, highest_bit - width,
                            torch.where(row_sum > 0, -1, 0))
    denom_frac = torch.where(normal, row_sum >> denom_exp.clamp_min(0), row_sum << 1) & (unit - 1)
    merged_exp = frac - (denom_frac + delta_lut[denom_frac])[:, None, None]
    extra_shift = merged_exp < 0
    index = torch.where(extra_shift, merged_exp + unit, merged_exp & (unit - 1)).clamp(0, unit - 1)
    exponential = exp_lut[index]
    row_offset = (row_max.unsqueeze(1) - local_maximum).unsqueeze(2)
    final_shift = shift + row_offset + denom_exp[:, None, None] + extra_shift.to(integer)
    shifted = torch.where(final_shift < 0, exponential << (-final_shift).clamp(0, 31),
                          exponential >> final_shift.clamp(0, 31))
    out = torch.where(skipped, 0, shifted << (cfg.out_frac_width - width))
    out &= (1 << cfg.out_fmt.total_width) - 1
    # Transfer all counters together instead of synchronizing for each .item().
    counters = torch.stack((skipped_blocks.sum(), skipped.sum(),
                            (skipped_values & ~skipped_blocks.unsqueeze(2)).sum(),
                            torch.zeros((), device=device, dtype=torch.int64)
                            if aggressive is None else aggressive.sum())).tolist()
    blocks_pruned, total_pruned, element_pruned, aggressive_count = counters
    stats = {
        "total_elements": row_count * row_depth,
        "total_pruned_elements": total_pruned,
        "block_pruned_blocks": blocks_pruned,
        "total_blocks": row_count * block_count,
        "block_pruned_elements": blocks_pruned * block_size,
        "element_pruned_only": element_pruned,
        "aggressive_blocks": aggressive_count,
        "conservative_blocks": 0 if aggressive is None else row_count * block_count - aggressive_count,
    }
    return out.reshape(row_count, row_depth).float() / (1 << cfg.out_frac_width), stats


def enable_cuda_hsss():
    """Opt in for this process. Other profiles retain the reference implementation."""
    reference = _REFERENCE_CALL

    def run(self, input_tensor, dim=-1, _stacklevel=3, dtype=None):
        if (self.profile != DEFAULT_SOFTMAX_PROFILE or self.input_format != "fp16"
                or input_tensor.device.type != "cuda" or input_tensor.ndim == 0
                or dim not in (-1, input_tensor.ndim - 1) or not input_tensor.numel()):
            return reference(self, input_tensor, dim=dim, _stacklevel=_stacklevel, dtype=dtype)
        depth = input_tensor.shape[-1]
        pad = (-depth) % 8
        key = (self.profile, self.input_format, depth + pad)
        model = _MODEL_CACHE.get(key)
        if model is None:
            model = self._get_model(depth + pad)
            _MODEL_CACHE[key] = model
            if len(_MODEL_CACHE) > 128:
                _MODEL_CACHE.popitem(last=False)
        else:
            _MODEL_CACHE.move_to_end(key)
        if (model.cfg.block_size_effective != 8 or model._fast_path_frac_width() != 7
                or model._fp16_to_fx_lut_np is None):
            return reference(self, input_tensor, dim=dim, _stacklevel=_stacklevel, dtype=dtype)
        flat = input_tensor.detach().reshape(-1, depth)
        # Chunk the widest attention matrices to bound temporary CUDA memory.
        rows_per_chunk = max(1, (1 << 20) // (depth + pad))
        output = []
        for chunk in flat.split(rows_per_chunk):
            padded = F.pad(chunk, (0, pad), value=-float("inf")) if pad else chunk
            probs, stats = simulate_q7_cuda(model, padded)
            output.append(probs[:, :depth])
            self._aggregate_stats(stats, pad * len(chunk), len(chunk))
        # Reference records one call for the whole Softmax invocation.
        self.stats["calls"] -= len(output) - 1
        return torch.cat(output).reshape_as(input_tensor).to(dtype=dtype or input_tensor.dtype)

    HardwareSoftmaxRuntime.__call__ = run
