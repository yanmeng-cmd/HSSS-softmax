"""Fused online update, preserving each integer shift in the HSSS recurrence."""
import torch
import triton
import triton.language as tl


@triton.jit
def _online_update(Max, Sum, Skip, OutMax, OutSum, Rows: tl.constexpr,
                   Blocks: tl.constexpr, Tile: tl.constexpr):
    row = tl.program_id(0) * Tile + tl.arange(0, Tile)
    valid = row < Rows
    offset = row * Blocks
    maximum = tl.load(Max + offset, valid, other=0)
    total = tl.load(Sum + offset, valid, other=0)
    for block in range(1, Blocks):
        local = tl.load(Max + offset + block, valid, other=0)
        subtotal = tl.load(Sum + offset + block, valid, other=0)
        skip = tl.load(Skip + offset + block, valid, other=1)
        new_max = tl.maximum(maximum, local)
        merged = (total >> tl.minimum(new_max - maximum, 31)) + (
            subtotal >> tl.minimum(new_max - local, 31))
        total = tl.where(skip, total, merged)
        maximum = tl.where(skip, maximum, new_max)
    tl.store(OutMax + row, maximum, valid)
    tl.store(OutSum + row, total, valid)


def online_update(maximum, subtotal, skipped):
    rows, blocks = maximum.shape
    output_max = torch.empty((rows,), dtype=torch.int32, device=maximum.device)
    output_sum = torch.empty_like(output_max)
    _online_update[(triton.cdiv(rows, 128),)](
        maximum.contiguous(), subtotal.contiguous(), skipped.contiguous(),
        output_max, output_sum, rows, blocks, 128,
    )
    return output_max, output_sum
