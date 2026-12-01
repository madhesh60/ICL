"""Standalone Triton lowering for a maximum reduction that also tracks its first index."""

import math
import operator
from collections import namedtuple

import torch
import triton
import triton.language as tl


@triton.jit
def _reduce(x, values, indices, width, inner, WRITE_VALUES: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    base = (row // inner) * width * inner + row % inner
    best = tl.load(x + base)
    best_index = tl.full((), 0, tl.int64)
    lanes = tl.arange(0, BLOCK)
    for start in range(0, width, BLOCK):
        pos = start + lanes
        valid = pos < width
        # Replicating lane zero in padding preserves integer minima, -inf and first ties.
        data = tl.load(x + base + tl.where(valid, pos, start).to(tl.int64) * inner)
        _, winner = tl.max(data, axis=0, return_indices=True)
        first_nan = tl.min(tl.where(valid & (data != data), lanes, BLOCK), axis=0)
        offset = start + tl.where(first_nan < BLOCK, first_nan, winner)
        value = tl.load(x + base + offset.to(tl.int64) * inner)
        replace = (best == best) & ((value != value) | (value > best))
        best = tl.where(replace, value, best)
        best_index = tl.where(replace, offset.to(tl.int64), best_index)
    tl.store(indices + row, best_index)
    if WRITE_VALUES:
        tl.store(values + row, best)


def _apply(input, dim, keepdim, write_values):
    x = input.contiguous()
    shape = list(x.shape)
    if dim is None:
        x = x.reshape(-1)
        width, inner = x.numel(), 1
        shape = [1] * input.ndim if keepdim else []
    else:
        axis = operator.index(dim)
        rank = len(shape) or 1
        if not -rank <= axis < rank:
            raise IndexError("reduction dimension out of range")
        axis %= rank
        width = shape[axis] if shape else 1
        inner = math.prod(shape[axis + 1 :])
        if shape:
            if keepdim:
                shape[axis] = 1
            else:
                shape.pop(axis)
    if width == 0:
        raise IndexError("cannot reduce an empty dimension")
    indices = torch.empty(shape, dtype=torch.int64, device=x.device)
    values = torch.empty(shape, dtype=x.dtype, device=x.device) if write_values else x
    if indices.numel():
        block = min(1024, triton.next_power_of_2(width))
        _reduce[(indices.numel(),)](
            x, values, indices, width, inner, WRITE_VALUES=write_values, BLOCK=block
        )
    return values, indices


def argmax(input, dim, keepdim=False):
    return _apply(input, dim, keepdim, False)[1]


_Max = namedtuple("max", ("values", "indices"))


def max(input, dim, keepdim=False, *, out=None):
    if dim is None:
        raise TypeError("max with a dimension requires an integer")
    values, indices = _apply(input, dim, keepdim, True)
    if out is not None:
        value_out, index_out = out
        if value_out.dtype != values.dtype or index_out.dtype != indices.dtype:
            raise TypeError("out tensors must match the value and index dtypes")
        for target, result in ((value_out, values), (index_out, indices)):
            if target.device != result.device:
                raise ValueError("out tensors must be on the input device")
            if target.shape != result.shape:
                target.resize_(result.shape)
            target.copy_(result)
        values, indices = out
    return _Max(values, indices)
