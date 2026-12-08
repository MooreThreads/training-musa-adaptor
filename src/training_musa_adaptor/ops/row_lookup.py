"""Deterministic accumulation of repeated rows for embeddings and MoE routing."""

from typing import Any


def bind_row_lookup(original, tensor, indices, lookup, mode):
    """Bind the reviewed index_select expression without changing its surrounding equation."""
    import inspect
    import textwrap
    from types import CodeType, FunctionType

    if inspect.unwrap(original) is not original or original.__closure__:
        return None
    lines, first = inspect.getsourcelines(original)
    source = textwrap.dedent("".join(lines))
    gather = f"{tensor}.index_select(0, {indices})"
    if source.count(gather) != 1:
        return None
    source = source.replace(gather, f"_tma_gather({tensor}, {indices}, {mode!r})")
    unit = compile(
        "\n" * (first - 1) + source,
        original.__code__.co_filename,
        "exec",
        dont_inherit=True,
    )
    (code,) = (
        c
        for c in unit.co_consts
        if isinstance(c, CodeType) and c.co_name == original.__name__
    )
    fn = FunctionType(
        code,
        {**original.__globals__, "_tma_gather": lookup},
        original.__name__,
        original.__defaults__,
    )
    fn.__kwdefaults__ = original.__kwdefaults__
    return fn


def _sum_observed_rows(torch, values, ids):
    # Keep the FP32 workspace proportional to the number of input rows,
    # including when the destination is a large embedding table.
    ordered, positions = torch.sort(ids.reshape(-1), stable=True)
    rows, counts = torch.unique_consecutive(ordered, return_counts=True)
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    sums = torch.nn.functional.embedding_bag(
        positions,
        values.reshape(-1, values.shape[-1]).float(),
        offsets,
        mode="sum",
        include_last_offset=True,
    )
    return rows, sums.to(values.dtype)


def make_stable_row_sum(torch):
    """Sum each token's contributions in input order and gather its gradient."""
    base: Any = torch.autograd.Function

    class SumByToken(base):
        @staticmethod
        def forward(ctx, grad, ids, rows):
            ctx.save_for_backward(ids)
            dense = grad.new_zeros(rows, grad.shape[-1])
            if grad.numel():
                keys, values = _sum_observed_rows(torch, grad, ids)
                dense.index_copy_(0, keys, values)
            return dense

        @staticmethod
        def backward(ctx, grad_rows):
            (ids,) = ctx.saved_tensors
            return grad_rows[ids], None, None

    return SumByToken.apply


def make_stable_row_lookup(torch):
    """Build the autograd lookup for indexing and ordinary or fused embeddings."""
    row_sum = make_stable_row_sum(torch)
    base: Any = torch.autograd.Function

    class Lookup(base):
        @staticmethod
        def forward(ctx, weight, ids, mode):
            ctx.save_for_backward(ids)
            ctx.rows = weight.shape[0]
            ctx.accumulate_into = weight if mode == "accumulate" else None
            if mode == "index_select":
                return weight.index_select(0, ids)
            return (
                weight[ids]
                if mode == "index"
                else torch.nn.functional.embedding(ids, weight)
            )

        @staticmethod
        def backward(ctx, grad):
            (ids,) = ctx.saved_tensors
            # Native lookup already validated its indices. Tensor indexing can
            # address rows from the end, unlike the MoE scatter destinations.
            ids = ids.long().remainder(ctx.rows) if ctx.rows else ids.long()
            weight = ctx.accumulate_into
            if weight is None:
                return row_sum(grad, ids, ctx.rows), None, None
            if grad.numel():
                keys, values = _sum_observed_rows(torch, grad, ids)
                main = weight.main_grad
                updated = main.index_select(0, keys)
                updated.add_(values)
                main.index_copy_(0, keys, updated)
            weight.grad_added_to_main_grad = True
            zero = torch._efficientzerotensor(
                weight.shape, dtype=weight.dtype, device=weight.device
            )
            return zero, None, None

    return Lookup.apply
