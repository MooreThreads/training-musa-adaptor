"""Device Q/K normalization and shared differentiable FP64 rules.

Imported lazily by the Zaya patch, never by bootstrap. Ordinary backward uses
fused kernels; higher derivatives and function transforms use GPU foreach
rules because native MUSA FP64 Tensor mul/div copy activations to CPU.
"""

import torch
import triton
import triton.language as tl


def scalar(value, like):
    return (
        value
        if isinstance(value, torch.Tensor)
        else torch.full((), value, dtype=like.dtype, device=like.device)
    )


def mul(a, b):
    like = a if isinstance(a, torch.Tensor) else b
    return Product.apply(scalar(a, like), scalar(b, like))


def div(a, b):
    like = a if isinstance(a, torch.Tensor) else b
    return Ratio.apply(scalar(a, like), scalar(b, like))


def setup_binary(ctx, inputs, output):
    ctx.save_for_backward(*inputs)
    ctx.save_for_forward(*inputs)
    ctx.shapes = tuple(x.shape for x in inputs)


def batch_binary(fn, info, dims, a, b):
    if dims == (None, None):
        return fn.apply(a, b), None
    a = a.unsqueeze(0) if dims[0] is None else a.movedim(dims[0], 0)
    b = b.unsqueeze(0) if dims[1] is None else b.movedim(dims[1], 0)
    rank = max(a.ndim, b.ndim)
    a = a.reshape(a.shape[0], *([1] * (rank - a.ndim)), *a.shape[1:])
    b = b.reshape(b.shape[0], *([1] * (rank - b.ndim)), *b.shape[1:])
    return fn.apply(a, b), 0


def packed(value):
    value = value.contiguous()
    stride = []
    step = 1
    for size in reversed(value.shape):
        stride.append(step)
        step *= size
    return value.as_strided(
        value.shape, tuple(reversed(stride)), value.storage_offset()
    )


class Product(torch.autograd.Function):
    @staticmethod
    def forward(a, b):
        a, b = torch.broadcast_tensors(a, b)
        return torch._foreach_mul([packed(a)], [packed(b)])[0]

    setup_context = staticmethod(setup_binary)

    @staticmethod
    def backward(ctx, g):
        a, b = ctx.saved_tensors
        return mul(g, b).sum_to_size(ctx.shapes[0]), mul(g, a).sum_to_size(
            ctx.shapes[1]
        )

    @staticmethod
    def jvp(ctx, ga, gb):
        a, b = ctx.saved_tensors
        ga = torch.zeros_like(a) if ga is None else ga
        gb = torch.zeros_like(b) if gb is None else gb
        return mul(ga, b) + mul(a, gb)

    @staticmethod
    def vmap(info, dims, a, b):
        return batch_binary(Product, info, dims, a, b)


class Ratio(torch.autograd.Function):
    @staticmethod
    def forward(a, b):
        a, b = torch.broadcast_tensors(a, b)
        return torch._foreach_div([packed(a)], [packed(b)])[0]

    setup_context = staticmethod(setup_binary)

    @staticmethod
    def backward(ctx, g):
        a, b = ctx.saved_tensors
        return div(g, b).sum_to_size(ctx.shapes[0]), (
            -div(mul(g, a), mul(b, b))
        ).sum_to_size(ctx.shapes[1])

    @staticmethod
    def jvp(ctx, ga, gb):
        a, b = ctx.saved_tensors
        ga = torch.zeros_like(a) if ga is None else ga
        gb = torch.zeros_like(b) if gb is None else gb
        return div(ga - mul(gb, div(a, b)), b)

    @staticmethod
    def vmap(info, dims, a, b):
        return batch_binary(Ratio, info, dims, a, b)


class Root(torch.autograd.Function):
    @staticmethod
    def forward(value):
        return value.pow(0.5)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(output)
        ctx.save_for_forward(output)

    @staticmethod
    def backward(ctx, g):
        (output,) = ctx.saved_tensors
        return div(g, mul(2.0, output))

    @staticmethod
    def jvp(ctx, g):
        (output,) = ctx.saved_tensors
        return torch.zeros_like(output) if g is None else div(g, mul(2.0, output))

    @staticmethod
    def vmap(info, dims, value):
        if dims[0] is None:
            return Root.apply(value), None
        return Root.apply(value.movedim(dims[0], 0)), 0


@triton.jit
def fused(
    X,
    G,
    T,
    OUTPUT,
    DT,
    S0,
    S1,
    S2,
    S3,
    G0,
    G1,
    G2,
    G3,
    O0,
    O1,
    O2,
    O3,
    TS,
    L,
    H,
    D: tl.constexpr,
    EPS: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
    BWD: tl.constexpr,
    TEMP: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h = row % H
    s = (row // H) % L
    b = row // (L * H)
    i = tl.arange(0, BLOCK).to(tl.int64)
    x = tl.load(X + b * S0 + s * S1 + h * S2 + i * S3, i < D, other=0).to(tl.float64)
    temperature = tl.load(T + h * TS).to(tl.float64) if TEMP else 1.0
    square = tl.sum(x * x, 0)
    norm = tl.sqrt(square)
    denom = tl.maximum(norm, EPS)
    denom = tl.where(norm != norm, norm, denom)
    factor = SCALE / denom
    if BWD:
        g = tl.load(G + b * G0 + s * G1 + h * G2 + i * G3, i < D, other=0).to(
            tl.float64
        )
        dot = tl.sum(x * g, 0)
        correction = tl.where(norm >= EPS, x * dot / tl.maximum(square, EPS * EPS), 0.0)
        result = (g - correction) * factor * temperature
        if TEMP:
            tl.store(DT + row, tl.sum(g * x * factor, 0))
    else:
        result = x * factor * temperature
    tl.store(OUTPUT + b * O0 + s * O1 + h * O2 + i * O3, result.to(tl.float32), i < D)


def cast(x):
    return x.to(torch.float32).to(torch.float64)


def restore(x, value, dtype=None):
    dtype = x.dtype if dtype is None else dtype
    return torch.empty_like(x, dtype=dtype).copy_(value.to(torch.float32).to(dtype))


def info(x, scale):
    work = cast(x)
    eps = torch.finfo(x.dtype).eps
    square = mul(work, work).sum(-1, keepdim=True)
    active = (square >= eps * eps).to(torch.float64)
    safe = mul(square, active) + mul(eps * eps, 1 - active)
    factor = div(scale, Root.apply(safe))
    return work, active, safe, factor


def normalized(x, scale):
    work, active, safe, factor = info(x, scale)
    return mul(work, factor)


def jacobian(x, g, scale):
    work, active, safe, factor = info(x, scale)
    dot = mul(work, g).sum(-1, keepdim=True)
    return mul(g - mul(work, mul(active, div(dot, safe))), factor)


def composite(x, temp, scale):
    y = normalized(x, scale)
    dtype = x.dtype
    if temp is not None:
        y = mul(y, cast(temp)[None, None, :, None])
        dtype = x.dtype if x.dtype == temp.dtype else torch.float32
    return restore(x, y, dtype)


def launch(x, g, temp, out, partial, scale):
    b, length, h, d = x.shape
    backward = g is not None
    fused[(b * length * h,)](
        x,
        x if g is None else g,
        x if temp is None else temp,
        out,
        x if partial is None else partial,
        *x.stride(),
        *(x.stride() if g is None else g.stride()),
        *out.stride(),
        0 if temp is None else temp.stride(0),
        length,
        h,
        d,
        torch.finfo(x.dtype).eps,
        scale,
        triton.next_power_of_2(d),
        backward,
        temp is not None,
    )


class Normalize(torch.autograd.Function):
    @staticmethod
    def forward(x, temp, scale):
        dtype = x.dtype if temp is None or x.dtype == temp.dtype else torch.float32
        out = torch.empty_like(x, dtype=dtype)
        launch(x, None, temp, out, None, scale)
        return out

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, temp, scale = inputs
        ctx.save_for_backward(x, temp)
        ctx.save_for_forward(x, temp)
        ctx.scale = scale

    @staticmethod
    def backward(ctx, g):
        x, temp = ctx.saved_tensors
        if torch.is_grad_enabled():
            grad = cast(g)
            weighted = (
                grad if temp is None else mul(grad, cast(temp)[None, None, :, None])
            )
            dx = restore(x, jacobian(x, weighted, ctx.scale))
            dt = (
                None
                if temp is None
                else restore(temp, mul(normalized(x, ctx.scale), grad).sum((0, 1, 3)))
            )
        else:
            dx = torch.empty_like(x)
            partial = (
                None
                if temp is None
                else torch.empty(x.shape[:-1], device=x.device, dtype=torch.float64)
            )
            launch(x, g, temp, dx, partial, ctx.scale)
            if temp is None:
                dt = None
            else:
                assert partial is not None
                dt = restore(temp, partial.sum((0, 1)))
        return (
            dx if ctx.needs_input_grad[0] else None,
            dt if ctx.needs_input_grad[1] else None,
            None,
        )

    @staticmethod
    def jvp(ctx, gx, gt, gs):
        x, temp = ctx.saved_tensors
        gx = torch.zeros_like(x) if gx is None else gx
        result = jacobian(x, cast(gx), ctx.scale)
        dtype = x.dtype
        if temp is not None:
            gt = torch.zeros_like(temp) if gt is None else gt
            result = mul(result, cast(temp)[None, None, :, None]) + mul(
                normalized(x, ctx.scale), cast(gt)[None, None, :, None]
            )
            dtype = x.dtype if x.dtype == temp.dtype else torch.float32
        return restore(x, result, dtype)

    @staticmethod
    def vmap(vmap_info, dims, x, temp, scale):
        return torch.vmap(composite, in_dims=dims)(x, temp, scale), 0


def traceable(query, key, temperature, scale):
    """ATen expression for compiler lowering; validated with MUSA Inductor.

    Debug/third-party compiler backends retain their own ATen execution policy;
    native eager FP64 mul/div must not be used as a device implementation.
    """
    eps = torch.finfo(query.dtype).eps

    def normalize(value):
        work = cast(value)
        square = (work * work).sum(dim=-1, keepdim=True)
        active = (square >= eps * eps).to(torch.float64)
        denominator = (square * active + eps * eps * (1 - active)).pow(0.5)
        return work * (scale / denominator)

    q = restore(query, normalize(query))
    dtype = key.dtype if key.dtype == temperature.dtype else torch.float32
    k = restore(key, normalize(key) * cast(temperature)[None, None, :, None], dtype)
    return q, k


def forward(query, key, temperature, scale):
    if torch.compiler.is_compiling():
        return traceable(query, key, temperature, scale)
    return Normalize.apply(query, None, scale), Normalize.apply(key, temperature, scale)
