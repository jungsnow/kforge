"""aiter's Triton sparse-attention prefill kernel (`_sparse_attn_prefill_kernel`) from a fetched aiter tree, next
to the image's pinned aiter.

Only the kernel file is loaded. Its two aiter utility imports are replaced with local equivalents, so no other
module of that aiter version gets imported. The rewritten file is written to disk, not exec'd from a string,
because Triton reads kernel source back through `inspect`. Launch: the gfx942 branch of `pa_prefill_sparse`, with
the attention sink off. EVEN_H / EVEN_D / USE_EXP2 are set for H = 64 and D = 512, as the aiter curator recommends.
"""
import importlib.util
import re
from pathlib import Path

FILE = "aiter/ops/triton/_triton_kernels/attention/sparse_attention_dsv4.py"

SHIM = '''import os


def make_kernel_repr(*args, **kwargs):
    return None


def autotune_configs(family, configs, default_config=None, env=None, default="0"):
    on = os.getenv(env or f"{family}_TRITON_AUTOTUNE", default).strip().lower() in ("1", "true", "yes", "on")
    return configs if on else [default_config if default_config is not None else configs[0]]

'''


def load_kernel(src: Path, alias: str):
    text = (src / FILE).read_text()
    text = text.replace("from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr\n", "")
    text = text.replace("from aiter.ops.triton.utils.tuned_config_utils import autotune_configs\n", "")
    text = re.sub(r"@triton\.jit\(repr=[^)]*\)", "@triton.jit", text)
    path = src / f"kforge_{alias}.py"
    path.write_text(SHIM + text)
    spec = importlib.util.spec_from_file_location(f"kf_vendor_{alias}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._sparse_attn_prefill_kernel


def register(tsm, src: Path, alias: str) -> None:
    import torch
    import triton

    kernel = load_kernel(Path(src), alias)

    @tsm.REG.candidate(alias, lib="aiter-triton", family=tsm.FAMILY, src=f"{src}/{FILE}")
    def prepare(inp, case):
        T, H, D = tsm._dims(inp)
        out = torch.empty(T, H, D, dtype=torch.bfloat16, device=inp.q.device)
        sink = torch.empty(1, dtype=torch.float32, device=inp.q.device)
        block_d = triton.next_power_of_2(D)

        def fn(q, kv, idx, indptr, *, scale):
            n = q.shape[0]
            kernel[lambda META: (n, triton.cdiv(H, META["BLOCK_H"]))](
                q, kv, idx, indptr, sink, out, q.stride(0), q.stride(1), q.stride(2), kv.stride(0), kv.stride(1),
                out.stride(0), out.stride(1), out.stride(2), H, D, kv.shape[0], float(scale),
                HAS_ATTN_SINK=False, BLOCK_D=block_d, USE_EXP2=True, EVEN_H=H % 64 == 0, EVEN_D=D == block_d)
            return out

        return tsm._ragged_prep(fn, inp, inp.kv_cache, notes=f"{alias}: direct launch, sink off")
