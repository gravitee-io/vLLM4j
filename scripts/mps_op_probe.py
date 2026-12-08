#
# Copyright © 2015 The Gravitee team (http://gravitee.io)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""Checks each operation of d3-edge's vision tower on MPS against the CPU.

d3-edge (Qwen3.5 vision, bfloat16) reads a solid red image as red on Apple
silicon and as blue on the CircleCI macOS executor. This runs every operation
the vision tower uses, at its shapes (256 patches of 3x2x16x16 values, width
768, 12 heads of 64, MLP 3072, merger 3072 -> 1024), on MPS in bfloat16, and
compares each result with the same operation on the CPU in float32 from the
same bfloat16 inputs. An operation the GPU computes wrong stands out by name.

Usage: python mps_op_probe.py   (exits 1 if any operation is off)
"""

from __future__ import annotations

import platform
import sys

import torch
import torch.nn.functional as F

TOLERANCE = 0.015  # relative error: bfloat16 stays under 0.006, a dropped bias is 0.02-0.03


def main() -> int:
    if not torch.backends.mps.is_available():
        print("MPS is not available")
        return 1
    print(f"torch {torch.__version__}, macOS {platform.mac_ver()[0]}")
    torch.manual_seed(0)
    bf16 = torch.bfloat16

    def rand(*shape: int, scale: float = 1.0) -> torch.Tensor:
        return (torch.randn(*shape) * scale).to(bf16)

    patches = rand(256, 1536)
    hidden = rand(256, 768)
    w_patch, b_patch = rand(768, 1536, scale=0.02), rand(768, scale=0.02)
    w_qkv, b_qkv = rand(2304, 768, scale=0.02), rand(2304, scale=0.02)
    w_fc1, w_fc2 = rand(3072, 768, scale=0.02), rand(768, 3072, scale=0.02)
    ln_w, ln_b = rand(768), rand(768, scale=0.1)
    q, k, v = rand(1, 12, 256, 64), rand(1, 12, 256, 64), rand(1, 12, 256, 64)
    cos, sin = rand(256, 64), rand(256, 64)
    pos_table = rand(2304, 768)
    pos_index = torch.randint(0, 2304, (4, 256))
    pos_weight = torch.rand(4, 256, 1).to(bf16)
    merged = rand(64, 3072)
    w_m1, w_m2 = rand(3072, 3072, scale=0.02), rand(1024, 3072, scale=0.02)
    pixels32 = torch.randn(256, 1536)

    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

    ops = {
        "float32 -> bfloat16 cast": lambda d: pixels32.to(d).to(bf16),
        "patch embed linear 1536->768": lambda d: F.linear(
            patches.to(d), w_patch.to(d), b_patch.to(d)
        ),
        "layer norm 768": lambda d: F.layer_norm(
            hidden.to(d), (768,), ln_w.to(d), ln_b.to(d), 1e-6
        ),
        "qkv linear 768->2304": lambda d: F.linear(
            hidden.to(d), w_qkv.to(d), b_qkv.to(d)
        ),
        "rotary (rotate half)": lambda d: hidden.to(d)[:, :64] * cos.to(d)
        + rotate_half(hidden.to(d)[:, :64]) * sin.to(d),
        "sdpa 12x256x64, no mask": lambda d: F.scaled_dot_product_attention(
            q.to(d), k.to(d), v.to(d), is_causal=False, scale=0.125
        ),
        "mlp fc1 768->3072": lambda d: F.linear(hidden.to(d), w_fc1.to(d)),
        "gelu tanh": lambda d: F.gelu(
            F.linear(hidden.to(d), w_fc1.to(d)), approximate="tanh"
        ),
        "mlp fc2 3072->768": lambda d: F.linear(
            F.linear(hidden.to(d), w_fc1.to(d)), w_fc2.to(d)
        ),
        "position embedding gather": lambda d: (
            pos_table.to(d)[pos_index.to(d)] * pos_weight.to(d)
        ).sum(0),
        "merger fc1 3072->3072 + gelu": lambda d: F.gelu(
            F.linear(merged.to(d), w_m1.to(d))
        ),
        "merger fc2 3072->1024": lambda d: F.linear(merged.to(d), w_m2.to(d)),
    }

    bad = []
    print(f"{'operation':34} {'max |err|':>10} {'rel err':>9}")
    for name, op in ops.items():
        try:
            expected = op("cpu").float()
            actual = op("mps").float().cpu()
        except Exception as exc:  # noqa: BLE001
            print(f"{name:34} FAILED: {type(exc).__name__}: {exc}"[:200])
            bad.append(name)
            continue
        err = (actual - expected).abs().max().item()
        rel = err / max(expected.abs().max().item(), 1e-6)
        flag = "  <-- WRONG" if rel > TOLERANCE or rel != rel else ""
        print(f"{name:34} {err:10.4f} {rel:9.4f}{flag}")
        if flag:
            bad.append(name)
    print("All operations match the CPU." if not bad else f"Off on MPS: {', '.join(bad)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
