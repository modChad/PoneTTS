"""Checks the exact voice-blend fix against the old add/subtract method.

Uses small dummy layers (not the real model), so it takes seconds. Run inside
the PoneTTS container, against the edited server.py copied in:
    docker cp server/server.py pone-ttsmod:/tmp/server_new.py
    docker exec -i pone-ttsmod python3 - /tmp/server_new.py < tests/test_blend_exact.py
"""
import ast, os, sys, time
from pathlib import Path
from typing import Optional

import torch

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "server/server.py").read_text(encoding="utf-8")
FUNCS = ("_available_ram_bytes", "_blend_exact_base", "_blend_shift_locked", "_blend_rebuild")
tree = ast.parse(SRC)
defs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in FUNCS]
assert len(defs) == len(FUNCS), "server.py doesn't have the exact-blend code; copy the edited file in"
CODE = compile(ast.Module(defs, []), "server.py", "exec")

DEV = "cuda" if torch.cuda.is_available() else "cpu"
LAYERS, OUT, IN, R, SCALING = 8, 512, 512, 16, 2.0
SWITCHES = 3000


class HTTPException(Exception):
    def __init__(self, status_code=500, detail=""):
        super().__init__(detail)


def run(mode: str) -> None:
    torch.manual_seed(0)
    model = torch.nn.Module()
    model.layers = torch.nn.Sequential(*[torch.nn.Linear(IN, OUT, bias=False) for _ in range(LAYERS)])
    model = model.to(DEV, torch.bfloat16)
    original = {f"layers.{i}": l.weight.detach().clone() for i, l in enumerate(model.layers)}
    factors = {n: (torch.randn(R, IN) * 0.05, torch.randn(OUT, R) * 0.05) for n in original}

    class Runner:
        pass
    runner = Runner(); runner.model = model
    ns = dict(torch=torch, time=time, os=os, Path=Path, Optional=Optional, HTTPException=HTTPException,
              print=lambda *a, **k: None, _runner=runner, _blend_load_factors=lambda: factors,
              _blend_scale=1.0, _blend_scaling=SCALING, _blend_base=None, _blend_base_scale=1.0,
              _blend_exact_mode=None, _BLEND_CHUNK_ROWS=64, _BLEND_RETRIES=3, _BLEND_EXACT_CHUNK_BYTES=32 * 2**20,
              BLEND_EXACT_SPARE_BYTES=4 * 2**30, BLEND_EXACT_ENV=mode)
    exec(CODE, ns)

    t0 = time.time()
    for i in range(SWITCHES):
        ns["_blend_shift_locked"](0.35 if i % 2 == 0 else 1.0)   # ends on 1.0
    secs = time.time() - t0
    back = max((l.weight.float() - original[f"layers.{i}"].float()).abs().max().item()
               for i, l in enumerate(model.layers))

    ns["_blend_shift_locked"](0.35)   # one more: compare with a clean 0.35 blend
    wrong = 0.0
    for i, l in enumerate(model.layers):
        A, B = factors[f"layers.{i}"]
        ref = (original[f"layers.{i}"].float() + (B.to(DEV) @ A.to(DEV)) * (SCALING * (0.35 - 1.0))).to(torch.bfloat16)
        wrong = max(wrong, (l.weight.float() - ref.float()).abs().max().item())
    label = "exact (new)" if mode == "1" else "add/subtract (old)"
    print(f"{label:20s} after {SWITCHES} switches: back at 1.0 off by {back:.6f}, "
          f"at 0.35 off by {wrong:.6f}  ({secs:.1f}s)")


print(f"device: {DEV}")
run("0")
run("1")
print("PASS if the exact line shows 0.000000 for both; the old line shows the drift it fixes.")
