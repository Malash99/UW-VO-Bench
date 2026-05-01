"""
Quick smoke test for lietorch_backends GPU operations.
Run after rebuilding DPVO to verify GPU ops don't segfault.
"""
import os, sys
import torch
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "external" / "DPVO"))

_torch_lib = str(Path(torch.__file__).parent / "lib")
if Path(_torch_lib).exists():
    os.add_dll_directory(_torch_lib)
_cuda_bin = Path("C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8/bin")
if _cuda_bin.exists():
    os.add_dll_directory(str(_cuda_bin))

import lietorch_backends
from dpvo.lietorch import SE3, SO3

print("=== lietorch_backends GPU smoke test ===")

# Test 1: basic tensor ops
x = torch.randn(4, 7).cuda()
print(f"1. inv(SE3)... ", end="", flush=True)
y = lietorch_backends.inv(3, x)
print(f"OK shape={y.shape}")

print(f"2. logm(SE3)... ", end="", flush=True)
a = lietorch_backends.logm(3, x)
print(f"OK shape={a.shape}")

print(f"3. expm(SE3)... ", end="", flush=True)
xi = torch.randn(4, 6).cuda()
X = lietorch_backends.expm(3, xi)
print(f"OK shape={X.shape}")

# Test 2: high-level Python API
print(f"4. SE3.Identity... ", end="", flush=True)
G = SE3.Identity(4, device="cuda")
print(f"OK data={G.data.shape}")

print(f"5. G.inv()... ", end="", flush=True)
Ginv = G.inv()
print(f"OK")

print(f"6. G.log()... ", end="", flush=True)
g = G.log()
print(f"OK shape={g.shape}")

print(f"7. SE3.exp(tangent)... ", end="", flush=True)
xi2 = torch.randn(4, 6).cuda()
G2 = SE3.exp(xi2)
print(f"OK data={G2.data.shape}")

print(f"8. G * G2 ... ", end="", flush=True)
G3 = G * G2
print(f"OK")

print(f"9. (G * G2.inv()).log() ... ", end="", flush=True)
delta = (G * G2.inv()).log()
print(f"OK shape={delta.shape}")

print()
print("=== ALL GPU TESTS PASSED ===")
