import os, shutil, subprocess, torch

lines = [
    f"torch {torch.__version__}, CUDA {torch.version.cuda}",
    f"gpu {torch.cuda.get_device_name()}, sum {torch.ones(3, device='cuda').sum().item()}",
    f"cmake {shutil.which('cmake')}, g++ {shutil.which('g++')}",
    f"header found: {os.path.exists('/usr/local/cuda/include/cuda_runtime_api.h')}",
    subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout,
]
with open("results/env.txt", "w") as f:
    f.write("\n".join(lines))
