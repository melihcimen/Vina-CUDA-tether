# Vina-CUDA toolchain environment (userspace CUDA 12.6 via micromamba, no sudo).
# Source this before every build or run:  source /home/melih/Vina-CUDA/cuda_env.sh
#
# Provenance (see memory/vina-cuda-port.md): the system had libcuda runtime but NO
# toolkit. nvcc was installed with:
#   micromamba create -p /home/melih/cuda126 -c conda-forge cuda-toolkit=12.6 gxx=13
# CUDA 12.6 (not 12.2) is required because system gcc is 13.3 and 12.2 rejects gcc>12.
# libcuda.so.1 for the RTX 4050 comes from the WSL driver dir /usr/lib/wsl/lib.

export CUDA_HOME=/home/melih/cuda126
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib:/usr/lib/wsl/lib:$LD_LIBRARY_PATH"

# Vina-CUDA's large static arrays overflow the default 8 MB stack.
ulimit -s unlimited

# Build recipe (from Vina-CUDA_v1.1/, RTX 4050 = sm_89):
#   make source OPTION="-arch=sm_89 -Xcompiler -w -DBOOST_TIMER_ENABLE_DEPRECATED"
# After editing model.h (widely-included) run `make clean` first.
