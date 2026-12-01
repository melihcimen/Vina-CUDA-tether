# Need to be modified according to different users
WORK_DIR=$(shell pwd)
BOOST_LIB_PATH=/usr
# CUDA toolkit root. Left unset, this takes nvcc from PATH, then the toolkit this fork was
# built and tested against, then /usr/local/cuda, which is where a standard install puts it.
# Override on the command line:
#   make CUDA_HOME=/usr/local/cuda
# Note for anyone editing this: in a Makefile `$HOME` is read as $(H) followed by OME,
# so it expands to `OME/...`. Use $(HOME) or a variable like the one below.
ifeq ($(origin CUDA_HOME), undefined)
  NVCC_ON_PATH := $(shell command -v nvcc 2>/dev/null)
  ifneq ($(NVCC_ON_PATH),)
    CUDA_HOME := $(patsubst %/bin/nvcc,%,$(NVCC_ON_PATH))
  else ifneq ($(wildcard $(HOME)/cuda126/bin/nvcc),)
    CUDA_HOME := $(HOME)/cuda126
  else
    CUDA_HOME := /usr/local/cuda
  endif
endif
NVCC_COMPILER=$(CUDA_HOME)/bin/nvcc
ifeq ($(wildcard $(NVCC_COMPILER)),)
  $(warning nvcc was not found at $(NVCC_COMPILER). Set CUDA_HOME to your CUDA toolkit root.)
endif
GRID_DIM=-DGRID_DIM1=64 -DGRID_DIM2=128
DOCKING_BOX_SIZE=-DMEDIUM_BOX

# Should not be modified
# Env-compat for the upgraded host (system Boost 1.90 + system gcc 15; nvcc 12.6 host = conda gcc 13.4):
#  1. BOOST_INC_PATH points at a boost-ONLY dir (a symlink boost -> /usr/include/boost), NOT /usr/include.
#     That symlink is committed and its target is absolute, so on a machine whose Boost headers are
#     somewhere else it dangles and the compile fails on the first boost include. Repoint it
#     (ln -sfn /your/include/boost ../boost_inc/boost) rather than adding -I/usr/include here.
#     Adding -I/usr/include would drag the system glibc's <pthread.h> ahead of the conda toolchain's own
#     glibc headers, and the conda libstdc++ then fails on __GTHREAD_COND_INIT. Isolating boost avoids that.
#  2. LIB1 drops -lboost_system: Boost.System has been header-only since 1.69, so 1.90 ships no such lib.
#  3. LIB2 forces the conda runtime libstdc++.so.6 (which exports __cxa_call_terminate@CXXABI_1.3.15 that
#     the system libboost_thread needs) via -l:; the conda gcc-tree link-time libstdc++ lacks that symbol.
#  4. LIB_PATH lists the conda lib dir first (for that libstdc++.so.6) then /usr/lib for the boost .so's.
BOOST_INC_PATH=-I$(WORK_DIR)/../boost_inc
VINA_GPU_INC_PATH=-I$(WORK_DIR)/lib -I$(WORK_DIR)/inc/ -I$(WORK_DIR)/inc/cuda
OPENCL_INC_PATH=
LIB1=-lboost_program_options -lboost_filesystem -lboost_thread
LIB2=-l:libstdc++.so.6 -lstdc++fs
LIB3=-lm -lpthread
LIB_PATH=-L$(CUDA_HOME)/lib -L$(CUDA_HOME)/lib64 -L/usr/lib/x86_64-linux-gnu
SRC=./lib/*.cpp
SRC_CUDA = ./inc/cuda/kernel1.cu ./inc/cuda/kernel2.cu 
MACRO=$(GRID_DIM) -DBOOST_TIMER_ENABLE_DEPRECATED #-DDISPLAY_SUCCESS -DDISPLAY_ADDITION_INFO
# BOOST_TIMER_ENABLE_DEPRECATED: system Boost 1.83 hard-errors on the deprecated
# <boost/timer.hpp> this codebase includes; this suppresses that (env fix, not logic).

all:out
out:./main/main.cpp
	$(NVCC_COMPILER) -o Vina-GPU-2-1-CUDA $(BOOST_INC_PATH) $(VINA_GPU_INC_PATH) $(OPENCL_INC_PATH) $(DOCKING_BOX_SIZE) ./main/main.cpp -O3 $(SRC) $(SRC_CUDA) $(LIB1) $(LIB2) $(LIB3) $(LIB_PATH) $(OPTION) $(MACRO) -DNDEBUG 
source:./main/main.cpp
	$(NVCC_COMPILER) -o Vina-GPU-2-1-CUDA $(BOOST_INC_PATH) $(VINA_GPU_INC_PATH) $(OPENCL_INC_PATH) $(DOCKING_BOX_SIZE) ./main/main.cpp -O3 $(SRC) $(SRC_CUDA) $(LIB1) $(LIB2) $(LIB3) $(LIB_PATH) $(OPTION) $(MACRO) -DNDEBUG -DBUILD_KERNEL_FROM_SOURCE
test_tether_grad:./inc/cuda/tether_grad_gpu_test.cu ./inc/cuda/*.cuh ./inc/*.h
	$(NVCC_COMPILER) -o test_tether_grad $(VINA_GPU_INC_PATH) $(DOCKING_BOX_SIZE) ./inc/cuda/tether_grad_gpu_test.cu -O2 $(LIB2) $(LIB3) $(LIB_PATH) $(OPTION)
clean:
	rm -f Vina-GPU-2-1-CUDA test_tether_grad

# Print the resolved toolkit without building: make show-cuda
show-cuda:
	@echo "CUDA_HOME=$(CUDA_HOME)"
	@echo "NVCC=$(NVCC_COMPILER)"
