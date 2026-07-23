# Need to be modified according to different users
WORK_DIR=/home/melih/Vina-CUDA/Vina-CUDA_v1.1
BOOST_LIB_PATH=/usr
NVCC_COMPILER=/home/melih/cuda126/bin/nvcc
GRID_DIM=-DGRID_DIM1=64 -DGRID_DIM2=128
DOCKING_BOX_SIZE=-DSMALL_BOX

# Should not be modified
# Adapted for system Boost 1.83 (headers in /usr/include, libs in /usr/lib/x86_64-linux-gnu):
# link -lboost_thread instead of compiling boost's thread.cpp/once.cpp from a source tree.
BOOST_INC_PATH=-I/usr/include
VINA_GPU_INC_PATH=-I$(WORK_DIR)/lib -I$(WORK_DIR)/inc/ -I$(WORK_DIR)/inc/cuda
OPENCL_INC_PATH=
LIB1=-lboost_program_options -lboost_system -lboost_filesystem -lboost_thread
LIB2=-lstdc++ -lstdc++fs
LIB3=-lm -lpthread
LIB_PATH=-L/usr/lib/x86_64-linux-gnu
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
clean:
	rm Vina-GPU-2-1-CUDA
