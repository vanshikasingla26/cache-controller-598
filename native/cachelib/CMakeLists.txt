# In-place tuning inside CacheLib. Build CacheLib first with its getdeps.py into a scratch directory, then:
#   P=$(ls -d <scratch>/installed/* | tr '\n' ';')
#   cmake -S native/cachelib -B native/cachelib/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$P" \
#         -DCL_INSTALLED=<scratch>/installed && cmake --build native/cachelib/build
cmake_minimum_required(VERSION 3.12)
project(mm2q_tune CXX)
set(CMAKE_CXX_STANDARD 20)
find_package(GTest REQUIRED)
find_package(magic_enum CONFIG REQUIRED)
file(GLOB NUMA_LIB "${CL_INSTALLED}/numa-*/lib/libnuma.a")
add_library(NUMA::NUMA INTERFACE IMPORTED)
set_target_properties(NUMA::NUMA PROPERTIES INTERFACE_LINK_LIBRARIES "${NUMA_LIB}")
find_package(cachelib CONFIG REQUIRED PATHS "${CL_INSTALLED}/cachelib/lib/cmake/cachelib" NO_DEFAULT_PATH)
add_executable(mm2q_tune mm2q_tune.cpp)
target_include_directories(mm2q_tune PRIVATE "${CL_INSTALLED}/cachelib/include")
target_link_libraries(mm2q_tune cachelib)
