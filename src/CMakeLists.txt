cmake_minimum_required(VERSION 3.16)
project(rellis_semantic_mapping CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# ohm's exported targets need glm::glm with include dirs; reuse the shim used to build ohm.
set(glm_DIR "${CMAKE_CURRENT_LIST_DIR}/../cmake/glm-shim" CACHE PATH "")
# RSM_WITH_GPU: build against the CUDA ohm (install_cuda) so SemanticMapper can use GpuMap (--gpu 1).
option(RSM_WITH_GPU "Build with ohm GPU (CUDA) occupancy support" OFF)
if(RSM_WITH_GPU)
  find_package(ohm CONFIG REQUIRED COMPONENTS CUDA)
else()
  find_package(ohm CONFIG REQUIRED)
endif()

add_executable(build_occupancy build_occupancy.cpp)
target_link_libraries(build_occupancy PRIVATE ohm::ohm)

add_executable(export_voxels export_voxels.cpp)
target_link_libraries(export_voxels PRIVATE ohm::ohm)

find_package(PNG REQUIRED)
add_executable(build_semantic_map build_semantic_map.cpp)
target_link_libraries(build_semantic_map PRIVATE ohm::ohm PNG::PNG)
if(RSM_WITH_GPU)
  target_compile_definitions(build_semantic_map PRIVATE RSM_WITH_GPU)
  target_link_libraries(build_semantic_map PRIVATE ${OHM_GPU_LIBRARY})
endif()

add_executable(build_costmap build_costmap.cpp)
target_link_libraries(build_costmap PRIVATE ohm::ohm)
