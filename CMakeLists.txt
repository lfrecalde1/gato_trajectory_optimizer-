cmake_minimum_required(VERSION 3.18)
project(gato_trajectory_optimizer LANGUAGES CXX CUDA)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

if(NOT CMAKE_CUDA_STANDARD)
  set(CMAKE_CUDA_STANDARD 17)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

set(GATO_KNOT_POINTS "16" CACHE STRING "Compile-time horizon length for GATO")
set(GATO_BATCH_SIZE "16" CACHE STRING "Compile-time batch size for GATO")

if(NOT CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 89 86 75)
endif()

set(GATO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../GATO")
if(NOT EXISTS "${GATO_ROOT}/gato/bsqp/bsqp.cuh")
  message(FATAL_ERROR "Expected local GATO checkout at ${GATO_ROOT}")
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(CUDAToolkit REQUIRED)

add_executable(gato_bsqp_node
  src/gato_bsqp_node.cpp
  src/gato_bsqp_solver.cu
)

target_include_directories(gato_bsqp_node PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  "${GATO_ROOT}/gato"
)

target_compile_definitions(gato_bsqp_node PRIVATE
  KNOT_POINTS=${GATO_KNOT_POINTS}
  PLANT_INDY7=1
  GATO_BATCH_SIZE=${GATO_BATCH_SIZE}
)

ament_target_dependencies(gato_bsqp_node
  rclcpp
  std_msgs
)
target_link_libraries(gato_bsqp_node CUDA::cudart)
set_target_properties(gato_bsqp_node PROPERTIES
  CUDA_SEPARABLE_COMPILATION ON
)

install(TARGETS
  gato_bsqp_node
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY include/
  DESTINATION include
)

ament_export_include_directories(include)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  set(ament_cmake_copyright_FOUND TRUE)
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
