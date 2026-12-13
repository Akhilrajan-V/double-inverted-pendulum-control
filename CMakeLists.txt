cmake_minimum_required(VERSION 3.20)
project(dip_control VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(DIP_BUILD_TESTS "Build unit tests" ON)
option(DIP_BUILD_VIZ "Build the real-time visualizer (fetches raylib, Dear ImGui, rlImGui)" ON)

include(FetchContent)

# --- Eigen (header-only). Use a system install if present, otherwise fetch 3.4.0.
find_package(Eigen3 3.4 QUIET NO_MODULE)
if(NOT TARGET Eigen3::Eigen)
  set(EIGEN_BUILD_DOC OFF CACHE BOOL "" FORCE)
  set(EIGEN_BUILD_TESTING OFF CACHE BOOL "" FORCE)
  set(EIGEN_BUILD_PKGCONFIG OFF CACHE BOOL "" FORCE)
  set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(eigen
    URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  FetchContent_MakeAvailable(eigen)
endif()

# --- Warnings, applied to our own targets only.
add_library(dip_warnings INTERFACE)
if(MSVC)
  target_compile_options(dip_warnings INTERFACE /W4 /permissive- /utf-8 /bigobj)
else()
  target_compile_options(dip_warnings INTERFACE -Wall -Wextra -Wpedantic -Wshadow -Wconversion)
endif()

# --- Core library
add_library(dip_core
  src/plant/double_inverted_pendulum.cpp
  src/sim/csv_logger.cpp
  src/control/care.cpp
  src/control/lqr.cpp
  src/control/lqi.cpp
  src/control/lqr_controller.cpp
  src/control/lqi_controller.cpp
  src/control/controller_suite.cpp
  src/estimation/noisy_encoders.cpp
  src/estimation/observer.cpp
  src/math/discretize.cpp)
target_include_directories(dip_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(dip_core PUBLIC Eigen3::Eigen PRIVATE dip_warnings)

# --- Apps
add_executable(sim_cli apps/sim_cli.cpp)
target_link_libraries(sim_cli PRIVATE dip_core dip_warnings)
add_executable(lqr_cli apps/lqr_cli.cpp)
target_link_libraries(lqr_cli PRIVATE dip_core dip_warnings)
add_executable(metrics apps/metrics.cpp)
target_link_libraries(metrics PRIVATE dip_core dip_warnings)
add_executable(roa_sweep apps/roa_sweep.cpp)
target_link_libraries(roa_sweep PRIVATE dip_core dip_warnings)

# --- Tests
if(DIP_BUILD_TESTS)
  enable_testing()
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  FetchContent_MakeAvailable(googletest)

  add_executable(dip_tests
    tests/test_plant.cpp
    tests/test_rk4.cpp
    tests/test_care.cpp
    tests/test_lqr.cpp
    tests/test_lqi.cpp
    tests/test_lqi_controller.cpp
    tests/test_noisy_encoders.cpp
    tests/test_observer.cpp
    tests/test_lqg.cpp
    tests/test_csv_logger.cpp
    tests/test_closed_loop.cpp
    tests/test_roa.cpp)
  target_link_libraries(dip_tests PRIVATE dip_core dip_warnings GTest::gtest_main)
  include(GoogleTest)
  gtest_discover_tests(dip_tests)
endif()

# --- Real-time visualizer (raylib + Dear ImGui via rlImGui)
if(DIP_BUILD_VIZ)
  set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(BUILD_GAMES OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(raylib
    URL https://github.com/raysan5/raylib/archive/refs/tags/5.5.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  FetchContent_Declare(imgui
    URL https://github.com/ocornut/imgui/archive/refs/tags/v1.92.7.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  # rlImGui has no releases; pinned to the raylib 5.5 / ImGui 1.92 branch commit.
  FetchContent_Declare(rlimgui
    URL https://github.com/raylib-extras/rlImGui/archive/41cc11a2db4b0262d39ba7c27ed3c6aba58b95c5.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  FetchContent_MakeAvailable(raylib)
  FetchContent_GetProperties(imgui)
  if(NOT imgui_POPULATED)
    FetchContent_Populate(imgui)
  endif()
  FetchContent_GetProperties(rlimgui)
  if(NOT rlimgui_POPULATED)
    FetchContent_Populate(rlimgui)
  endif()

  add_library(rlimgui STATIC
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${rlimgui_SOURCE_DIR}/rlImGui.cpp)
  target_include_directories(rlimgui PUBLIC ${imgui_SOURCE_DIR} ${rlimgui_SOURCE_DIR})
  target_link_libraries(rlimgui PUBLIC raylib)

  add_executable(viz_app apps/viz_app.cpp)
  target_link_libraries(viz_app PRIVATE dip_core rlimgui dip_warnings)
endif()
