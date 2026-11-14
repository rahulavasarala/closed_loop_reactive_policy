cmake_minimum_required(VERSION 3.20)
project(panda_simulation LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(MUJOCO_ROOT "" CACHE PATH "MuJoCo install or Python-package directory")

find_package(Eigen3 REQUIRED)
find_package(glfw3 CONFIG REQUIRED)
find_package(Threads REQUIRED)
find_package(PkgConfig QUIET)

if(PkgConfig_FOUND)
  pkg_check_modules(HIREDIS QUIET IMPORTED_TARGET hiredis)
endif()
if(TARGET PkgConfig::HIREDIS)
  set(HIREDIS_TARGET PkgConfig::HIREDIS)
else()
  find_path(HIREDIS_INCLUDE_DIR hiredis/hiredis.h
    HINTS "$ENV{CONDA_PREFIX}/include" /opt/homebrew/include /usr/local/include)
  find_library(HIREDIS_LIBRARY NAMES hiredis
    HINTS "$ENV{CONDA_PREFIX}/lib" /opt/homebrew/lib /usr/local/lib)
  if(NOT HIREDIS_INCLUDE_DIR OR NOT HIREDIS_LIBRARY)
    message(FATAL_ERROR "Install hiredis or set CONDA_PREFIX to an environment containing it.")
  endif()
  add_library(hiredis::hiredis UNKNOWN IMPORTED)
  set_target_properties(hiredis::hiredis PROPERTIES
    IMPORTED_LOCATION "${HIREDIS_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${HIREDIS_INCLUDE_DIR}")
  set(HIREDIS_TARGET hiredis::hiredis)
endif()

if(NOT MUJOCO_ROOT)
  find_package(Python3 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    execute_process(
      COMMAND "${Python3_EXECUTABLE}" -c "import mujoco, pathlib; print(pathlib.Path(mujoco.__file__).resolve().parent)"
      OUTPUT_VARIABLE MUJOCO_ROOT
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET)
  endif()
endif()

find_path(MUJOCO_INCLUDE_DIR mujoco/mujoco.h
  HINTS "${MUJOCO_ROOT}" "${MUJOCO_ROOT}/include"
  PATH_SUFFIXES include)
find_library(MUJOCO_LIBRARY
  NAMES mujoco
  HINTS "${MUJOCO_ROOT}" "${MUJOCO_ROOT}/lib")
if(NOT MUJOCO_LIBRARY)
  file(GLOB MUJOCO_LIBRARY_CANDIDATES
    "${MUJOCO_ROOT}/libmujoco*.dylib"
    "${MUJOCO_ROOT}/lib/libmujoco*.dylib"
    "${MUJOCO_ROOT}/libmujoco*.so"
    "${MUJOCO_ROOT}/lib/libmujoco*.so")
  if(MUJOCO_LIBRARY_CANDIDATES)
    list(GET MUJOCO_LIBRARY_CANDIDATES 0 MUJOCO_LIBRARY)
  endif()
endif()
if(NOT MUJOCO_INCLUDE_DIR OR NOT MUJOCO_LIBRARY)
  message(FATAL_ERROR "Set MUJOCO_ROOT to a directory containing MuJoCo headers and library.")
endif()

add_library(mujoco::mujoco UNKNOWN IMPORTED)
set_target_properties(mujoco::mujoco PROPERTIES
  IMPORTED_LOCATION "${MUJOCO_LIBRARY}"
  INTERFACE_INCLUDE_DIRECTORIES "${MUJOCO_INCLUDE_DIR}")

add_executable(panda_simulation
  simulation.cpp
  camera_shared_memory.cpp
  redis_client.cpp)
target_compile_definitions(panda_simulation PRIVATE
  PANDA_SCENE_PATH="${CMAKE_CURRENT_SOURCE_DIR}/../franka_emika_panda/scene.xml")
target_link_libraries(panda_simulation PRIVATE
  Eigen3::Eigen
  glfw
  mujoco::mujoco
  ${HIREDIS_TARGET}
  Threads::Threads)
get_filename_component(MUJOCO_LIBRARY_DIR "${MUJOCO_LIBRARY}" DIRECTORY)
set_target_properties(panda_simulation PROPERTIES
  BUILD_RPATH "${MUJOCO_LIBRARY_DIR}")

add_executable(panda_controller
  controller.cpp
  redis_client.cpp)
target_compile_definitions(panda_controller PRIVATE
  PANDA_SCENE_PATH="${CMAKE_CURRENT_SOURCE_DIR}/../franka_emika_panda/scene.xml")
target_link_libraries(panda_controller PRIVATE
  Eigen3::Eigen
  mujoco::mujoco
  ${HIREDIS_TARGET}
  Threads::Threads)
set_target_properties(panda_controller PROPERTIES
  BUILD_RPATH "${MUJOCO_LIBRARY_DIR}")

if(APPLE)
  execute_process(
    COMMAND otool -L "${MUJOCO_LIBRARY}"
    OUTPUT_VARIABLE MUJOCO_OTOOL_OUTPUT
    ERROR_QUIET)
  string(REGEX MATCH "@rpath/mujoco\\.framework/Versions/A/libmujoco[^ ]*"
    MUJOCO_FRAMEWORK_INSTALL_NAME "${MUJOCO_OTOOL_OUTPUT}")
  if(MUJOCO_FRAMEWORK_INSTALL_NAME)
    add_custom_command(TARGET panda_simulation POST_BUILD
      COMMAND install_name_tool -change "${MUJOCO_FRAMEWORK_INSTALL_NAME}"
        "${MUJOCO_LIBRARY}" "$<TARGET_FILE:panda_simulation>")
    add_custom_command(TARGET panda_controller POST_BUILD
      COMMAND install_name_tool -change "${MUJOCO_FRAMEWORK_INSTALL_NAME}"
        "${MUJOCO_LIBRARY}" "$<TARGET_FILE:panda_controller>")
  endif()
endif()
