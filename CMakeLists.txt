cmake_minimum_required(VERSION 3.28.3)
project(unet)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(FetchContent)

# If 'pybind11' directory doesn't exist , download from GitHub
if(NOT EXISTS "${CMAKE_SOURCE_DIR}/pybind11/CMakeLists.txt")
  message(STATUS "pybind11 no encontrado localmente; se descargará de GitHub")
  FetchContent_Declare(pybind11
    GIT_REPOSITORY https://github.com/pybind/pybind11.git
    GIT_TAG v3.0.1
    GIT_SHALLOW TRUE
  )
  set(FETCHCONTENT_UPDATES_DISCONNECTED ON)
  FetchContent_MakeAvailable(pybind11)
else()
  message(STATUS "pybind11 encontrado localmente; usando subdirectorio")
  add_subdirectory(pybind11)
endif()

# LibTorch
set(LIBTORCH_ROOT "${CMAKE_SOURCE_DIR}/lib_cpp/libtorch")
set(LIBTORCH_URL "https://download.pytorch.org/libtorch/cu128/libtorch-shared-with-deps-2.8.0%2Bcu128.zip")
if(NOT EXISTS "${LIBTORCH_ROOT}/share/cmake/Torch/TorchConfig.cmake")
  FetchContent_Declare(libtorch URL ${LIBTORCH_URL} SOURCE_DIR ${LIBTORCH_ROOT})
  FetchContent_GetProperties(libtorch)
  if(NOT libtorch_POPULATED)
    FetchContent_Populate(libtorch)
  endif()
else()
  message(STATUS "LibTorch encontrado en: ${LIBTORCH_ROOT}")
endif()


list(PREPEND CMAKE_PREFIX_PATH "${LIBTORCH_ROOT}")
find_package(Torch REQUIRED)
# Flags recomendados por Torch
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

# Crea un target importado 'Torch::Python' si tu Torch no lo exporta
if(DEFINED TORCH_PYTHON_LIBRARY AND NOT TARGET Torch::Python)
  add_library(Torch::Python INTERFACE IMPORTED)
  target_link_libraries(Torch::Python INTERFACE ${TORCH_PYTHON_LIBRARY})
endif()


message(STATUS "Torch_DIR = ${Torch_DIR}")
message(STATUS "TORCH_LIBRARIES = ${TORCH_LIBRARIES}")
message(STATUS "TORCH_INCLUDE_DIRS = ${TORCH_INCLUDE_DIRS}")
message(STATUS "TORCH_PYTHON_LIBRARY = ${TORCH_PYTHON_LIBRARY}")


# Use poetry
set(Python_EXECUTABLE "${CMAKE_SOURCE_DIR}/unet_python/.venv/bin/python" CACHE FILEPATH "" FORCE)
find_package(Python COMPONENTS Interpreter Development REQUIRED)


add_subdirectory(lib_cpp)
