pybind11_add_module(unet_lib unet.cpp)


if(UNIX AND NOT APPLE)
  target_link_options(unet_lib PRIVATE -Wl,--no-as-needed)
endif()

if(TARGET Torch::Torch)
  target_link_libraries(unet_lib PRIVATE Torch::Torch)
else()
  target_link_libraries(unet_lib PRIVATE ${TORCH_LIBRARIES})
  target_include_directories(unet_lib PRIVATE ${TORCH_INCLUDE_DIRS})
endif()


# Torch Python (casters)
if(TARGET Torch::Python)
  target_link_libraries(unet_lib PRIVATE Torch::Python)
elseif(DEFINED TORCH_PYTHON_LIBRARY)
  target_link_libraries(unet_lib PRIVATE ${TORCH_PYTHON_LIBRARY})
else()
  target_link_libraries(unet_lib PRIVATE "${LIBTORCH_ROOT}/lib/libtorch_python.so")
endif()

set_target_properties(unet_lib PROPERTIES
  OUTPUT_NAME "unet_lib"
  LIBRARY_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/unet_python/src/lib"
  RUNTIME_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/unet_python/src/lib"
  BUILD_RPATH  "${LIBTORCH_ROOT}/lib"   # para que Python encuentre las .so al importar
  INSTALL_RPATH "${LIBTORCH_ROOT}/lib"
)
