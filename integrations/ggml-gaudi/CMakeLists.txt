# SPDX-License-Identifier: MIT
# ggml-gaudi CMakeLists.txt — Links against standalone gaudi-open (libgaudi_open.so).
set(GGML_GAUDI_OPEN_DIR "" CACHE PATH "Optional path to gaudi-open build or install prefix")

if(GGML_GAUDI_OPEN_DIR)
    find_library(GAUDI_OPEN_LIB
        NAMES gaudi_open
        PATHS "${GGML_GAUDI_OPEN_DIR}/build" "${GGML_GAUDI_OPEN_DIR}/lib" "${GGML_GAUDI_OPEN_DIR}/lib64" "${GGML_GAUDI_OPEN_DIR}"
        NO_DEFAULT_PATH
        REQUIRED
    )
    find_path(GAUDI_OPEN_INCLUDE_DIR
        NAMES gaudi_open.h
        PATHS "${GGML_GAUDI_OPEN_DIR}/include" "${GGML_GAUDI_OPEN_DIR}"
        NO_DEFAULT_PATH
        REQUIRED
    )
else()
    find_package(GaudiOpen QUIET)
    if(GaudiOpen_FOUND)
        set(GAUDI_OPEN_TARGET GaudiOpen::gaudi_open)
    else()
        find_library(GAUDI_OPEN_LIB NAMES gaudi_open REQUIRED)
        find_path(GAUDI_OPEN_INCLUDE_DIR NAMES gaudi_open.h REQUIRED)
    endif()
endif()

ggml_add_backend_library(ggml-gaudi
    ggml-gaudi.cpp
)

if(TARGET GaudiOpen::gaudi_open)
    target_link_libraries(ggml-gaudi PRIVATE GaudiOpen::gaudi_open)
else()
    target_include_directories(ggml-gaudi PRIVATE "${GAUDI_OPEN_INCLUDE_DIR}")
    target_link_libraries(ggml-gaudi PRIVATE ${GAUDI_OPEN_LIB})
    get_filename_component(GAUDI_OPEN_LIB_DIR "${GAUDI_OPEN_LIB}" DIRECTORY)
    set_target_properties(ggml-gaudi PROPERTIES
        BUILD_RPATH "${GAUDI_OPEN_LIB_DIR}"
        INSTALL_RPATH "${GAUDI_OPEN_LIB_DIR}"
    )
endif()
