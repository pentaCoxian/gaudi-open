cmake_minimum_required(VERSION 3.16)
project(gaudi-open VERSION 0.7.0 LANGUAGES C CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(GAUDI_OPEN_BUILD_KERNELS "Compile open Gaudi2 TPC kernels with tpc-clang" ON)
option(GAUDI_OPEN_EMBED_KERNELS "Embed compiled TPC kernel binaries into libgaudi_open.so" ON)
option(GAUDI_OPEN_BUILD_TESTS   "Build C/C++ hardware self-tests" ON)
set(GAUDI_OPEN_PREBUILT_KERNELS_DIR "" CACHE PATH "Optional directory of prebuilt *.bin TPC kernels")

# Locate Python3 (for embedding kernels)
find_package(Python3 COMPONENTS Interpreter REQUIRED)

# Build or locate TPC kernel binaries
set(GAUDI_OPEN_KERNELS_BIN_DIR "${CMAKE_CURRENT_BINARY_DIR}/kernels")
file(GLOB GAUDI_OPEN_KERNEL_SRCS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/go_*.c")
set(GAUDI_OPEN_KERNEL_HDR "${CMAKE_CURRENT_SOURCE_DIR}/kernels/open_math.h")

if(GAUDI_OPEN_PREBUILT_KERNELS_DIR)
    set(GAUDI_OPEN_KERNELS_BIN_DIR "${GAUDI_OPEN_PREBUILT_KERNELS_DIR}")
    set(GAUDI_OPEN_KERNELS_TARGET "")
elseif(GAUDI_OPEN_BUILD_KERNELS)
    set(GAUDI_OPEN_KERNELS_STAMP "${CMAKE_CURRENT_BINARY_DIR}/kernels.stamp")
    add_custom_command(
        OUTPUT "${GAUDI_OPEN_KERNELS_STAMP}"
        COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/scripts/build_kernels.sh"
                "${CMAKE_CURRENT_SOURCE_DIR}/kernels"
                "${GAUDI_OPEN_KERNELS_BIN_DIR}"
        COMMAND "${CMAKE_COMMAND}" -E touch "${GAUDI_OPEN_KERNELS_STAMP}"
        DEPENDS ${GAUDI_OPEN_KERNEL_SRCS} "${GAUDI_OPEN_KERNEL_HDR}"
                "${CMAKE_CURRENT_SOURCE_DIR}/scripts/build_kernels.sh"
        COMMENT "Compiling open pure-ALU Gaudi2 TPC kernels (lookup=0)"
    )
    add_custom_target(gaudi_open_kernels ALL DEPENDS "${GAUDI_OPEN_KERNELS_STAMP}")
    set(GAUDI_OPEN_KERNELS_TARGET gaudi_open_kernels)
endif()

set(GAUDI_OPEN_EMBED_SRC "")
if(GAUDI_OPEN_EMBED_KERNELS)
    set(GAUDI_OPEN_EMBED_SRC "${CMAKE_CURRENT_BINARY_DIR}/embedded_kernels.c")
    add_custom_command(
        OUTPUT "${GAUDI_OPEN_EMBED_SRC}"
        COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/scripts/embed_kernels.py"
                "${GAUDI_OPEN_KERNELS_BIN_DIR}"
                "${GAUDI_OPEN_EMBED_SRC}"
        DEPENDS ${GAUDI_OPEN_KERNELS_STAMP}
                "${CMAKE_CURRENT_SOURCE_DIR}/scripts/embed_kernels.py"
        COMMENT "Embedding compiled Gaudi2 TPC kernels into libgaudi_open.so"
    )
endif()

add_library(gaudi_open SHARED
    src/gaudi_open.cpp
    src/go_rdma.cpp
    src/q4_graph.cpp
    src/mme_gen.c
    ${GAUDI_OPEN_EMBED_SRC}
)

if(GAUDI_OPEN_KERNELS_TARGET)
    add_dependencies(gaudi_open ${GAUDI_OPEN_KERNELS_TARGET})
endif()

target_include_directories(gaudi_open
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_compile_options(gaudi_open PRIVATE
    -O2 -Wall -Wextra -Wno-unused-parameter -fvisibility=hidden
)

if(GAUDI_OPEN_EMBED_KERNELS)
    target_compile_definitions(gaudi_open PRIVATE GO_HAS_EMBEDDED_KERNELS=1)
endif()

target_compile_definitions(gaudi_open PRIVATE
    GO_DEFAULT_KERNELS_INSTALL_DIR="${CMAKE_INSTALL_FULL_DATADIR}/gaudi-open/kernels"
)

target_link_libraries(gaudi_open PRIVATE m pthread rt ${CMAKE_DL_LIBS})

set_target_properties(gaudi_open PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION 0
    OUTPUT_NAME gaudi_open
)

add_library(GaudiOpen::gaudi_open ALIAS gaudi_open)

# Tests
if(GAUDI_OPEN_BUILD_TESTS)
    enable_testing()
    add_executable(go_test_core tests/go_test_core.cpp)
    target_link_libraries(go_test_core PRIVATE gaudi_open m pthread)
    target_compile_options(go_test_core PRIVATE -O2 -Wall -Wextra)
    add_test(NAME go_test_core COMMAND go_test_core)

    add_executable(go_test_kernels tests/go_test_kernels.cpp)
    target_link_libraries(go_test_kernels PRIVATE gaudi_open m pthread)
    target_compile_options(go_test_kernels PRIVATE -O2 -Wall -Wextra)
    add_test(NAME go_test_kernels COMMAND go_test_kernels)

    add_executable(go_test_v02 tests/go_test_v02.cpp)
    target_link_libraries(go_test_v02 PRIVATE gaudi_open m pthread)
    target_compile_options(go_test_v02 PRIVATE -O2 -Wall -Wextra)
    add_test(NAME go_test_v02 COMMAND go_test_v02)

    add_executable(go_test_v03 tests/go_test_v03.cpp)
    target_link_libraries(go_test_v03 PRIVATE gaudi_open m pthread)
    target_compile_options(go_test_v03 PRIVATE -O2 -Wall -Wextra)
    add_test(NAME go_test_v03 COMMAND go_test_v03)

    add_executable(go_test_v04 tests/go_test_v04.cpp)
    target_link_libraries(go_test_v04 PRIVATE gaudi_open m pthread)
    target_compile_options(go_test_v04 PRIVATE -O2 -Wall -Wextra)
    add_test(NAME go_test_v04 COMMAND go_test_v04)

    add_executable(go_test_v05 tests/go_test_v05.cpp)
    target_link_libraries(go_test_v05 PRIVATE gaudi_open m pthread)
    target_compile_options(go_test_v05 PRIVATE -O2 -Wall -Wextra)
    add_test(NAME go_test_v05 COMMAND go_test_v05)

    add_executable(go_test_v06 tests/go_test_v06.cpp)
    target_link_libraries(go_test_v06 PRIVATE gaudi_open m pthread)
    target_compile_options(go_test_v06 PRIVATE -O2 -Wall -Wextra)
    add_test(NAME go_test_v06 COMMAND go_test_v06)

    add_executable(go_test_v07 tests/go_test_v07.cpp)
    target_link_libraries(go_test_v07 PRIVATE gaudi_open m pthread)
    target_compile_options(go_test_v07 PRIVATE -O2 -Wall -Wextra)
    add_test(NAME go_test_v07 COMMAND go_test_v07)
endif()

# Install & package config
set(GAUDI_OPEN_INSTALL_KERNELSDIR "${CMAKE_INSTALL_DATADIR}/gaudi-open/kernels")

install(TARGETS gaudi_open
    EXPORT GaudiOpenTargets
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
)
install(FILES include/gaudi_open.h DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(DIRECTORY "${GAUDI_OPEN_KERNELS_BIN_DIR}/"
    DESTINATION "${GAUDI_OPEN_INSTALL_KERNELSDIR}"
    FILES_MATCHING PATTERN "*.bin"
)

file(RELATIVE_PATH GAUDI_OPEN_PC_PREFIX_REL "/${CMAKE_INSTALL_LIBDIR}/pkgconfig" "/")
string(REGEX REPLACE "/$" "" GAUDI_OPEN_PC_PREFIX_REL "${GAUDI_OPEN_PC_PREFIX_REL}")
configure_file(cmake/gaudi-open.pc.in "${CMAKE_CURRENT_BINARY_DIR}/gaudi-open.pc" @ONLY)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/gaudi-open.pc"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig"
)

configure_package_config_file(
    cmake/GaudiOpenConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/GaudiOpenConfig.cmake"
    INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/GaudiOpen"
    PATH_VARS GAUDI_OPEN_INSTALL_KERNELSDIR
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/GaudiOpenConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)
install(EXPORT GaudiOpenTargets
    NAMESPACE GaudiOpen::
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/GaudiOpen"
)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/GaudiOpenConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/GaudiOpenConfigVersion.cmake"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/GaudiOpen"
)
