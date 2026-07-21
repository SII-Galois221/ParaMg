set(PARAMG_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include")
set(util_head_dir "${PROJECT_SOURCE_DIR}/util/include/")

find_package(Eigen3 CONFIG REQUIRED)
find_package(OpenMesh CONFIG REQUIRED)

# ==============================================================
#  ParaMg library (header + implementation)
# ==============================================================

add_library(paramg_lib STATIC
    src/ParaMg.cpp
    include/ParaMg.h
)

target_include_directories(paramg_lib PUBLIC
    ${PARAMG_INCLUDE_DIR}
    ${util_head_dir}
    ${VCPKG_INCLUDE_DIR}
)

target_link_libraries(paramg_lib PUBLIC
    meshutil
    Eigen3::Eigen
)

target_compile_definitions(paramg_lib PUBLIC -D_USE_MATH_DEFINES)

# ==============================================================
#  generate_hierarchy: build prolongation .bin from .paramg + mesh
# ==============================================================

add_executable(generate_hierarchy
    generate_hierarchy.cpp
)

target_include_directories(generate_hierarchy PRIVATE
    ${PARAMG_INCLUDE_DIR}
    ${util_head_dir}
    ${VCPKG_INCLUDE_DIR}
)

target_link_libraries(generate_hierarchy PRIVATE
    paramg_lib
    meshutil
    Eigen3::Eigen
)

target_compile_definitions(generate_hierarchy PRIVATE -D_USE_MATH_DEFINES)
