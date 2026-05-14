add_subdirectory(copy-gen)
add_subdirectory(tilelang-opt)

# Ensure tools are part of the default build (otherwise Ninja's all
# target may skip executables in out-of-tree CMake configurations).
add_custom_target(tilelang-tools ALL)
add_dependencies(tilelang-tools copy-gen tilelang-opt)
