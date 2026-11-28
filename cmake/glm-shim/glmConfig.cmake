# Shim for ohm's cmake/Findglm.cmake: Triton's glm 1.0.1 config exposes glm::glm without
# INTERFACE_INCLUDE_DIRECTORIES, which ohm needs. Point it at the module's headers directly.
set(glm_FOUND TRUE)
set(GLM_INCLUDE_DIRS "/appl/scibuilder-spack/aalto-rhel9/prod/2025.1/gcc/env/software/linux-rhel9-haswell/gcc-13.3.0/glm-1.0.1-y2braim/include")
add_library(glm::glm INTERFACE IMPORTED)
set_target_properties(glm::glm PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${GLM_INCLUDE_DIRS}")
