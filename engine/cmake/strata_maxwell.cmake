# cmake/strata_maxwell.cmake - the opt-in Maxwell (sm_52) Inkling build path.
#
# STRATA_INK_MAXWELL is a fork-only switch: when ON it accepts only Linux or
# Windows x86-64 with CUDA 12.8/12.9, normalizes both architecture controls to
# the real-only 52-real value before enable_language(CUDA), and leaves every
# other build bit identical.  The predicates below are pure so the
# configure-only matrix test (tests/cmake/ink_maxwell_test.cmake) can exercise
# them without a compiler.

# True only for Linux or Windows on x86-64 (CMake's x86_64 / AMD64 spellings).
function(strata_maxwell_platform_supported out system_name processor)
  if(("${system_name}" STREQUAL "Linux" OR "${system_name}" STREQUAL "Windows")
     AND ("${processor}" STREQUAL "x86_64" OR "${processor}" STREQUAL "AMD64"))
    set(${out} TRUE PARENT_SCOPE)
  else()
    set(${out} FALSE PARENT_SCOPE)
  endif()
endfunction()

# True only for the exact architecture inputs 52 or 52-real.  Lists, native, all,
# all-major, sm_52, 52-virtual and every other value are rejected.
function(strata_maxwell_arch_value_supported out value)
  if("${value}" STREQUAL "52" OR "${value}" STREQUAL "52-real")
    set(${out} TRUE PARENT_SCOPE)
  else()
    set(${out} FALSE PARENT_SCOPE)
  endif()
endfunction()

# True for CUDA 12.8 <= version < 13.0 (CUDA 13 dropped sm_52).
function(strata_maxwell_cuda_version_supported out version)
  if("${version}" STREQUAL "")
    set(${out} FALSE PARENT_SCOPE)
    return()
  endif()
  if(NOT "${version}" VERSION_LESS "12.8" AND "${version}" VERSION_LESS "13.0")
    set(${out} TRUE PARENT_SCOPE)
  else()
    set(${out} FALSE PARENT_SCOPE)
  endif()
endfunction()

# Validate the opt-in Maxwell request and force 52-real before enable_language(CUDA).
# No-op when STRATA_INK_MAXWELL is not ON, so the upstream default path is unchanged.
# Every rejection names STRATA_INK_MAXWELL for stable configure-rejection checks.
function(strata_maxwell_validate_and_normalize)
  if(NOT STRATA_INK_MAXWELL)
    return()
  endif()
  if(NOT STRATA_ENABLE_CUDA)
    message(FATAL_ERROR "STRATA_INK_MAXWELL requires STRATA_ENABLE_CUDA=ON")
  endif()
  if(STRATA_HIP_GFX906 OR STRATA_ENABLE_HIP)
    message(FATAL_ERROR "STRATA_INK_MAXWELL is a CUDA build and cannot be combined with STRATA_HIP_GFX906 or STRATA_ENABLE_HIP")
  endif()
  strata_maxwell_platform_supported(_strata_maxwell_platform "${CMAKE_SYSTEM_NAME}" "${CMAKE_SYSTEM_PROCESSOR}")
  if(NOT _strata_maxwell_platform)
    message(FATAL_ERROR "STRATA_INK_MAXWELL requires Linux or Windows x86-64 (got system '${CMAKE_SYSTEM_NAME}', processor '${CMAKE_SYSTEM_PROCESSOR}')")
  endif()
  if(DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "")
    strata_maxwell_arch_value_supported(_strata_maxwell_arch_ok "${CMAKE_CUDA_ARCHITECTURES}")
    if(NOT _strata_maxwell_arch_ok)
      message(FATAL_ERROR "STRATA_INK_MAXWELL accepts CMAKE_CUDA_ARCHITECTURES of only 52 or 52-real (got '${CMAKE_CUDA_ARCHITECTURES}')")
    endif()
  endif()
  if(DEFINED STRATA_INK_CUDA_ARCHS AND NOT "${STRATA_INK_CUDA_ARCHS}" STREQUAL "")
    strata_maxwell_arch_value_supported(_strata_maxwell_ink_arch_ok "${STRATA_INK_CUDA_ARCHS}")
    if(NOT _strata_maxwell_ink_arch_ok)
      message(FATAL_ERROR "STRATA_INK_MAXWELL accepts STRATA_INK_CUDA_ARCHS of only 52 or 52-real (got '${STRATA_INK_CUDA_ARCHS}')")
    endif()
  endif()
  if((NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "")
     AND DEFINED ENV{CUDAARCHS} AND NOT "$ENV{CUDAARCHS}" STREQUAL "")
    strata_maxwell_arch_value_supported(_strata_maxwell_env_arch_ok "$ENV{CUDAARCHS}")
    if(NOT _strata_maxwell_env_arch_ok)
      message(FATAL_ERROR "STRATA_INK_MAXWELL accepts CUDAARCHS of only 52 or 52-real (got '$ENV{CUDAARCHS}')")
    endif()
  endif()
  set(CMAKE_CUDA_ARCHITECTURES "52-real" CACHE STRING "CUDA architectures" FORCE)
  set(STRATA_INK_CUDA_ARCHS "52-real" CACHE STRING "Inkling CUDA architectures" FORCE)
endfunction()
