# cmake/strata_maxwell.cmake - the opt-in Maxwell/Pascal (sm_52 + sm_61) Inkling build path.
#
# STRATA_INK_MAXWELL is a fork-only switch: when ON it accepts only Linux or
# Windows x86-64 with CUDA 12.8/12.9, normalizes both architecture controls to
# real-only sm_52 (and optionally sm_61) before enable_language(CUDA), and leaves
# every other build bit identical.  The predicates below are pure so the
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

# True only for a semicolon list of sm_52 / sm_61 real-only values: 52, 52-real,
# 61, 61-real, or a combination containing 52 (e.g. "52;61", "52-real;61-real").
# native, all, all-major, sm_52, 52-virtual, duplicates and every other value
# are rejected.
function(strata_maxwell_arch_value_supported out value)
  set(_ok TRUE)
  set(_seen52 FALSE)
  set(_seen61 FALSE)
  foreach(_item IN LISTS value)
    if("${_item}" STREQUAL "52" OR "${_item}" STREQUAL "52-real")
      if(_seen52)
        set(_ok FALSE)
        break()
      endif()
      set(_seen52 TRUE)
    elseif("${_item}" STREQUAL "61" OR "${_item}" STREQUAL "61-real")
      if(_seen61)
        set(_ok FALSE)
        break()
      endif()
      set(_seen61 TRUE)
    else()
      set(_ok FALSE)
      break()
    endif()
  endforeach()
  if(NOT _seen52)
    set(_ok FALSE)
  endif()
  set(${out} ${_ok} PARENT_SCOPE)
endfunction()

# Normalize an accepted value to real-only arch tokens (52-real;61-real).
function(strata_maxwell_arch_normalized out value)
  set(_result "")
  foreach(_item IN LISTS value)
    if("${_item}" STREQUAL "52" OR "${_item}" STREQUAL "52-real")
      list(APPEND _result "52-real")
    elseif("${_item}" STREQUAL "61" OR "${_item}" STREQUAL "61-real")
      list(APPEND _result "61-real")
    endif()
  endforeach()
  set(${out} "${_result}" PARENT_SCOPE)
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

# Validate the opt-in Maxwell request and force real-only archs before enable_language(CUDA).
# An explicit sm_52-only request stays 52-real (regression gate); any other accepted
# request or an unset arch defaults to the dual 52-real;61-real fatbin.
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
  set(_strata_maxwell_requested "")
  foreach(_src CMAKE_CUDA_ARCHITECTURES STRATA_INK_CUDA_ARCHS)
    if(DEFINED ${_src} AND NOT "${${_src}}" STREQUAL "")
      strata_maxwell_arch_value_supported(_strata_maxwell_arch_ok "${${_src}}")
      if(NOT _strata_maxwell_arch_ok)
        message(FATAL_ERROR "STRATA_INK_MAXWELL accepts ${_src} of only 52/61 real archs (got '${${_src}}')")
      endif()
      if("${_strata_maxwell_requested}" STREQUAL "")
        set(_strata_maxwell_requested "${${_src}}")
      endif()
    endif()
  endforeach()
  if("${_strata_maxwell_requested}" STREQUAL "" AND DEFINED ENV{CUDAARCHS} AND NOT "$ENV{CUDAARCHS}" STREQUAL "")
    strata_maxwell_arch_value_supported(_strata_maxwell_env_arch_ok "$ENV{CUDAARCHS}")
    if(NOT _strata_maxwell_env_arch_ok)
      message(FATAL_ERROR "STRATA_INK_MAXWELL accepts CUDAARCHS of only 52/61 real archs (got '$ENV{CUDAARCHS}')")
    endif()
    set(_strata_maxwell_requested "$ENV{CUDAARCHS}")
  endif()
  if("${_strata_maxwell_requested}" STREQUAL "")
    set(_strata_maxwell_normalized "52-real;61-real")
  else()
    strata_maxwell_arch_normalized(_strata_maxwell_normalized "${_strata_maxwell_requested}")
  endif()
  set(CMAKE_CUDA_ARCHITECTURES "${_strata_maxwell_normalized}" CACHE STRING "CUDA architectures" FORCE)
  set(STRATA_INK_CUDA_ARCHS "${_strata_maxwell_normalized}" CACHE STRING "Inkling CUDA architectures" FORCE)
endfunction()
