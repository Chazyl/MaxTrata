// engine/include/strata/core/ink_maxwell_policy.hpp - host-only startup policy for the Maxwell/Pascal (sm_52 + sm_61) build
// MIT License - Copyright (c) 2026 Strata contributors
//
// Pure predicates, no CUDA: the Maxwell backend uses these to require compute capability 5.2 or 6.1 and to
// reject any request for the RTX 50 fast mode before configuration or model allocation. The six names
// are the fast-mode master aliases and their _EXACT variants; a value that begins with '0' (or is empty)
// is the old path. Kept free of CUDA includes so a plain host compiler can unit-test it.
#pragma once

#include <cstdlib>

namespace strata::core {

// Exact gate: the dual-arch build runs on compute capability 5.2 (Maxwell) and 6.1 (Pascal).
inline bool ink_maxwell_cc_ok(int major, int minor) {
    return (major == 5 && minor == 2) || (major == 6 && minor == 1);
}

struct InkMaxwellEnv {
    const char* sm120 = nullptr;
    const char* rtx5090 = nullptr;
    const char* rtx5060ti = nullptr;
    const char* sm120_exact = nullptr;
    const char* rtx5090_exact = nullptr;
    const char* rtx5060ti_exact = nullptr;
};

// One flag requests the fast mode when it is non-null, non-empty and does not begin with '0'.
inline bool ink_maxwell_flag_requested(const char* value) {
    return value != nullptr && value[0] != '\0' && value[0] != '0';
}

inline bool ink_maxwell_env_requested(const InkMaxwellEnv& env) {
    return ink_maxwell_flag_requested(env.sm120)
        || ink_maxwell_flag_requested(env.rtx5090)
        || ink_maxwell_flag_requested(env.rtx5060ti)
        || ink_maxwell_flag_requested(env.sm120_exact)
        || ink_maxwell_flag_requested(env.rtx5090_exact)
        || ink_maxwell_flag_requested(env.rtx5060ti_exact);
}

inline InkMaxwellEnv ink_maxwell_env_from_process() {
    InkMaxwellEnv env;
    env.sm120 = std::getenv("STRATA_INK_SM120");
    env.rtx5090 = std::getenv("STRATA_INK_RTX5090");
    env.rtx5060ti = std::getenv("STRATA_INK_RTX5060TI");
    env.sm120_exact = std::getenv("STRATA_INK_SM120_EXACT");
    env.rtx5090_exact = std::getenv("STRATA_INK_RTX5090_EXACT");
    env.rtx5060ti_exact = std::getenv("STRATA_INK_RTX5060TI_EXACT");
    return env;
}

// Force the master switch to the old path so nothing downstream can re-enable fast mode.
inline void ink_maxwell_force_off() {
#ifdef _WIN32
    _putenv_s("STRATA_INK_SM120", "0");
#else
    setenv("STRATA_INK_SM120", "0", 1);
#endif
}

// Clear all six fast-mode names (used by the unit test between cases).
inline void ink_maxwell_clear_env() {
#ifdef _WIN32
    _putenv_s("STRATA_INK_SM120", "");
    _putenv_s("STRATA_INK_RTX5090", "");
    _putenv_s("STRATA_INK_RTX5060TI", "");
    _putenv_s("STRATA_INK_SM120_EXACT", "");
    _putenv_s("STRATA_INK_RTX5090_EXACT", "");
    _putenv_s("STRATA_INK_RTX5060TI_EXACT", "");
#else
    unsetenv("STRATA_INK_SM120");
    unsetenv("STRATA_INK_RTX5090");
    unsetenv("STRATA_INK_RTX5060TI");
    unsetenv("STRATA_INK_SM120_EXACT");
    unsetenv("STRATA_INK_RTX5090_EXACT");
    unsetenv("STRATA_INK_RTX5060TI_EXACT");
#endif
}

}  // namespace strata::core
