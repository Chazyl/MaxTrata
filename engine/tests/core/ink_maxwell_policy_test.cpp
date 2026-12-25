// engine/tests/core/ink_maxwell_policy_test.cpp - hermetic unit test for the Maxwell startup policy
// MIT License - Copyright (c) 2026 Strata contributors
//
// Standard library only. Every case clears all six fast-mode variables before and after itself so no
// value leaks between cases. Compile directly (no CMake target):
//   g++ -std=c++17 -O2 -I engine/include engine/tests/core/ink_maxwell_policy_test.cpp -o /tmp/t
#include <cassert>
#include <cstdio>
#include <cstdlib>

#include "strata/core/ink_maxwell_policy.hpp"

using namespace strata::core;

static void set_var(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

static bool requested_now() {
    return ink_maxwell_env_requested(ink_maxwell_env_from_process());
}

int main() {
    // --- compute capability matrix: 5.2 and 6.1 are accepted ---
    ink_maxwell_clear_env();
    assert(ink_maxwell_cc_ok(5, 2));
    assert(ink_maxwell_cc_ok(6, 1));
    assert(!ink_maxwell_cc_ok(5, 0));
    assert(!ink_maxwell_cc_ok(5, 3));
    assert(!ink_maxwell_cc_ok(6, 0));
    assert(!ink_maxwell_cc_ok(6, 2));
    assert(!ink_maxwell_cc_ok(7, 0));
    assert(!ink_maxwell_cc_ok(8, 0));
    assert(!ink_maxwell_cc_ok(8, 9));
    assert(!ink_maxwell_cc_ok(12, 0));
    ink_maxwell_clear_env();

    // --- environment matrix: each of the six names in isolation ---
    const char* names[6] = {
        "STRATA_INK_SM120", "STRATA_INK_RTX5090", "STRATA_INK_RTX5060TI",
        "STRATA_INK_SM120_EXACT", "STRATA_INK_RTX5090_EXACT", "STRATA_INK_RTX5060TI_EXACT",
    };
    const char* truthy[3] = {"1", "true", "yes"};
    for (const char* name : names) {
        // unset requests nothing
        ink_maxwell_clear_env();
        assert(!requested_now());

        // "0" requests nothing
        set_var(name, "0");
        assert(!requested_now());

        // each truthy value requests the fast mode
        for (const char* value : truthy) {
            ink_maxwell_clear_env();
            set_var(name, value);
            assert(requested_now());
        }

        ink_maxwell_clear_env();
    }

    // --- force-off transition: only the master is set ---
    ink_maxwell_clear_env();
    set_var("STRATA_INK_SM120", "1");
    assert(requested_now());
    ink_maxwell_force_off();
    assert(!requested_now());
    ink_maxwell_clear_env();

    std::printf("PASS\n");
    return 0;
}
