"""Build definitions for YNNPACK.
"""

load("@bazel_skylib//lib:selects.bzl", "selects")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("//:generated_file.bzl", "generated_file")
load("//:register_extension_info.bzl", "register_extension_info")

def define_build_option(name, default_all = [], default_any = []):
    """Defines a build flag `name` that is explicitly true or false, all(default_all), or any(default_any).

    Args:
      name: The name of the build flag to define.
      default_all: A list of conditions that must all be true for the flag to be enabled by default.
      default_any: A list of conditions for the flag to be enabled by default if any are true.
    """
    explicit_true = name + "_explicit_true"
    explicit_false = name + "_explicit_false"
    default = explicit_true
    if default_all or default_any:
        default = name + "_enabled_by_default"
        selects.config_setting_group(
            name = default,
            match_all = default_all,
            match_any = default_any,
        )

    native.config_setting(
        name = explicit_true,
        define_values = {name: "true"},
    )

    native.config_setting(
        name = explicit_false,
        define_values = {name: "false"},
    )

    native.alias(
        name = name,
        actual = select({
            explicit_true: ":" + explicit_true,
            explicit_false: ":" + explicit_true,
            "//conditions:default": ":" + default,
        }),
    )

def _map_arch_copts_to_msvc(copts):
    """Maps GNU-style target architecture compiler options to Microsoft Visual Studio compiler options."""

    if any([c.startswith("-mavx512") or c.startswith("-mamx") for c in copts]):
        return ["/arch:AVX512"]
    elif any([c in ["-mavx2"] for c in copts]):
        return ["/arch:AVX2"]
    elif any([c in ["-mavx", "-mfma", "-mf16c"] for c in copts]):
        return ["/arch:AVX"]
    elif any([c in ["-msse2", "-mssse3", "-msse4.1"] for c in copts]):
        return ["/arch:SSE2"]
    else:
        return []

_AVX512_COPTS = ["-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512dq"]

def _copts_for_compiler(copts):
    return select({
        "@rules_cc//cc/compiler:clang-cl": ["/clang:" + i for i in copts],
        "@rules_cc//cc/compiler:msvc-cl": _map_arch_copts_to_msvc(copts),
        "//conditions:default": copts,
    })

_YNN_IMPLIED_ARCHS = {
    "arm_neonfma": ["arm_neon"],
    "arm_neonfp16": ["arm_neon"],
    "arm_neonfp16arith": ["arm_neon"],
    "arm_neonfp8": ["arm_neon"],
    "arm_neonbf16": ["arm_neon"],
    "arm64_neon": ["arm_neonfma"],
    "arm64_neoni8mm": ["arm64_neon"],
    "arm64_neonfp8": ["arm64_neon"],
    "arm64_neonfp8dot4": ["arm64_neonfp8"],
    "arm64_sme": ["arm64_neon"],
    "arm64_sme2": ["arm64_neon"],
    "arm64_sve": ["arm64_neon"],
    "x86_avx2_fma3": ["x86_avx2", "x86_fma3"],
    "x86_avx512": ["x86_fma3", "x86_avx2", "x86_f16c"],
    "x86_avx512bf16": ["x86_avx512"],
    "x86_avx512fp16": ["x86_avx512"],
    "x86_avx512vbmi": ["x86_avx512"],
    "x86_avx512vnni": ["x86_avx512"],
    "x86_avx512vnnigfni": ["x86_avx512vnni"],
    "x86_avxvnni": ["x86_avx2"],
    "x86_amxbf16": ["x86_avx512"],
    "x86_amxfp16": ["x86_avx512"],
    "x86_amxint8": ["x86_avx512"],
    "x86_ace": ["x86_avx512", "x86_avx512vnni"],
    "x86_avx2": ["x86_avx"],
    "x86_fma3": ["x86_avx"],
    "x86_f16c": ["x86_avx"],
    "x86_f16c_fma3": ["x86_avx", "x86_fma3"],
    "x86_avx": ["x86_sse41"],
    "x86_sse41": ["x86_ssse3"],
    "x86_ssse3": ["x86_sse2"],
    "x86_sse2_fma": ["x86_sse2"],
    "riscv_zvfh": ["riscv_rvv"],
}

_YNN_PARAMS_FOR_ARCH = {
    "arm_neon": {
        "cond": "//ynnpack:ynn_enable_arm_neon",
        "arch_copts": select({
            "//ynnpack:arm32": [
                "-marm",
                "-march=armv7-a",
                "-mfpu=neon",
            ],
            "//conditions:default": [],
        }),
        "arch_flag": "neon",
    },
    "arm_neondot": {
        "cond": "//ynnpack:ynn_enable_arm_neondot",
        "arch_copts": select({
            "//ynnpack:arm32": [
                "-marm",
                "-march=armv8.2-a+dotprod",
                "-mfpu=neon-fp-armv8",
            ],
            "//ynnpack:arm64": ["-march=armv8.2-a+dotprod"],
            "//conditions:default": [],
        }),
        "arch_flag": "neondot",
    },
    "arm_neonfma": {
        "cond": "//ynnpack:ynn_enable_arm_neonfma",
        "arch_copts": select({
            "//ynnpack:arm32": [
                "-marm",
                "-march=armv7-a",
                "-mfpu=neon-vfpv4",
            ],
            "//conditions:default": [],
        }),
        "arch_flag": "neonfma",
    },
    "arm_neonfp16": {
        "cond": "//ynnpack:ynn_enable_arm_neonfp16",
        "arch_copts": select({
            "//ynnpack:arm32": [
                "-marm",
                "-march=armv7-a",
                "-mfpu=neon-fp16",
            ],
            "//conditions:default": [],
        }),
        "arch_flag": "neonfp16",
    },
    "arm_neonfp16arith": {
        "cond": "//ynnpack:ynn_enable_arm_neonfp16arith",
        "arch_copts": select({
            "//ynnpack:arm32": [
                "-marm",
                "-march=armv8.2-a+fp16",
                "-mfpu=neon-fp-armv8",
            ],
            "//ynnpack:arm64": ["-march=armv8.2-a+fp16"],
            "//conditions:default": [],
        }),
        "arch_flag": "neonfp16arith",
        "arch_defines": ["YNN_ARCH_FP16_ARITHMETIC"],
    },
    "arm64_neonfp8": {
        "cond": "//ynnpack:ynn_enable_arm64_neonfp8",
        "arch_copts": select({
            "//ynnpack:arm64": ["-march=armv8.2-a+fp8+bf16"],
            "//conditions:default": [],
        }),
        "arch_flag": "neonfp8",
    },
    "arm64_neonfp8dot4": {
        "cond": "//ynnpack:ynn_enable_arm64_neonfp8dot4",
        "arch_copts": ["-march=armv8.2-a+fp8+fp8dot4"],
        "arch_flag": "neonfp8dot4",
    },
    "arm_neonbf16": {
        "cond": "//ynnpack:ynn_enable_arm_neonbf16",
        "arch_copts": select({
            "//ynnpack:arm32": [
                "-marm",
                "-march=armv8.2-a+bf16",
                "-mfpu=neon-fp-armv8",
            ],
            "//ynnpack:arm64": ["-march=armv8.2-a+bf16"],
            "//conditions:default": [],
        }),
        "arch_flag": "neonbf16",
    },
    "arm64_neoni8mm": {
        "cond": "//ynnpack:ynn_enable_arm64_neoni8mm",
        "arch_copts": ["-march=armv8.2-a+i8mm"],
        "arch_flag": "neoni8mm",
    },
    "arm64": {
        "cond": "//ynnpack:ynn_enable_arm64",
    },
    # TODO(dsharlet): This is the same as above, should we just assume neon exists for arm64?
    "arm64_neon": {
        "cond": "//ynnpack:ynn_enable_arm64_neon",
        "arch_flag": "neon",
    },
    "arm64_sme": {
        "cond": "//ynnpack:ynn_enable_arm64_sme",
        "arch_copts": select({
            # Apple's Clang generates code that crashes with -msve (and works without it), while
            # other compilers can't compile this code without it.
            "//ynnpack:apple_clang": ["-march=armv8.2-a+sme"],
            "//conditions:default": ["-march=armv8.2-a+sve+sme"],
        }),
        "arch_flag": "sme",
    },
    "arm64_sme2": {
        "cond": "//ynnpack:ynn_enable_arm64_sme2",
        "arch_copts": select({
            "//ynnpack:apple_clang": ["-march=armv8.2-a+sme2"],
            "//conditions:default": ["-march=armv8.2-a+sve+sme2"],
        }),
        "arch_flag": "sme2",
    },
    "arm64_sve": {
        "cond": "//ynnpack:ynn_enable_arm64_sve",
        "arch_copts": ["-march=armv8.2-a+sve"],
        "arch_flag": "sve",
    },
    "x86_sse2": {
        "cond": "//ynnpack:ynn_enable_x86_sse2",
        "arch_copts": _copts_for_compiler(["-msse2", "-mno-ssse3"]),
        "arch_flag": "sse2",
    },
    "x86_sse2_fma": {
        "cond": "//ynnpack:ynn_enable_x86_sse2_fma",
        "arch_copts": _copts_for_compiler(["-msse2"]),
        "arch_flag": "sse2_fma",
        "arch_defines": ["YNN_ARCH_EMULATE_FMA"],
    },
    "x86_ssse3": {
        "cond": "//ynnpack:ynn_enable_x86_ssse3",
        "arch_copts": _copts_for_compiler(["-mssse3", "-mno-sse4.1"]),
        "arch_flag": "ssse3",
    },
    "x86_sse41": {
        "cond": "//ynnpack:ynn_enable_x86_sse41",
        "arch_copts": _copts_for_compiler(["-msse4.1", "-mno-sse4.2"]),
        "arch_flag": "sse41",
    },
    "x86_avx": {
        "cond": "//ynnpack:ynn_enable_x86_avx",
        "arch_copts": _copts_for_compiler(["-mavx", "-mno-avx2", "-mno-f16c", "-mno-fma"]),
        "arch_flag": "avx",
    },
    "x86_f16c": {
        "cond": "//ynnpack:ynn_enable_x86_f16c",
        "arch_copts": _copts_for_compiler(["-mf16c"]),
        "arch_flag": "f16c",
    },
    "x86_f16c_fma3": {
        "cond": "//ynnpack:ynn_enable_x86_f16c_fma3",
        "arch_copts": _copts_for_compiler(["-mf16c", "-mavx", "-mfma", "-mno-avx2"]),
        "arch_flag": "f16c_fma3",
    },
    "x86_avx2": {
        "cond": "//ynnpack:ynn_enable_x86_avx2",
        "arch_copts": _copts_for_compiler(["-mavx2"]),
        "arch_flag": "avx2",
    },
    "x86_fma3": {
        "cond": "//ynnpack:ynn_enable_x86_fma3",
        "arch_copts": _copts_for_compiler(["-mavx", "-mfma", "-mno-avx2"]),
        "arch_flag": "fma3",
    },
    "x86_avx2_fma3": {
        "cond": "//ynnpack:ynn_enable_x86_avx2_fma3",
        "arch_copts": _copts_for_compiler(["-mavx2", "-mfma"]),
        "arch_flag": "avx2_fma3",
    },
    "x86_avxvnni": {
        "cond": "//ynnpack:ynn_enable_x86_avxvnni",
        "arch_copts": _copts_for_compiler(["-mavx2", "-mavxvnni", "-mgfni"]),
        "arch_flag": "avxvnni",
    },
    "x86_avx512": {
        "cond": "//ynnpack:ynn_enable_x86_avx512",
        "arch_copts": _copts_for_compiler(_AVX512_COPTS),
        "arch_flag": "avx512",
    },
    "x86_avx512bf16": {
        "cond": "//ynnpack:ynn_enable_x86_avx512bf16",
        "arch_copts": _copts_for_compiler(_AVX512_COPTS + ["-mavx512bf16"]),
        "arch_flag": "avx512bf16",
    },
    "x86_avx512fp16": {
        "cond": "//ynnpack:ynn_enable_x86_avx512fp16",
        "arch_copts": _copts_for_compiler(_AVX512_COPTS + ["-mavx512fp16"]),
        "arch_flag": "avx512fp16",
        "arch_defines": ["YNN_ARCH_FP16_ARITHMETIC"],
    },
    "x86_avx512vbmi": {
        "cond": "//ynnpack:ynn_enable_x86_avx512vbmi",
        "arch_copts": _copts_for_compiler(_AVX512_COPTS + ["-mavx512vbmi"]),
        "arch_flag": "avx512vbmi",
    },
    "x86_avx512vnni": {
        "cond": "//ynnpack:ynn_enable_x86_avx512vnni",
        "arch_copts": _copts_for_compiler(_AVX512_COPTS + ["-mavx512vnni"]),
        "arch_flag": "avx512vnni",
    },
    "x86_avx512vnnigfni": {
        "cond": "//ynnpack:ynn_enable_x86_avx512vnnigfni",
        "arch_copts": _copts_for_compiler(_AVX512_COPTS + ["-mavx512vnni", "-mgfni"]),
        "arch_flag": "avx512vnnigfni",
    },
    "x86_amxbf16": {
        "cond": "//ynnpack:ynn_enable_x86_amxbf16",
        "arch_copts": _copts_for_compiler(_AVX512_COPTS + ["-mamx-tile", "-mamx-bf16"]),
        "arch_flag": "amxbf16",
    },
    "x86_amxfp16": {
        "cond": "//ynnpack:ynn_enable_x86_amxfp16",
        "arch_copts": _copts_for_compiler(_AVX512_COPTS + ["-mamx-tile", "-mamx-fp16"]),
        "arch_flag": "amxfp16",
    },
    "x86_amxint8": {
        "cond": "//ynnpack:ynn_enable_x86_amxint8",
        "arch_copts": _copts_for_compiler(_AVX512_COPTS + ["-mgfni", "-mamx-tile", "-mamx-int8"]),
        "arch_flag": "amxint8",
    },
    "x86_ace": {
        "cond": "//ynnpack:ynn_enable_x86_ace",
        "arch_copts": _copts_for_compiler(_AVX512_COPTS + ["-mavx512vnni", "-mgfni", "-mamx-tile"]),
        "arch_flag": "ace",
    },
    "riscv_rvv": {
        "cond": "//ynnpack:ynn_enable_riscv_rvv",
        "arch_copts": select({
            "//ynnpack:riscv32": ["-march=rv32gcv"],
            "//ynnpack:riscv64": ["-march=rv64gcv"],
            "//conditions:default": [],
        }),
        "arch_flag": "rvv",
    },
    "riscv_zvfh": {
        "cond": "//ynnpack:ynn_enable_riscv_zvfh",
        "arch_copts": select({
            "//ynnpack:riscv32": ["-march=rv32gcv_zvfh"],
            "//ynnpack:riscv64": ["-march=rv64gcv_zvfh"],
            "//conditions:default": [],
        }),
        "arch_flag": "zvfh",
        "arch_defines": ["YNN_ARCH_FP16_ARITHMETIC"],
    },
    "hexagon_hvx": {
        "cond": "//ynnpack:ynn_enable_hvx",
        "arch_copts": ["-mhvx"],
        "arch_flag": "hvx",
    },
    "wasm_simd128": {
        "cond": "//ynnpack:ynn_enable_wasm_simd128",
        "arch_copts": ["-msimd128"],
        "arch_flag": "wasm_simd128",
    },
}

def ynn_if_arch(arch, if_true, if_false = []):
    return select({
        _YNN_PARAMS_FOR_ARCH[arch]["cond"]: if_true,
        "//conditions:default": if_false,
    })

def ynn_arch_copts(arch):
    copts = _YNN_PARAMS_FOR_ARCH[arch].get("arch_copts", [])
    if copts and type(copts) == "list":
        return ynn_if_arch(arch, copts)
    return copts

def ynn_arch_flag(arch):
    return _YNN_PARAMS_FOR_ARCH[arch].get("arch_flag", "")

def ynn_arch_defines(arch):
    """Returns a list of architecture-specific macros to define.

    Args:
      arch: The architecture name (as found in _YNN_PARAMS_FOR_ARCH).

    Returns:
      A list of macro names to define for the architecture and its implied architectures.
    """
    archs = {arch: True}
    for _ in range(10):
        new_archs = {}
        for a in archs:
            for implied in _YNN_IMPLIED_ARCHS.get(a, []):
                if implied not in archs:
                    new_archs[implied] = True
        if not new_archs:
            break
        archs.update(new_archs)

    all_defines = {}
    for a in archs:
        all_defines["YNN_ARCH_" + a.upper()] = True
        for extra_define in _YNN_PARAMS_FOR_ARCH[a].get("arch_defines", []):
            all_defines[extra_define] = True
    return list(all_defines.keys())

def ynn_kernel_copts(unroll_loops = True):
    return select({
        "//ynnpack:msvc": ["/O2"],
        "//conditions:default": ["-O2"] + ([] if unroll_loops else ["-fno-unroll-loops"]),
    })

def ynn_binary_linkopts():
    return select({
        "//ynnpack:hexagon": [
            "-shared",
            "-Wno-unused-command-line-argument",
        ],
        "//ynnpack:wasm": [
            "-s STACK_SIZE=1MB",
            "-s DEFAULT_PTHREAD_STACK_SIZE=1MB",
            # This option allows to remain on the main thread and busy-wait (spin) to avoid the crash.
            # This option works gracefully with or without --features=use_pthreads, though it may freeze the browser UI while busy-waiting.
            # Another option would be to use https://emscripten.org/docs/tools_reference/settings_reference.html#proxy-to-pthread,
            # but it requires --features=use_pthreads to be set.
            "-s ALLOW_BLOCKING_ON_MAIN_THREAD=1",
            # Pre-allocates Web Workers at module initialization so that synchronous
            # calls to pthread_create don't crash or deadlock while waiting for
            # asynchronous Web Worker instantiation.
            "-s PTHREAD_POOL_SIZE=8",
        ],
        "//conditions:default": [],
    })

def ynn_binary_malloc():
    return select({
        "//ynnpack:hexagon": "@bazel_tools//tools/cpp:malloc",
        "//conditions:default": "@bazel_tools//tools/cpp:malloc",
    })

def ynn_test_deps():
    return select({
        "//ynnpack:hexagon": [
            "@com_google_googletest//:gtest",  # no g3
            "//ynnpack/base/hexagon:test_main",
        ],
        "//conditions:default": ["@com_google_googletest//:gtest", "@com_google_googletest//:gtest_main"],
    })

def ynn_benchmark_deps():
    return select({
        "//ynnpack:hexagon": [
            "@com_google_benchmark//:benchmark",
            "//ynnpack/base/hexagon:benchmark_main",
        ],
        "//conditions:default": ["@com_google_benchmark//:benchmark_main"],
    })

def ynn_cc_library(
        name,
        srcs = [],
        hdrs = [],
        per_arch_srcs = {},
        copts = [],
        defines = [],
        local_defines = [],
        deps = [],
        **kwargs):
    """C/C++/assembly library with architecture-specific configuration.

    Define a library with architecture- and instruction-specific source files and/or compiler flags.

    Args:
      name: The name of the library target to define.
      srcs: The list of architecture-independent source files.
      hdrs: The list of header files for this library.
      per_arch_srcs: A dictionary of architectures (as found in _YNN_PARAMS_FOR_ARCH) to
          architecture-specific source files.
      copts: A list of compiler options to use for all srcs and per_arch_srcs.
      defines: A list of macros to define for all srcs and per_arch_srcs and dependencies.
      local_defines: A list of macros to define for all srcs and per_arch_srcs.
      deps: A list of dependencies to use for all srcs and per_arch_srcs.
      **kwargs: Other arguments to pass to the cc_library rule.
    """
    deps_plus_arch_deps = deps
    for arch, arch_srcs in per_arch_srcs.items():
        arch_copts = ynn_arch_copts(arch)

        cc_library(
            name = name + "_" + arch,
            srcs = ynn_if_arch(arch, arch_srcs, []),
            hdrs = ynn_if_arch(arch, hdrs, []),
            defines = defines + ynn_if_arch(arch, ynn_arch_defines(arch)),
            local_defines = local_defines + ynn_arch_defines(arch),
            copts = copts + arch_copts,
            hdrs_check = "strict",
            deps = deps,
            features = [
                # We can't use copts with header modules...?
                "-use_header_modules",
            ] + kwargs.get("features", []),
            # Don't build this target unless explicitly requested.
            tags = ["manual", "notap"],
            **kwargs
        )

        deps_plus_arch_deps += ynn_if_arch(arch, [":" + name + "_" + arch], [])

    cc_library(
        name = name,
        srcs = srcs,
        hdrs = hdrs,
        defines = defines,
        copts = copts,
        local_defines = local_defines,
        hdrs_check = "strict",
        deps = deps_plus_arch_deps,
        **kwargs
    )

def ynn_generate_src_hdr(
        name,
        output_src,
        output_hdr,
        generator,
        generator_args = [],
        **kwargs):
    """Generates a source file from a generator script."""
    native.genrule(
        name = name,
        outs = [output_src, output_hdr],
        cmd = "$(location " + generator + ") " + "$(location " + output_src + ") " + "$(location " + output_hdr + ") " + " ".join(generator_args),
        tools = [generator],
        **kwargs
    )

    generated_file(
        scopes = ["presubmit", "codesearch"],
        wrapped_target = name,
    )

def ynn_generate_srcs(
        name,
        generator,
        output_srcs,
        **kwargs):
    """Generates source files from a generator script."""
    native.genrule(
        name = name,
        outs = output_srcs,
        cmd = "$(location " + generator + ") " + " ".join(["$(location " + i + ")" for i in output_srcs]),
        tools = [generator],
        **kwargs
    )

    generated_file(
        scopes = ["presubmit", "codesearch"],
        wrapped_target = name,
    )

register_extension_info(
    extension = ynn_cc_library,
    label_regex_for_dep = "{extension_name}",
)
