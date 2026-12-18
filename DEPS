# Copyright 2026 Google LLC
# Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# This file is used to manage the dependencies of the XNNPACK repo
# for use with the GN build system. It is losely based on what they do for V8:
# https://chromium.googlesource.com/v8/v8.git/+/refs/heads/main/DEPS
# Dependencies are static for now, automation for updating these will be added
# in the future. This is a fairly minimal config for getting GN builds working.
# Support for DEPS and GN is experimental and may be removed in the future.

# Keeps things together in the XNNPACK directory.
use_relative_paths = True

skip_child_includes = [
  'build',
  'third_party',
]

gclient_gn_args_file = 'build/config/gclient_args.gni'
gclient_gn_args = [
  'android_ndk_version',
  'build_with_chromium',
  'generate_location_tags',
]


# Expect everything to be up-to-date with submodules.
git_dependencies = 'SYNC'

vars = {
  'android_ndk_version': Str('2@31.0.16996043'),
  'chromium_url': 'https://chromium.googlesource.com',
  'generate_location_tags': False,
  # GN CIPD package version.
  'gn_version': 'git_revision:ab7d3c45b71051611fd01912f418e6504c9084d4',
  # ninja CIPD package.
  'ninja_package': 'infra/3pp/tools/ninja/',
  # ninja CIPD package version.
  # https://chrome-infra-packages.appspot.com/p/infra/3pp/tools/ninja
  'ninja_version': 'version:3@1.12.1.chromium.4',
  # This variable is overidden in Chromium's DEPS file.
  'build_with_chromium': False,
  # Fetch the prebuilt binaries for llvm-cov and llvm-profdata. Needed to
  # process the raw profiles produced by instrumented targets (built with
  # the gn arg 'use_clang_coverage').
  'checkout_clang_coverage_tools': False,
  # Fetch clang-tidy into the same bin/ directory as our clang binary.
  'checkout_clang_tidy': False,
  # Fetch clangd into the same bin/ directory as our clang binary.
  'checkout_clangd': False,
  # Fetch the KleidiAI project for additional kernels on Arm.
  'checkout_kleidiai': False,
  'rbe_instance': Str('projects/rbe-chrome-untrusted/instances/default_instance'),
  'siso_version': 'git_revision:782973d21f2f503d7ba827fd5dfab40a726122d2',
  # RBE project to download rewrapper config files for. Only needed if
  # different from the project used in 'rbe_instance'
  'rewrapper_cfg_project': Str(''),
  # Fetch configuration files required for the 'use_remoteexec' gn arg
  'download_remoteexec_cfg': False,
  # reclient CIPD package version
  'reclient_version': 're_client_version:0.185.0.db415f21-gomaip',
}

deps = {
  'build':
    Var('chromium_url') + '/chromium/src/build.git' + '@' + '8813ac029ed88d65c06b3cf6dea0a497be6d5462',
  'buildtools':
    Var('chromium_url') + '/chromium/src/buildtools.git' + '@' + '60e93db155d70aacfee288d6d32953fa721bd73f',
  'buildtools/linux64': {
    'packages': [
      {
        'package': 'gn/gn/linux-${{arch}}',
        'version': Var('gn_version'),
      }
    ],
    'dep_type': 'cipd',
    'condition': 'host_os == "linux" and host_cpu != "s390x" and host_os != "zos" and host_cpu != "ppc64"',
  },
  'buildtools/mac': {
    'packages': [
      {
        'package': 'gn/gn/mac-${{arch}}',
        'version': Var('gn_version'),
      }
    ],
    'dep_type': 'cipd',
    'condition': 'host_os == "mac"',
  },
  'buildtools/win': {
    'packages': [
      {
        'package': 'gn/gn/windows-amd64',
        'version': Var('gn_version'),
      }
    ],
    'dep_type': 'cipd',
    'condition': 'host_os == "win"',
  },
  'testing':
    Var('chromium_url') + '/chromium/src/testing' + '@' + '116bc681872c19f5bcf3ef3d3750039703bbea26',
  'third_party/libpfm4':
    Var('chromium_url') + '/chromium/src/third_party/libpfm4.git' + '@' + 'bccee5335c4a2c2d1518593819f4c442a80400b0',
  'third_party/libpfm4/src':
    Var('chromium_url') + '/external/git.code.sf.net/p/perfmon2/libpfm4.git' + '@' + '20eecc66c1864b39cc4f6fbe5b20a7b8cf616ddb',
  'third_party/googletest/src':
    Var('chromium_url') + '/external/github.com/google/googletest.git' + '@' + 'fcf5529f043a9f445af921815a8013577a69ed75',
  'third_party/google_benchmark': {
    'url': Var('chromium_url') + '/chromium/src/third_party/google_benchmark.git' + '@' + '57f4041d982b6900be1f525cfe909212a14d95c6',
  },
  'third_party/google_benchmark/src': {
    'url': Var('chromium_url') + '/external/github.com/google/benchmark.git' + '@' + 'a6b4a9f00b36c19af9997d68a1cf6e0b5b3d032c',
  },
  'third_party/abseil-cpp': {
    'url': Var('chromium_url') + '/chromium/src/third_party/abseil-cpp' + '@' + '15cb70d30d92e58522fd48e09479e27e906250c8',
  },
  'third_party/kleidiai/src': {
    'url': 'https://gitlab.arm.com/kleidi/kleidiai@v1.31.0',
    'condition': 'checkout_kleidiai'
  },
  'third_party/libc++/src':
    Var('chromium_url') + '/external/github.com/llvm/llvm-project/libcxx.git' + '@' + 'b6522ccd5442c63ddc0c1567bb064613a69cfaf2',
  'third_party/libc++abi/src':
    Var('chromium_url') + '/external/github.com/llvm/llvm-project/libcxxabi.git' + '@' + '2c724179b05bf30cbde94b8220485d0b0912f977',
  'third_party/llvm-libc/src':
    Var('chromium_url') + '/external/github.com/llvm/llvm-project/libc.git' + '@' + '7dd886f6dc3afb74555c8ed1fca56f3d828cd367',
  'third_party/pthreadpool/src': Var('chromium_url') + '/external/github.com/google/pthreadpool.git' + '@' + '3008616a630b12f96bd7b1f1785748f322bfaf45',
  'third_party/fxdiv/src':
    Var('chromium_url') + '/external/github.com/Maratyszcza/FXdiv.git' + '@' + '63058eff77e11aa15bf531df5dd34395ec3017c8',
  'third_party/cpuinfo/src':
    Var('chromium_url') + '/external/github.com/pytorch/cpuinfo.git' + '@' + '0d9e8c783663a96e299a6d9ee5ae5bb5ed96e07a',
  'third_party/libunwind/src':
    Var('chromium_url') + '/external/github.com/llvm/llvm-project/libunwind.git' + '@' + '9e44ea2ff4f53a60c2a3d2b6f511d7bab9ab12f0',
  'third_party/android_toolchain/ndk': {
    'packages': [
      {
        'package': 'chromium/third_party/android_toolchain/android_toolchain/${{platform}}',
        'version': 'version:' + Var('android_ndk_version'),
      },
    ],
    'condition': 'checkout_android',
    'dep_type': 'cipd',
  },
  'third_party/ninja': {
    'packages': [
      {
        'package': Var('ninja_package') + '${{platform}}',
        'version': Var('ninja_version'),
      }
    ],
    'condition': 'non_git_source',
    'dep_type': 'cipd',
  },
  'third_party/llvm-build/Release+Asserts': {
    'dep_type': 'gcs',
    'bucket': 'chromium-browser-clang',
    'objects': [
      {
        'object_name': 'Linux_x64/clang-android-runtime-library-llvmorg-24-init-22876-g87a9299d-4.tar.xz',
        'sha256sum': '3ea852047224cb18301259e1eea1059e139940582d3db15993ce5832304d7ac1',
        'size_bytes': 6346664,
        'generation': 1797357772427474,
        'condition': 'checkout_android',
      },
      {
        'object_name': 'Linux_x64/clang-llvmorg-24-init-22876-g87a9299d-4.tar.xz',
        'sha256sum': '81fd471d3ad80d08d762069867bd4d917193eca827fccf52be6ef73005483f0e',
        'size_bytes': 59865504,
        'generation': 1797357764056178,
        'condition': 'host_os == "linux"',
      },
      {
        'object_name': 'Linux_x64/clang-tidy-llvmorg-24-init-22876-g87a9299d-4.tar.xz',
        'sha256sum': 'bd49c5e62a761d442a99d57cfd12fd9a3aa736fb149472e63e4b6ddc525bfcd8',
        'size_bytes': 15464280,
        'generation': 1797357764206918,
        'condition': 'host_os == "linux" and checkout_clang_tidy',
      },
      {
        'object_name': 'Linux_x64/clangd-llvmorg-24-init-22876-g87a9299d-4.tar.xz',
        'sha256sum': '8fda9c5f51ac3a886e5f0e8f9153864b701d345a8fa2d40f76960ec991ef3dd1',
        'size_bytes': 15994036,
        'generation': 1797357764424272,
        'condition': 'host_os == "linux" and checkout_clangd',
      },
      {
        'object_name': 'Linux_x64/llvm-code-coverage-llvmorg-24-init-22876-g87a9299d-4.tar.xz',
        'sha256sum': 'a06a4510ed0ed539dac8e75b27a96fe8e4936d5a51ba19a73d4004cefc361466',
        'size_bytes': 2445296,
        'generation': 1797357764863457,
        'condition': 'host_os == "linux" and checkout_clang_coverage_tools',
      },
      {
        'object_name': 'Linux_x64/llvmobjdump-llvmorg-24-init-22876-g87a9299d-4.tar.xz',
        'sha256sum': '5946e572e98a407f564815f32c482b9fa93ede8a65e545ea3843d17eb40151a3',
        'size_bytes': 6055824,
        'generation': 1797357764622545,
        'condition': '(checkout_linux or checkout_mac or checkout_android) and host_os == "linux"',
      },
      {
        'object_name': 'Mac/clang-llvmorg-24-init-22876-g87a9299d-4.tar.xz',
        'sha256sum': 'd0ff22cb867c638d6643bda000cf733e9b41f50c4bc1ed04c1b96fc5dbfa345d',
        'size_bytes': 55721440,
        'generation': 1797357789818201,
        'condition': 'host_os == "mac" and host_cpu == "x64"',
      },
      {
        'object_name': 'Mac/clang-mac-runtime-library-llvmorg-24-init-22876-g87a9299d-4.tar.xz',
        'sha256sum': '0ff4d03fbe5de575259503ed51518d72365a7e753f6ada8c040fdea26820a376',
        'size_bytes': 1282560,
        'generation': 1797357812259860,
        'condition': 'checkout_mac and not host_os == "mac"',
      },
      {
        'object_name': 'Mac/clang-tidy-llvmorg-24-init-22876-g87a9299d-4.tar.xz',
        'sha256sum': 'a3b8fd43b44042e7cfb0f4a7e2e16cf99e179f99c3cc727d69928ea6182987af',
        'size_bytes': 14565100,
        'generation': 1797357789984903,
        'condition': 'host_os == "mac" and host_cpu == "x64" and checkout_clang_tidy',
      },
      {
        'object_name': 'Mac/clangd-llvmorg-24-init-22876-g87a9299d-4.tar.xz',
        'sha256sum': 'e147884ea225a9ef0143e347f2f26e03eb4b2de273c8edcad75ba951b45efa81',
        'size_bytes': 15635348,
        'generation': 1797357790189969,
        'condition': 'host_os == "mac" and host_cpu == "x64" and checkout_clangd',
      },
      {
        'object_name': 'Mac/llvm-code-coverage-llvmorg-24-init-22876-g87a9299d-4.tar.xz',
        'sha256sum': '91ec45de06bc29c9c69d23dc5438f442708354f274f886055143d854ac530bc2',
        'size_bytes': 2323820,
        'generation': 1797357790789718,
        'condition': 'host_os == "mac" and host_cpu == "x64" and checkout_clang_coverage_tools',
      },
      {
        'object_name': 'Mac/llvmobjdump-llvmorg-24-init-22876-g87a9299d-4.tar.xz',
        'sha256sum': 'ce72cd23cfab7490e12369e8187cc432836e43affdb4fde38a9c95b3bdd2d4b4',
        'size_bytes': 5637844,
        'generation': 1797357790374550,
        'condition': 'host_os == "mac" and host_cpu == "x64"',
      },
      {
        'object_name': 'Mac_arm64/clang-llvmorg-24-init-22876-g87a9299d-4.tar.xz',
        'sha256sum': '336dd28fa4ee6547a9a3e908247abc27a1ad1dca6e5e3fcf04134d986fd94860',
        'size_bytes': 45743468,
        'generation': 1797357814287051,
        'condition': 'host_os == "mac" and host_cpu == "arm64"',
      },
      {
        'object_name': 'Mac_arm64/clang-tidy-llvmorg-24-init-22876-g87a9299d-4.tar.xz',
        'sha256sum': 'abbecef943530d91bbe3f8f84d59141307bf71df2b661ded8877c9a3489fe5ee',
        'size_bytes': 12446372,
        'generation': 1797357814741371,
        'condition': 'host_os == "mac" and host_cpu == "arm64" and checkout_clang_tidy',
      },
      {
        'object_name': 'Mac_arm64/clangd-llvmorg-24-init-22876-g87a9299d-4.tar.xz',
        'sha256sum': '14d1e779ade73529ee1ea4b239336afc114d20c3e27270a05e2664a92db7d094',
        'size_bytes': 12427856,
        'generation': 1797357815079153,
        'condition': 'host_os == "mac" and host_cpu == "arm64" and checkout_clangd',
      },
      {
        'object_name': 'Mac_arm64/llvm-code-coverage-llvmorg-24-init-22876-g87a9299d-4.tar.xz',
        'sha256sum': '2ec9354748bd97ff3c3779d442cd722e14fec964ca85579936223b0f68b7f95a',
        'size_bytes': 1911424,
        'generation': 1797357815521307,
        'condition': 'host_os == "mac" and host_cpu == "arm64" and checkout_clang_coverage_tools',
      },
      {
        'object_name': 'Mac_arm64/llvmobjdump-llvmorg-24-init-22876-g87a9299d-4.tar.xz',
        'sha256sum': '8ac70fa56cf5732ac79740dfaef2aedb3cc0fb2d79c06a63ebcec02f8d22c57e',
        'size_bytes': 5320408,
        'generation': 1797357815119381,
        'condition': 'host_os == "mac" and host_cpu == "arm64"',
      },
      {
        'object_name': 'Win/clang-llvmorg-24-init-22876-g87a9299d-4.tar.xz',
        'sha256sum': '4a76a1fcfcec2ce368892ebb838b2d40b6c00ffe4d4ef0f025a6a80d8663de0a',
        'size_bytes': 53620072,
        'generation': 1797357843597102,
        'condition': 'host_os == "win"',
      },
      {
        'object_name': 'Win/clang-tidy-llvmorg-24-init-22876-g87a9299d-4.tar.xz',
        'sha256sum': '3ceabe948eee0a867338a858b8eae5d5b873c82e61f41fe3b46f8600bd9b4197',
        'size_bytes': 15709180,
        'generation': 1797357844079407,
        'condition': 'host_os == "win" and checkout_clang_tidy',
      },
      {
        'object_name': 'Win/clang-win-runtime-library-llvmorg-24-init-22876-g87a9299d-4.tar.xz',
        'sha256sum': '44fb50039cd7751be026e4181054dc463b5ac7a80c3e74d2554986460ca22843',
        'size_bytes': 2724872,
        'generation': 1797357868627862,
        'condition': 'checkout_win and not host_os == "win"',
      },
      {
        'object_name': 'Win/clangd-llvmorg-24-init-22876-g87a9299d-4.tar.xz',
        'sha256sum': '962474999e7f7cdb7be39b2293a53efaab41e6878292fa0983d5c9c66580d5fe',
        'size_bytes': 16150156,
        'generation': 1797357844179896,
       'condition': 'host_os == "win" and checkout_clangd',
      },
      {
        'object_name': 'Win/llvm-code-coverage-llvmorg-24-init-22876-g87a9299d-4.tar.xz',
        'sha256sum': 'ca8a75b6ade16db3caf830b1524e31b9de1e1f6fa64b81737f210c562510c733',
        'size_bytes': 2622056,
        'generation': 1797357845184940,
        'condition': 'host_os == "win" and checkout_clang_coverage_tools',
      },
      {
        'object_name': 'Win/llvmobjdump-llvmorg-24-init-22876-g87a9299d-4.tar.xz',
        'sha256sum': '11d2aa9a151e80457ab05770311a9acd9f9bc9d54192fc714a094ffa62dcfb28',
        'size_bytes': 6178748,
        'generation': 1797357845030490,
        'condition': '(checkout_linux or checkout_mac or checkout_android) and host_os == "win"',
      },
    ],
  },
  'tools/clang':
    Var('chromium_url') + '/chromium/src/tools/clang.git' + '@' + 'ca49ebae3b3edfae1b09a9cf78a9767fa63def89',
  'third_party/siso': {
    'packages': [
      {
        'package': 'build/siso/${{platform}}',
        'version': Var('siso_version'),
      }
    ],
    'dep_type': 'cipd',
    'condition': 'not build_with_chromium and host_cpu != "s390x" and host_os != "zos" and host_cpu != "ppc64"',
  },
}

hooks = [
  {
    # Update the Windows toolchain if necessary.
    'name': 'win_toolchain',
    'pattern': '.',
    'condition': 'checkout_win',
    'action': ['python3', 'build/vs_toolchain.py', 'update', '--force'],
  },
  {
    # Update the Mac toolchain if necessary.
    'name': 'mac_toolchain',
    'pattern': '.',
    'condition': 'checkout_mac',
    'action': ['python3', 'build/mac_toolchain.py'],
  },
  # Configure remote exec cfg files
  {
    'name': 'download_and_configure_reclient_cfgs',
    'pattern': '.',
    'condition': 'download_remoteexec_cfg and not build_with_chromium',
    'action': ['python3',
               'buildtools/reclient_cfgs/configure_reclient_cfgs.py',
               '--rbe_instance',
               Var('rbe_instance'),
               '--rewrapper_cfg_project',
               Var('rewrapper_cfg_project'),
               '--quiet',
               ],
  },
  {
    'name': 'configure_reclient_cfgs',
    'pattern': '.',
    'condition': 'not download_remoteexec_cfg and not build_with_chromium',
    'action': ['python3',
               'buildtools/reclient_cfgs/configure_reclient_cfgs.py',
               '--rbe_instance',
               Var('rbe_instance'),
               '--rewrapper_cfg_project',
               Var('rewrapper_cfg_project'),
               '--skip_remoteexec_cfg_fetch',
               ],
  },
  # Configure Siso for developer builds.
  {
    'name': 'configure_siso',
    'pattern': '.',
    'condition': 'not build_with_chromium',
    'action': ['python3',
               'build/config/siso/configure_siso.py',
               '--rbe_instance',
               Var('rbe_instance'),
               ],
  },
]

recursedeps = [
  'build',
  'buildtools',
]
