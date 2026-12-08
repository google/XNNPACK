# Copyright 2025 Google LLC
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Base class for x86 dot kernel generators.

Handles accumulating C tiles to the output.
"""

# pylint: disable=all

from ynnpack.kernels.dot.generator.dot_base import dot_base, indent


class x86(dot_base):
  def __init__(self, arch, dot_type, c_type, bits, tile_shape):
    super().__init__(arch, dot_type)
    self.bits = bits
    self.tile_shape = tile_shape
    self.c_type = c_type

  def header(self):
    return """
#include <immintrin.h>

""" + super().header()

  def _mm(self, bits=0):
    if bits == 0:
      bits = self.bits
    if bits <= 128:
      return "_mm"
    else:
      return f"_mm{bits}"

  def c_bits(self):
    if self.c_type == "float":
      return 32
    elif self.c_type == "double":
      return 64
    elif self.c_type == "int32_t":
      return 32
    else:
      raise ValueError(f"Unsupported c_type: {self.c_type}")

  def vector_size(self):
    return self.bits // self.c_bits()

  def vector_step(self):
    return min(self.vector_size(), self.tile_shape[1])

  def init_c_vector(self, i, j):
    if self.c_type == "float":
      return f"__m{self.bits} c_{i}_{j} = {self._mm()}_setzero_ps();\n"
    elif self.c_type == "double":
      return f"__m{self.bits}d c_{i}_{j} = {self._mm()}_setzero_pd();\n"
    elif self.c_type == "int32_t":
      return f"__m{self.bits}i c_{i}_{j} = {self._mm()}_setzero_si{self.bits}();\n"
    else:
      raise ValueError(f"Unsupported c_type: {self.c_type}")

  def init_c_tile(self, i, j):
    result = ""
    for jj in range(j, j + self.tile_shape[1], self.vector_step()):
      result += self.init_c_vector(i, jj)
    return result

  def add_c_vector(self, i, j):
    io_bits = min(self.bits, self.block_shape[1] * self.c_bits())
    if self.c_type == "float":
      load = f"{self._mm(io_bits)}_loadu_ps({self.c_in_ptr(i, j)})"
      if io_bits < self.bits:
        # The tile is smaller than a vector, do a smaller load and cast.
        load = f"{self._mm()}_castps{io_bits}_ps{self.bits}({load})"
      return f"c_{i}_{j} = {self._mm()}_add_ps(c_{i}_{j}, {load});\n"
    elif self.c_type == "double":
      load = f"{self._mm(io_bits)}_loadu_pd({self.c_in_ptr(i, j)})"
      if io_bits < self.bits:
        # The tile is smaller than a vector, do a smaller load and cast.
        load = f"{self._mm()}_castpd{io_bits}_pd{self.bits}({load})"
      return f"c_{i}_{j} = {self._mm()}_add_pd(c_{i}_{j}, {load});\n"
    elif self.c_type == "int32_t":
      return (
          f"c_{i}_{j} = {self._mm()}_add_epi32(c_{i}_{j},"
          f" {self._mm()}_loadu_si{self.bits}({self.c_in_ptr(i, j, f'__m{self.bits}i')}));\n"
      )
    else:
      raise ValueError(f"Unsupported c_type: {self.c_type}")

  def add_c_tile(self, i, j):
    result = ""
    for jj in range(j, j + self.tile_shape[1], self.vector_step()):
      result += self.add_c_vector(i, jj)
    return result

  def store_c_vector(self, i, j):
    io_bits = min(self.block_shape[1] * self.c_bits(), self.bits)
    if self.c_type == "float":
      c_ij = f"c_{i}_{j}"
      if io_bits < self.bits:
        # The tile is smaller than a vector, cast and do a smaller store.
        c_ij = f"{self._mm()}_castps{self.bits}_ps{io_bits}({c_ij})"
      return f"{self._mm(io_bits)}_storeu_ps({self.c_out_ptr(i, j)}, {c_ij});\n"
    elif self.c_type == "double":
      c_ij = f"c_{i}_{j}"
      if io_bits < self.bits:
        # The tile is smaller than a vector, cast and do a smaller store.
        c_ij = f"{self._mm()}_castpd{self.bits}_pd{io_bits}({c_ij})"
      return f"{self._mm(io_bits)}_storeu_pd({self.c_out_ptr(i, j)}, {c_ij});\n"
    elif self.c_type == "int32_t":
      return (
          f"{self._mm()}_storeu_si{self.bits}({self.c_out_ptr(i, j, f'__m{self.bits}i')},"
          f" c_{i}_{j});\n"
      )
    else:
      raise ValueError(f"Unsupported c_type: {self.c_type}")

  def store_c_tile(self, i, j):
    result = ""
    for jj in range(j, j + self.tile_shape[1], self.vector_step()):
      result += self.store_c_vector(i, jj)
    return result

  def shift_c_tiles(self, n):
    assert n % self.vector_step() == 0
    result = ""

    # Shift the accumulator registers down and the pointers up.
    for i in range(0, self.block_shape[0], self.tile_shape[0]):
      for j in range(0, n, self.vector_step()):
        result += f"c_{i}_{j} = c_{i}_{j + n};\n"

    result += f"N -= {n};\n"
    result += (
        f"C_in = C_in ? offset_bytes(C_in, {n} * sizeof({self.c_type})) :"
        " nullptr;\n"
    )
    result += f"C_out = offset_bytes(C_out, {n} * sizeof({self.c_type}));\n"
    return result

  def add_c_tiles(self, n):
    assert n % self.vector_step() == 0
    add_tiles = ""
    for i in range(0, self.block_shape[0], self.tile_shape[0]):
      for j in range(0, n, self.vector_step()):
        add_tiles += self.add_c_vector(i, j) if self.tile_shape[1] > self.vector_size() else self.add_c_tile(i, j)
    result = "if (C_in) {\n"
    result += indent(add_tiles, "  ") + "\n"
    result += "}\n"

    for i in reversed(range(0, self.block_shape[0], self.tile_shape[0])):
      for j in range(0, n, self.vector_step()):
        result += self.store_c_vector(i, j) if self.tile_shape[1] > self.vector_size() else self.store_c_tile(i, j)

    return result

  def add_c_block_vectors(self, n):
    assert n % (self.bits // self.c_bits()) == 0
    result = self.add_c_tiles(n)

    result += self.shift_c_tiles(n)
    return result

  def add_c_block_vector_tail(self):
    raise NotImplementedError()

  def add_c_block_tail(self):
    result = ""
    n = self.block_shape[1] // 2
    while n >= self.bits // self.c_bits():
      # This might be a whole vector.
      result += f"if (N & {n}) {{\n"
      result += indent(self.add_c_block_vectors(n), "  ")
      result += "\n}\n"
      n //= 2
    if self.block_shape[1] > self.bits // self.c_bits():
      result += "if (N > 0) {\n"
      result += indent(self.add_c_block_vector_tail(), "  ")
      result += "\n}\n"
    else:
      result += "assert(N > 0);\n"
      result += self.add_c_block_vector_tail()

    return result


class x86_sse2(x86):
  def add_c_block_vector_tail(self):
    result = ""
    result += f"assert(N < {self.bits//self.c_bits()});\n"

    result += "if (N & 2) {\n"

    # Load all of the output and add it, before writing anything.
    add_c_tiles = ""
    for i in range(0, self.block_shape[0]):
      add_c_tiles += (
          f"c_{i}_0 = {self._mm()}_add_ps(c_{i}_0,"
          f" _mm_loadl_pi(_mm_setzero_ps(), {self.c_in_ptr(i, 0, '__m64')}));\n"
      )
    result += "  if (C_in) {\n"
    result += indent(add_c_tiles, "    ") + "\n"
    result += "  }\n"

    for i in reversed(range(0, self.block_shape[0], self.tile_shape[0])):
      result += f"  _mm_storel_pi({self.c_out_ptr(i, 0, '__m64')}, c_{i}_0);\n"
      result += f"  c_{i}_0 = _mm_movehl_ps(c_{i}_0, c_{i}_0);\n"
    result += (
        f"  C_in = C_in ? offset_bytes(C_in, 2 * sizeof({self.c_type})) :"
        " nullptr;\n"
    )
    result += f"  C_out = offset_bytes(C_out, 2 * sizeof({self.c_type}));\n"
    result += "}\n"
    result += "if (N & 1) {\n"
    # Load all of the output and add it, before writing anything.
    add_c_tiles = ""
    for i in range(0, self.block_shape[0]):
      add_c_tiles += (
          f"c_{i}_0 = {self._mm()}_add_ss(c_{i}_0,"
          f" _mm_load_ss({self.c_in_ptr(i, 0)}));\n"
      )
    result += "  if (C_in) {\n"
    result += indent(add_c_tiles, "    ") + "\n"
    result += "  }\n"

    for i in reversed(range(0, self.block_shape[0], self.tile_shape[0])):
      result += f"  _mm_store_ss({self.c_out_ptr(i, 0)}, c_{i}_0);\n"
    result += "}\n"
    result += f"N = 0;\n"
    return result


class x86_avx(x86):
  def header(self):
    return """
#include <immintrin.h>

""" + super().header() + """
static const int32_t mask_table[16] = {-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0};
"""

  def add_c_block_vector_tail(self):
    result = ""
    result += f"assert(N < {self.bits//32});\n"

    # Load all of the output and add it, before writing anything.
    result += (
        f"const __m{self.bits}i mask = {self._mm()}_loadu_si{self.bits}((const"
        f" __m{self.bits}i*) &mask_table[8 - N*{self.c_bits()//32}]);\n"
    )

    add_c_tiles = ""
    for i in range(0, self.block_shape[0]):
      if self.c_type == "float":
        add_c_tiles += (
            f"c_{i}_0 = {self._mm()}_add_ps(c_{i}_0,"
            f" {self._mm()}_maskload_ps({self.c_in_ptr(i, 0)}, mask));\n"
        )
      elif self.c_type == "double":
        add_c_tiles += (
            f"c_{i}_0 = {self._mm()}_add_pd(c_{i}_0,"
            f" {self._mm()}_maskload_pd({self.c_in_ptr(i, 0)}, mask));\n"
        )
      elif self.c_type == "int32_t":
        add_c_tiles += (
            f"c_{i}_0 = {self._mm()}_add_epi32(c_{i}_0,"
            f" {self._mm()}_maskload_epi32({self.c_in_ptr(i, 0)}, mask));\n"
        )
      else:
        raise ValueError(f"Unsupported c_type: {self.c_type}")

    result += "if (C_in) {\n"
    result += indent(add_c_tiles, "  ") + "\n"
    result += "}\n"

    for i in reversed(range(0, self.block_shape[0], self.tile_shape[0])):
      if self.c_type == "float":
        result += (
            f"{self._mm()}_maskstore_ps({self.c_out_ptr(i, 0)}, mask,"
            f" c_{i}_0);\n"
        )
      elif self.c_type == "double":
        result += (
            f"{self._mm()}_maskstore_pd({self.c_out_ptr(i, 0)}, mask,"
            f" c_{i}_0);\n"
        )
      elif self.c_type == "int32_t":
        result += (
            f"{self._mm()}_maskstore_epi32({self.c_out_ptr(i, 0)}, mask,"
            f" c_{i}_0);\n"
        )
      else:
        raise ValueError(f"Unsupported c_type: {self.c_type}")

    result += f"N = 0;\n"
    return result


class x86_avx512(x86):
  def add_c_block_vector_tail(self):
    result = ""
    result += f"assert(N < {self.bits//self.c_bits()});\n"

    result += (
        "const __mmask16 mask = _cvtu32_mask16((uint32_t) ((1 << N) - 1));\n"
    )

    add_c_tiles = ""
    # Load all of the output and add it, before writing anything.
    for i in range(0, self.block_shape[0]):
      if self.c_type == "float":
        add_c_tiles += (
            f"c_{i}_0 = {self._mm()}_add_ps(c_{i}_0,"
            f" {self._mm()}_maskz_loadu_ps(mask, {self.c_in_ptr(i, 0)}));\n"
        )
      elif self.c_type == "double":
        add_c_tiles += (
            f"c_{i}_0 = {self._mm()}_add_pd(c_{i}_0,"
            f" {self._mm()}_maskz_loadu_pd(mask, {self.c_in_ptr(i, 0)}));\n"
        )
      elif self.c_type == "int32_t":
        add_c_tiles += (
            f"c_{i}_0 = {self._mm()}_add_epi32(c_{i}_0,"
            f" {self._mm()}_maskz_loadu_epi32(mask, {self.c_in_ptr(i, 0)}));\n"
        )
      else:
        raise ValueError(f"Unsupported c_type: {self.c_type}")
    result += "if (C_in) {\n"
    result += indent(add_c_tiles, "  ") + "\n"
    result += "}\n"

    for i in reversed(range(0, self.block_shape[0], self.tile_shape[0])):
      if self.c_type == "float":
        result += (
            f"{self._mm()}_mask_storeu_ps({self.c_out_ptr(i, 0)}, mask,"
            f" c_{i}_0);\n"
        )
      elif self.c_type == "double":
        result += (
            f"{self._mm()}_mask_storeu_pd({self.c_out_ptr(i, 0)}, mask,"
            f" c_{i}_0);\n"
        )
      elif self.c_type == "int32_t":
        result += (
            f"{self._mm()}_mask_storeu_epi32({self.c_out_ptr(i, 0)}, mask,"
            f" c_{i}_0);\n"
        )
      else:
        raise ValueError(f"Unsupported c_type: {self.c_type}")
    result += "N = 0;\n"
    return result


class x86_k2scaled:
  """Blockwise quantized dots, see `dot_flag::scaled_k2`.

  A mixin for integer dot kernel generators. These kernels compute the int32
  dot of each k2 slice (a block of the reduction) in `p` accumulators, like the
  corresponding int32 kernels compute their `c` accumulators, and then
  accumulate it into float `c` accumulators, scaled by `S(k2, j)`.

  Subclasses implement `p_tiles(i, j)`, the names of the `p` accumulators of
  tile (i, j) that `product` accumulates, `combine_p(i, j)`, which combines them
  into one vector of int32 values of the tile's columns, the masked loads of the
  fp32 scales of the tail (`scale_mask`, `masked_load_scale`), and the loads of
  fp16 scales (`load_scale_fp16`).

  With `scale_type="fp16"`, the scales are fp16 (see `dot_flag::scale_fp16`).
  These kernels read whole tiles of scales, even in the tail, which the packing
  of the scales allows.
  """

  def __init__(self, kind, int32_cost_model, scale_type="fp32"):
    super().__init__()
    self.kind = kind
    self.c_type = "float"
    self.scale_type = scale_type
    self.flags += ["dot_flag::scaled_k2"]
    if scale_type == "fp16":
      self.flags += ["dot_flag::scale_fp16"]
    else:
      assert scale_type == "fp32"
    # The integer part of these kernels is the same as the int32 kernels.
    self.dot_cost_model = int32_cost_model

  def scale_ctype(self):
    return "uint16_t" if self.scale_type == "fp16" else "float"

  def p_tiles(self, i, j):
    raise NotImplementedError()

  def combine_p(self, i, j):
    raise NotImplementedError()

  def scale_mask(self, j, valid):
    """Declares S_mask_j, a mask of the first `valid` of `tile_n` lanes."""
    raise NotImplementedError()

  def masked_load_scale(self, ptr, j):
    """Loads the scales at `ptr` that S_mask_j indicates."""
    raise NotImplementedError()

  def load_scale_fp16(self, ptr):
    """Loads a tile of fp16 scales at `ptr`, converted to fp32."""
    raise NotImplementedError()

  def header(self):
    # The kernels read their scales from the `dot_kernel_state`.
    return (
        '#include "ynnpack/kernels/dot/dot.h"\n'
        + super().header()
    )

  def begin_func(self, func_name):
    # `dot.h` declares this function with the default argument already.
    result = (
        super()
        .begin_func(func_name)
        .replace("dot_kernel_state* = nullptr", "dot_kernel_state* state")
    )
    result += f"""
  assert(K3 == 1);
  assert(state);
  const {self.scale_ctype()}* S = static_cast<const {self.scale_ctype()}*>(
      state->as<dot_scaled_k2_params>()->scale);
  const std::size_t S_stride_k2 =
      state->as<dot_scaled_k2_params>()->scale_stride_k2;
"""
    return result

  def init_c_tile(self, i, j):
    return x86.init_c_tile(self, i, j)

  def finalize_c_tile(self, i, j):
    return ""

  def init_p_block(self):
    mm = self._mm()
    result = ""
    for i in range(0, self.block_shape[0], self.tile_shape[0]):
      for j in range(0, self.block_shape[1], self.tile_shape[1]):
        for p in self.p_tiles(i, j):
          result += f"__m{self.bits}i {p} = {mm}_setzero_si{self.bits}();\n"
    return result

  def scale_p_block(self):
    """Accumulates the int32 dot of a k2 slice into c, scaled by S(k2, j)."""
    mm = self._mm()
    result = ""
    for j in range(0, self.block_shape[1], self.tile_shape[1]):
      jo = (j // self.b_chunk_n) * self.b_chunk_n
      ji = j - jo
      if self.scale_type == "fp16":
        load = self.load_scale_fp16(f"S_k2_{jo} + {ji}")
      elif self.handle_tail:
        # Unlike B, the scales might not be padded.
        load = self.masked_load_scale(f"S_k2_{jo} + {ji}", j)
      else:
        load = f"{mm}_loadu_ps(S_k2_{jo} + {ji})"
      result += f"const __m{self.bits} s_{j} = {load};\n"
    for i in range(0, self.block_shape[0], self.tile_shape[0]):
      for j in range(0, self.block_shape[1], self.tile_shape[1]):
        result += (
            f"c_{i}_{j} ="
            f" {self.fmadd_ps(f'{mm}_cvtepi32_ps({self.combine_p(i, j)})', f's_{j}', f'c_{i}_{j}')};\n"
        )
    return result

  def loop_k2(self):
    result = ""
    scale_ctype = self.scale_ctype()
    for j in range(0, self.block_shape[1], self.b_chunk_n):
      result += f"const void* B_k2_{j} = B_k3_{j};\n"
      # Like B, don't read scales of columns past the end of the row of scales
      # in tail cases.
      if j == 0:
        result += f"const {scale_ctype}* S_k2_0 = S;\n"
      else:
        result += f"const {scale_ctype}* S_k2_{j} = N <= {j} ? S : S + {j};\n"
    if self.handle_tail and self.scale_type != "fp16":
      tile_n = self.tile_shape[1]
      for j in range(0, self.block_shape[1], tile_n):
        result += self.scale_mask(j, f"(N > {j} ? min({tile_n}, N - {j}) : 0)")
    result += """const void *A_k2 = A_k3;
std::size_t k2 = K2;
do {
"""
    body = self.init_p_block()
    body += self.loop_k1()
    body += self.scale_p_block()
    body += "k2 -= 1;\n"
    for j in range(0, self.block_shape[1], self.b_chunk_n):
      body += f"B_k2_{j} = offset_bytes(B_k2_{j}, B_stride_k2);\n"
      body += f"S_k2_{j} = offset_bytes(S_k2_{j}, S_stride_k2);\n"
    body += "A_k2 = offset_bytes(A_k2, A_stride_k2);\n"

    result += indent(body, "  ")
    result += "\n} while (k2 > 0);\n"
    return result

  def add_c(self, handle_tail):
    # Like `dot_base.add_c`, but also advances the scales to the next block.
    block_n = self.block_shape[1]
    block = self.add_c_block()
    block += "\n"
    block += f"N -= {block_n};\n"
    block += f"B = offset_bytes(B, {self.b_tile_stride_n()} * {block_n});\n"
    block += f"S += {block_n};\n"
    block += (
        f"C_in = C_in ? offset_bytes(C_in, {block_n} *"
        f" sizeof({self.c_type})) : nullptr;\n"
    )
    block += (
        f"C_out = offset_bytes(C_out, {block_n} * sizeof({self.c_type}));\n"
    )

    if not handle_tail:
      return block
    result = f"if (N >= {block_n}) {{\n"
    result += indent(block, "  ")
    result += "\n} else {\n"
    result += indent(self.add_c_block_tail(), "  ")
    result += "\n}"
    return result


class x86_avx_k2scaled(x86_k2scaled):
  """`x86_k2scaled` for 256-bit vectors."""

  def begin_func(self, func_name):
    result = super().begin_func(func_name)
    if self.scale_type == "fp16" and "avx512" not in self.arch:
      # These kernels are compiled for AVX2, which doesn't imply F16C on
      # GCC/Clang (see `arch_flag::avx2_f16c`); MSVC enables F16C under
      # `/arch:AVX2` and does not support `__attribute__((target(...)))`.
      result = result.replace(
          "\nvoid ",
          "\n#if defined(__GNUC__) || defined(__clang__)\n"
          '__attribute__((target("f16c")))\n'
          "#endif\n"
          "void ",
          1,
      )
    return result

  def fmadd_ps(self, a, b, c):
    return f"_mm256_add_ps({c}, _mm256_mul_ps({a}, {b}))"

  def scale_mask(self, j, valid):
    return (
        f"const __m256i S_mask_{j} = _mm256_loadu_si256("
        f"reinterpret_cast<const __m256i*>(&mask_table[8 - {valid}]));\n"
    )

  def masked_load_scale(self, ptr, j):
    return f"_mm256_maskload_ps({ptr}, S_mask_{j})"

  def load_scale_fp16(self, ptr):
    return (
        "_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const"
        f" __m128i*>({ptr})))"
    )


class x86_avx512_k2scaled(x86_k2scaled):
  """`x86_k2scaled` for 512-bit vectors."""

  def fmadd_ps(self, a, b, c):
    return f"_mm512_fmadd_ps({a}, {b}, {c})"

  def scale_mask(self, j, valid):
    return (
        f"const __mmask16 S_mask_{j} = _cvtu32_mask16((1u << {valid}) - 1);\n"
    )

  def masked_load_scale(self, ptr, j):
    return f"_mm512_maskz_loadu_ps(S_mask_{j}, {ptr})"

  def load_scale_fp16(self, ptr):
    # AVX512F implies F16C.
    return (
        "_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const"
        f" __m256i*>({ptr})))"
    )
