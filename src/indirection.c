// Copyright (c) Facebook, Inc. and its affiliates.
// All rights reserved.
//
// Copyright 2019 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "src/xnnpack/indirection.h"

#include <assert.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "include/xnnpack.h"
#include "src/xnnpack/common.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/operator.h"

void xnn_indirection_init_conv2d(
  size_t output_tile_size,
  size_t output_start,
  size_t output_end,
  const void** indirection_buffer,
  const void* input,
  const void* zero_buffer,
  size_t input_pixel_stride,
  size_t input_height,
  size_t input_width,
  size_t output_height,
  size_t output_width,
  size_t kernel_height,
  size_t kernel_width,
  size_t stride_height,
  size_t stride_width,
  size_t dilation_height,
  size_t dilation_width,
  size_t input_padding_top,
  size_t input_padding_left)
{
  if (indirection_buffer == NULL || output_tile_size == 0 ||
      output_width == 0 || output_height == 0 ||
      output_start >= output_end) {
    return;
  }
  size_t output_size;
  if (!xnn_safe_mul(output_height, output_width, &output_size)) {
    return;
  }
  size_t kernel_size;
  if (!xnn_safe_mul(kernel_height, kernel_width, &kernel_size)) {
    return;
  }

  size_t cur_oy = output_start / output_width;
  size_t cur_ox = output_start % output_width;
  const size_t clamp_oy = (output_size - 1) / output_width;
  const size_t clamp_ox = (output_size - 1) % output_width;

  for (size_t output_tile_start = output_start; output_tile_start < output_end; output_tile_start += output_tile_size) {
    size_t oy = cur_oy;
    size_t ox = cur_ox;
    for (size_t output_tile_offset = 0; output_tile_offset < output_tile_size; output_tile_offset++) {
      const size_t output_index = output_tile_start + output_tile_offset;
      const bool clamped = output_index >= output_size - 1;
      const size_t output_x = clamped ? clamp_ox : ox;
      const size_t output_y = clamped ? clamp_oy : oy;

      for (size_t kernel_y = 0; kernel_y < kernel_height; kernel_y++) {
        const size_t input_y = output_y * stride_height + kernel_y * dilation_height - input_padding_top;
        if (input_y < input_height) {
          for (size_t kernel_x = 0; kernel_x < kernel_width; kernel_x++) {
            const size_t input_x = output_x * stride_width + kernel_x * dilation_width - input_padding_left;
            const size_t kernel_index = kernel_y * kernel_width + kernel_x;
            const size_t index = output_tile_start * kernel_size + kernel_index * output_tile_size + output_tile_offset;
            if (input_x < input_width) {
              indirection_buffer[index] = (const void*)
                ((uintptr_t) input + (input_y * input_width + input_x) * input_pixel_stride);
            } else {
              indirection_buffer[index] = zero_buffer;
            }
          }
        } else {
          for (size_t kernel_x = 0; kernel_x < kernel_width; kernel_x++) {
            const size_t kernel_index = kernel_y * kernel_width + kernel_x;
            const size_t index = output_tile_start * kernel_size + kernel_index * output_tile_size + output_tile_offset;
            indirection_buffer[index] = zero_buffer;
          }
        }
      }

      if (output_index < output_size - 1) {
        ox++;
        if (ox == output_width) {
          ox = 0;
          oy++;
        }
      }
    }
    cur_oy = oy;
    cur_ox = ox;
  }
}

void xnn_indirection_init_deconv2d(
  size_t output_tile_size,
  size_t output_start,
  size_t output_end,
  const void** indirection_buffer,
  const void* input,
  const size_t input_pixel_stride,
  const void* zero,
  const size_t input_height,
  const size_t input_width,
  const size_t output_height,
  const size_t output_width,
  const size_t kernel_height,
  const size_t kernel_width,
  const size_t stride_height,
  const size_t stride_width,
  const size_t dilation_height,
  const size_t dilation_width,
  const size_t padding_top,
  const size_t padding_left)
{
  if (indirection_buffer == NULL || output_tile_size == 0 ||
      output_width == 0 || output_height == 0 ||
      stride_height == 0 || stride_width == 0) {
    return;
  }
  assert(output_height != 0);
  assert(output_width != 0);
  size_t output_size;
  if (!xnn_safe_mul(output_height, output_width, &output_size)) {
    return;
  }
  size_t kernel_size;
  if (!xnn_safe_mul(kernel_height, kernel_width, &kernel_size)) {
    return;
  }

  size_t cur_oy = output_start / output_width;
  size_t cur_ox = output_start % output_width;
  const size_t clamp_oy = (output_size - 1) / output_width;
  const size_t clamp_ox = (output_size - 1) % output_width;

  for (size_t output_tile_start = output_start; output_tile_start < output_end; output_tile_start += output_tile_size) {
    size_t oy = cur_oy;
    size_t ox = cur_ox;
    for (size_t output_tile_offset = 0; output_tile_offset < output_tile_size; output_tile_offset++) {
      const size_t output_index = output_tile_start + output_tile_offset;
      const bool clamped = output_index >= output_size - 1;
      const size_t output_x = clamped ? clamp_ox : ox;
      const size_t output_y = clamped ? clamp_oy : oy;

      for (size_t kernel_y = 0; kernel_y < kernel_height; kernel_y++) {
        const size_t y = output_y + padding_top - kernel_y * dilation_height;
        const size_t input_y = y / stride_height;
        for (size_t kernel_x = 0; kernel_x < kernel_width; kernel_x++) {
          const size_t x = output_x + padding_left - kernel_x * dilation_width;
          const size_t input_x = x / stride_width;
          const size_t kernel_index = kernel_y * kernel_width + kernel_x;
          const size_t index = output_tile_start * kernel_size + kernel_index * output_tile_size + output_tile_offset;
          if (input_y * stride_height == y && input_y < input_height && input_x * stride_width == x && input_x < input_width) {
            indirection_buffer[index] = (const void*) ((uintptr_t) input + (input_y * input_width + input_x) * input_pixel_stride);
          } else {
            indirection_buffer[index] = zero;
          }
        }
      }

      if (output_index < output_size - 1) {
        ox++;
        if (ox == output_width) {
          ox = 0;
          oy++;
        }
      }
    }
    cur_oy = oy;
    cur_ox = ox;
  }
}

void xnn_indirection_init_subconv2d(
  size_t output_tile_size,
  size_t output_y_start,
  size_t output_y_end,
  const struct subconvolution_params* subconvolution_params,
  const void* input,
  const size_t input_pixel_stride,
  const void* zero,
  const size_t input_height,
  const size_t input_width,
  const size_t kernel_height,
  const size_t kernel_width,
  const size_t stride_height,
  const size_t stride_width,
  const size_t padding_top,
  const size_t padding_left)
{
  if (subconvolution_params == NULL ||
      subconvolution_params->indirection_buffer == NULL ||
      output_tile_size == 0 || stride_height == 0 || stride_width == 0 ||
      output_y_start >= output_y_end) {
    return;
  }
  const size_t modulo_padding_top = padding_top % stride_height;
  const size_t modulo_padding_left = padding_left % stride_width;
  for (size_t offset_y = 0; offset_y < stride_height; offset_y++) {
    const size_t slice_output_y_start = subtract_modulo(offset_y, modulo_padding_top, stride_height);
    for (size_t offset_x = 0; offset_x < stride_width; offset_x++) {
      const size_t slice_output_x_start = subtract_modulo(offset_x, modulo_padding_left, stride_width);
      const size_t sliced_output_height = subconvolution_params->slice_height;
      const size_t sliced_output_width = subconvolution_params->slice_width;
      const size_t slice_y_end = min(output_y_end, sliced_output_height);
      const void** indirection_buffer =
          (const void**) ((uintptr_t) subconvolution_params->indirection_buffer +
                          output_y_start * subconvolution_params->indirection_y_stride);

      for (size_t slice_y = output_y_start; slice_y < slice_y_end; slice_y++) {
        const size_t output_y = slice_output_y_start + slice_y * stride_height;
        for (size_t output_tile_start = 0; output_tile_start < sliced_output_width; output_tile_start += output_tile_size) {
          for (size_t kernel_y = offset_y; kernel_y < kernel_height; kernel_y += stride_height) {
            assert(doz(output_y + padding_top, kernel_y) % stride_height == 0);
            const size_t y = output_y + padding_top - kernel_y;
            const size_t input_y = y / stride_height;

            for (size_t kernel_x = offset_x; kernel_x < kernel_width; kernel_x += stride_width) {
              for (size_t output_tile_offset = 0; output_tile_offset < output_tile_size; output_tile_offset++) {
                const size_t sliced_output_x = min(output_tile_start + output_tile_offset, sliced_output_width - 1);
                const size_t output_x = slice_output_x_start + sliced_output_x * stride_width;

                assert(doz(output_x + padding_left, kernel_x) % stride_width == 0);
                const size_t x = output_x + padding_left - kernel_x;
                const size_t input_x = x / stride_width;

                if (input_y < input_height && input_x < input_width) {
                  *indirection_buffer++ =
                    (const void*) ((uintptr_t) input + (input_y * input_width + input_x) * input_pixel_stride);
                } else {
                  *indirection_buffer++ = zero;
                }
              }
            }
          }
        }
      }
      ++subconvolution_params;
    }
  }
}

void xnn_indirection_init_dwconv2d_compressed(
  size_t output_y_start,
  size_t output_y_end,
  const void** indirection_buffer,
  const void* input,
  size_t input_pixel_stride,
  const void* zero_buffer,
  size_t input_height,
  size_t input_width,
  size_t output_height,
  size_t output_width,
  size_t kernel_height,
  size_t kernel_width,
  size_t stride_height,
  size_t stride_width,
  size_t dilation_height,
  size_t dilation_width,
  size_t input_padding_top,
  size_t input_padding_left,
  size_t step_height,
  size_t step_width,
  size_t indirect_top_height,
  size_t indirect_bot_height,
  size_t primary_tile)
{
  if (indirection_buffer == NULL || output_y_start >= output_y_end ||
      output_y_end > output_height) {
    return;
  }
  assert(output_y_end <= output_height);
  assert(indirect_bot_height <= output_y_end);
  assert(indirect_top_height <= output_y_end - indirect_bot_height);

  // For the last few rows of indirection buffer, output_y is not the same as
  // indirection_y due to compression of the middle rows. So we track the y
  // offset of indirection buffer separately.
  size_t indirection_y = output_y_start;

  // Top and middle section:
  // - indirect_top_height rows of input pointers
  // - (optional) 1 row of input pointers (compressed section)
  // indirect_top_height can be equals output_y_end, in that case we don't want
  // to write any rows here, hence the additional check that
  // output_y < output_y_end. This allows callers to call this function to write
  // uncompressed indirection buffers (by passing indirect_top_height ==
  // output_y_end && indirect_bot_height == 0).
  for (size_t output_y = output_y_start;
       output_y < indirect_top_height + 1 && output_y < output_y_end;
       output_y++, indirection_y++) {
    for (size_t kernel_y = 0; kernel_y < kernel_height; kernel_y++) {
      const size_t input_y = output_y * stride_height +
        kernel_y * dilation_height - input_padding_top;
      if (input_y < input_height) {
        for (size_t output_x = 0; output_x < output_width; output_x++) {
          for (size_t kernel_x = 0; kernel_x < kernel_width; kernel_x++) {
            const size_t input_x = output_x * stride_width +
              kernel_x * dilation_width - input_padding_left;
            const size_t index = indirection_y * step_height +
              (output_x * step_width + kernel_x) * kernel_height + kernel_y;
            if (input_x < input_width) {
              indirection_buffer[index] =
                (const void*) ((uintptr_t) input +
                  (input_y * input_width + input_x) * input_pixel_stride);
            } else {
              indirection_buffer[index] = zero_buffer;
            }
          }
        }
      } else {
        for (size_t output_x = 0; output_x < output_width; output_x++) {
          for (size_t kernel_x = 0; kernel_x < kernel_width; kernel_x++) {
            const size_t index = indirection_y * step_height + (output_x * step_width + kernel_x) * kernel_height + kernel_y;
            indirection_buffer[index] = zero_buffer;
          }
        }
      }
    }
  }

  // And output_y starts at the bottom, since the middle section is compressed.
  const size_t bot_start = doz(output_y_end, indirect_bot_height);
  for (size_t output_y = bot_start; output_y < output_y_end;
       output_y++, indirection_y++) {
    for (size_t kernel_y = 0; kernel_y < kernel_height; kernel_y++) {
      const size_t input_y = output_y * stride_height +
        kernel_y * dilation_height - input_padding_top;
      if (input_y < input_height) {
        for (size_t output_x = 0; output_x < output_width; output_x++) {
          for (size_t kernel_x = 0; kernel_x < kernel_width; kernel_x++) {
            const size_t input_x = output_x * stride_width +
              kernel_x * dilation_width - input_padding_left;
            const size_t index = indirection_y * step_height +
              (output_x * step_width + kernel_x) * kernel_height + kernel_y;
            if (input_x < input_width) {
              indirection_buffer[index] =
                (const void*) ((uintptr_t) input +
                  (input_y * input_width + input_x) * input_pixel_stride);
            } else {
              indirection_buffer[index] = zero_buffer;
            }
          }
        }
      } else {
        for (size_t output_x = 0; output_x < output_width; output_x++) {
          for (size_t kernel_x = 0; kernel_x < kernel_width; kernel_x++) {
            const size_t index = indirection_y * step_height +
              (output_x * step_width + kernel_x) * kernel_height + kernel_y;
            indirection_buffer[index] = zero_buffer;
          }
        }
      }
    }
  }

  if (output_y_end == output_height && indirection_y > 0 && step_height > 0) {
    size_t kernel_size;
    if (!xnn_safe_mul(kernel_height, kernel_width, &kernel_size)) {
      return;
    }
    const size_t total_step = indirection_y * step_height;
    if (total_step >= kernel_size) {
      const void* last_output_pixel = indirection_buffer[total_step - 1];
      const size_t last_kernel_index = total_step - kernel_size;
      for (size_t tile_index = kernel_size; tile_index < primary_tile;
           tile_index++) {
        indirection_buffer[last_kernel_index + tile_index] = last_output_pixel;
      }
    }
  }
}

void xnn_indirection_init_dwconv2d(
  size_t output_y_start,
  size_t output_y_end,
  const void** indirection_buffer,
  const void* input,
  size_t input_pixel_stride,
  const void* zero_buffer,
  size_t input_height,
  size_t input_width,
  size_t output_height,
  size_t output_width,
  size_t kernel_height,
  size_t kernel_width,
  size_t stride_height,
  size_t stride_width,
  size_t dilation_height,
  size_t dilation_width,
  size_t input_padding_top,
  size_t input_padding_left,
  size_t step_height,
  size_t step_width,
  size_t primary_tile)
{
  if (indirection_buffer == NULL || output_y_start >= output_y_end) {
    return;
  }
  xnn_indirection_init_dwconv2d_compressed(
    output_y_start,
    output_y_end,
    indirection_buffer,
    input,
    input_pixel_stride,
    zero_buffer,
    input_height,
    input_width,
    output_height,
    output_width,
    kernel_height,
    kernel_width,
    stride_height,
    stride_width,
    dilation_height,
    dilation_width,
    input_padding_top,
    input_padding_left,
    step_height,
    step_width,
    /*indirect_top_height=*/output_y_end,
    /*indirect_bot_height=*/0,
    primary_tile);
}

void xnn_indirection_init_maxpool2d(
  const void** indirection_buffer,
  const void* input,
  const size_t input_pixel_stride,
  const size_t input_height,
  const size_t input_width,
  const size_t output_height,
  const size_t output_width,
  const size_t kernel_height,
  const size_t kernel_width,
  const size_t stride_height,
  const size_t stride_width,
  const size_t dilation_height,
  const size_t dilation_width,
  const size_t input_padding_top,
  const size_t input_padding_left,
  const size_t step_height,
  const size_t step_width)
{
  if (indirection_buffer == NULL || input_width == 0 || input_height == 0 ||
      output_height == 0 || output_width == 0 ||
      dilation_height == 0 || dilation_width == 0) {
    return;
  }
  assert(input_width > 0);
  assert(input_height > 0);
  const bool any_dilation = (dilation_height | dilation_width) > 1;

  if (any_dilation) {
    // Clamp to the border doesn't work for pooling with dilation.
    // To implement this correctly, we need to move toward the valid region in
    // steps of the dilation factor, until we are in bounds.
    for (size_t output_y = 0; output_y < output_height; output_y++) {
      size_t safe_input_y = output_y * stride_height;
      while (safe_input_y < input_padding_top) {
        safe_input_y += dilation_height;
      }
      safe_input_y -= input_padding_top;

      for (size_t pooling_y = 0; pooling_y < kernel_height; pooling_y++) {
        size_t input_y = output_y * stride_height + pooling_y * dilation_height;
        while (input_y < input_padding_top) {
          input_y += dilation_height;
        }
        while (input_y >= input_height + input_padding_top) {
          input_y = doz(input_y, dilation_height);
        }
        // When dilation_height > input_height the loop above can step below
        // input_padding_top, so the subtraction would underflow. Clamp the
        // result to the last valid input row to stay in bounds.
        input_y = min(doz(input_y, input_padding_top), input_height - 1);

        for (size_t output_x = 0; output_x < output_width; output_x++) {
          size_t safe_input_x = output_x * stride_width;
          while (safe_input_x < input_padding_left) {
            safe_input_x += dilation_width;
          }
          safe_input_x -= input_padding_left;

          for (size_t pooling_x = 0; pooling_x < kernel_width; pooling_x++) {
            size_t input_x = output_x * stride_width + pooling_x * dilation_width;
            while (input_x < input_padding_left) {
              input_x += dilation_width;
            }
            while (input_x >= input_width + input_padding_left) {
              input_x = doz(input_x, dilation_width);
            }
            // When dilation_width > input_width the loop above can step below
            // input_padding_left, so the subtraction would underflow. Clamp the
            // result to the last valid input column to stay in bounds.
            input_x = min(doz(input_x, input_padding_left), input_width - 1);

            const size_t index = output_y * step_height + output_x * step_width * kernel_height + pooling_x * kernel_height + pooling_y;
            indirection_buffer[index] = (const void*) ((uintptr_t) input + (input_y * input_width + input_x) * input_pixel_stride);
          }
        }
      }
    }
  } else {
    const size_t input_x_max = input_width - 1;
    const size_t input_y_max = input_height - 1;
    for (size_t output_y = 0; output_y < output_height; output_y++) {
      for (size_t pooling_y = 0; pooling_y < kernel_height; pooling_y++) {
        const size_t input_y = min(doz(output_y * stride_height + pooling_y * dilation_height, input_padding_top), input_y_max);
        for (size_t output_x = 0; output_x < output_width; output_x++) {
          for (size_t pooling_x = 0; pooling_x < kernel_width; pooling_x++) {
            const size_t input_x = min(doz(output_x * stride_width + pooling_x * dilation_width, input_padding_left), input_x_max);
            const size_t index = output_y * step_height + output_x * step_width * kernel_height + pooling_x * kernel_height + pooling_y;
            indirection_buffer[index] = (const void*) ((uintptr_t) input + (input_y * input_width + input_x) * input_pixel_stride);
          }
        }
      }
    }
  }
}

void xnn_indirection_init_resize_bilinear2d_hwc_f16(
  size_t output_y_start,
  size_t output_y_end,
  size_t input_pixel_stride,
  size_t input_height,
  size_t input_width,
  size_t output_height,
  size_t output_width,
  const void* input,
  const void** indirection_buffer,
  void* packed_weights,
  bool align_corners,
  bool tensorflow_legacy)
{
  if (indirection_buffer == NULL || packed_weights == NULL || input == NULL ||
      output_y_start >= output_y_end || output_y_end > output_height ||
      input_height == 0 || input_width == 0 ||
      output_height == 0 || output_width == 0 ||
      input_height >= 16777216 || input_width >= 16777216 ||
      output_height >= 16777216 || output_width >= 16777216) {
    return;
  }
  assert(input_height != 0);
  assert(input_height < 16777216 /* 2**24 */);
  assert(input_width != 0);
  assert(input_width < 16777216 /* 2**24 */);
  assert(output_height != 0);
  assert(output_height < 16777216 /* 2**24 */);
  assert(output_width != 0);
  assert(output_width < 16777216 /* 2**24 */);

  const int32_t width_adjustment = (int32_t) (align_corners && output_width != 1);
  const int32_t height_adjustment = (int32_t) (align_corners && output_height != 1);
  const float width_scale =
    (float) ((int32_t) input_width - width_adjustment) / (float) ((int32_t) output_width - width_adjustment);
  const float height_scale =
    (float) ((int32_t) input_height - height_adjustment) / (float) ((int32_t) output_height - height_adjustment);

  xnn_float16* w = (xnn_float16*) packed_weights;
  indirection_buffer += 4 * output_y_start * output_width;
  w += 2 * output_y_start * output_width;

  const uint32_t input_y_max = (uint32_t) input_height - 1;
  const uint32_t input_x_max = (uint32_t) input_width - 1;
  if (tensorflow_legacy || align_corners) {
    for (size_t output_y = output_y_start; output_y < output_y_end; output_y++) {
      const float input_y = math_min_f32((float) (int32_t) output_y * height_scale, (float) input_y_max);
      assert(input_y >= 0.0f);
      assert(input_y < (float) input_height);

      const uint32_t input_y_top = (uint32_t) (int32_t) input_y;
      const uint32_t input_y_bottom = math_min_u32(input_y_top + 1, input_y_max);
      const float alpha_y = input_y - (float) input_y_top;
      for (size_t output_x = 0; output_x < output_width; output_x++) {
        const float input_x = math_min_f32((float) (int32_t) output_x * width_scale, (float) input_x_max);
        assert(input_x >= 0.0f);
        assert(input_x < (float) input_width);

        const uint32_t input_x_left = (uint32_t) (int32_t) input_x;
        const uint32_t input_x_right = math_min_u32(input_x_left + 1, input_x_max);
        const float alpha_x = input_x - (float) input_x_left;
        indirection_buffer[0] =
          (void*) ((uintptr_t) input + (input_y_top * input_width + input_x_left) * input_pixel_stride);
        indirection_buffer[1] =
          (void*) ((uintptr_t) input + (input_y_top * input_width + input_x_right) * input_pixel_stride);
        indirection_buffer[2] =
          (void*) ((uintptr_t) input + (input_y_bottom * input_width + input_x_left) * input_pixel_stride);
        indirection_buffer[3] =
          (void*) ((uintptr_t) input + (input_y_bottom * input_width + input_x_right) * input_pixel_stride);
        w[0] = xnn_float16_from_float(alpha_x);
        w[1] = xnn_float16_from_float(alpha_y);
        indirection_buffer += 4;
        w += 2;
      }
    }
  } else {
    const float height_offset = 0.5f * height_scale - 0.5f;
    const float width_offset = 0.5f * width_scale - 0.5f;
    for (size_t output_y = output_y_start; output_y < output_y_end; output_y++) {
      float input_y = (float) (int32_t) output_y * height_scale + height_offset;
      input_y = math_min_f32(math_max_f32(input_y, 0.0f), (float) input_y_max);
      const uint32_t input_y_top = (uint32_t) (int32_t) input_y;
      assert((int32_t) input_y_top >= 0);
      const uint32_t input_y_bottom = math_min_u32(input_y_top + 1, input_y_max);
      const float alpha_y = input_y - (float) input_y_top;
      for (size_t output_x = 0; output_x < output_width; output_x++) {
        float input_x = (float) (int32_t) output_x * width_scale + width_offset;
        input_x = math_min_f32(math_max_f32(input_x, 0.0f), (float) input_x_max);
        const uint32_t input_x_left = (uint32_t) (int32_t) input_x;
        assert((int32_t) input_x_left >= 0);
        const uint32_t input_x_right = math_min_u32(input_x_left + 1, input_x_max);
        const float alpha_x = input_x - (float) input_x_left;
        indirection_buffer[0] =
          (void*) ((uintptr_t) input + (input_y_top * input_width + input_x_left) * input_pixel_stride);
        indirection_buffer[1] =
          (void*) ((uintptr_t) input + (input_y_top * input_width + input_x_right) * input_pixel_stride);
        indirection_buffer[2] =
          (void*) ((uintptr_t) input + (input_y_bottom * input_width + input_x_left) * input_pixel_stride);
        indirection_buffer[3] =
          (void*) ((uintptr_t) input + (input_y_bottom * input_width + input_x_right) * input_pixel_stride);
        w[0] = xnn_float16_from_float(alpha_x);
        w[1] = xnn_float16_from_float(alpha_y);
        indirection_buffer += 4;
        w += 2;
      }
    }
  }
}

void xnn_indirection_init_resize_bilinear2d_hwc_f32(
  size_t output_y_start,
  size_t output_y_end,
  size_t input_pixel_stride,
  size_t input_height,
  size_t input_width,
  size_t output_height,
  size_t output_width,
  const void* input,
  const void** indirection_buffer,
  void* packed_weights_ptr,
  bool align_corners,
  bool tensorflow_legacy)
{
  float* packed_weights = (float*) packed_weights_ptr;
  if (indirection_buffer == NULL || packed_weights == NULL || input == NULL ||
      output_y_start >= output_y_end || output_y_end > output_height ||
      input_height == 0 || input_width == 0 ||
      output_height == 0 || output_width == 0 ||
      input_height >= 16777216 || input_width >= 16777216 ||
      output_height >= 16777216 || output_width >= 16777216) {
    return;
  }
  assert(input_height != 0);
  assert(input_height < 16777216 /* 2**24 */);
  assert(input_width != 0);
  assert(input_width < 16777216 /* 2**24 */);
  assert(output_height != 0);
  assert(output_height < 16777216 /* 2**24 */);
  assert(output_width != 0);
  assert(output_width < 16777216 /* 2**24 */);

  const int32_t width_adjustment = (int32_t) (align_corners && output_width != 1);
  const int32_t height_adjustment = (int32_t) (align_corners && output_height != 1);
  const float width_scale =
    (float) ((int32_t) input_width - width_adjustment) / (float) ((int32_t) output_width - width_adjustment);
  const float height_scale =
    (float) ((int32_t) input_height - height_adjustment) / (float) ((int32_t) output_height - height_adjustment);

  const uint32_t input_y_max = (uint32_t) input_height - 1;
  const uint32_t input_x_max = (uint32_t) input_width - 1;

  indirection_buffer += 4 * output_y_start * output_width;
  packed_weights += 2 * output_y_start * output_width;

  if (tensorflow_legacy || align_corners) {
    for (size_t output_y = output_y_start; output_y < output_y_end; output_y++) {
      const float input_y = math_min_f32((float) (int32_t) output_y * height_scale, (float) input_y_max);
      assert(input_y >= 0.0f);
      assert(input_y < (float) input_height);

      const uint32_t input_y_top = (uint32_t) (int32_t) input_y;
      const uint32_t input_y_bottom = math_min_u32(input_y_top + 1, input_y_max);
      const float alpha_y = input_y - (float) input_y_top;
      for (size_t output_x = 0; output_x < output_width; output_x++) {
        const float input_x = math_min_f32((float) (int32_t) output_x * width_scale, (float) input_x_max);
        assert(input_x >= 0.0f);
        assert(input_x < (float) input_width);

        const uint32_t input_x_left = (uint32_t) (int32_t) input_x;
        const uint32_t input_x_right = math_min_u32(input_x_left + 1, input_x_max);
        const float alpha_x = input_x - (float) input_x_left;
        indirection_buffer[0] =
          (void*) ((uintptr_t) input + (input_y_top * input_width + input_x_left) * input_pixel_stride);
        indirection_buffer[1] =
          (void*) ((uintptr_t) input + (input_y_top * input_width + input_x_right) * input_pixel_stride);
        indirection_buffer[2] =
          (void*) ((uintptr_t) input + (input_y_bottom * input_width + input_x_left) * input_pixel_stride);
        indirection_buffer[3] =
          (void*) ((uintptr_t) input + (input_y_bottom * input_width + input_x_right) * input_pixel_stride);
        packed_weights[0] = alpha_x;
        packed_weights[1] = alpha_y;
        indirection_buffer += 4;
        packed_weights += 2;
      }
    }
  } else {
    const float height_offset = 0.5f * height_scale - 0.5f;
    const float width_offset = 0.5f * width_scale - 0.5f;
    for (size_t output_y = output_y_start; output_y < output_y_end; output_y++) {
      float input_y = (float) (int32_t) output_y * height_scale + height_offset;
      input_y = math_min_f32(math_max_f32(input_y, 0.0f), (float) input_y_max);
      const uint32_t input_y_top = (uint32_t) (int32_t) input_y;
      assert((int32_t) input_y_top >= 0);
      const uint32_t input_y_bottom = math_min_u32(input_y_top + 1, input_y_max);
      const float alpha_y = input_y - (float) input_y_top;
      for (size_t output_x = 0; output_x < output_width; output_x++) {
        float input_x = (float) (int32_t) output_x * width_scale + width_offset;
        input_x = math_min_f32(math_max_f32(input_x, 0.0f), (float) input_x_max);
        const uint32_t input_x_left = (uint32_t) (int32_t) input_x;
        assert((int32_t) input_x_left >= 0);
        const uint32_t input_x_right = math_min_u32(input_x_left + 1, input_x_max);
        const float alpha_x = input_x - (float) input_x_left;
        indirection_buffer[0] =
          (void*) ((uintptr_t) input + (input_y_top * input_width + input_x_left) * input_pixel_stride);
        indirection_buffer[1] =
          (void*) ((uintptr_t) input + (input_y_top * input_width + input_x_right) * input_pixel_stride);
        indirection_buffer[2] =
          (void*) ((uintptr_t) input + (input_y_bottom * input_width + input_x_left) * input_pixel_stride);
        indirection_buffer[3] =
          (void*) ((uintptr_t) input + (input_y_bottom * input_width + input_x_right) * input_pixel_stride);
        packed_weights[0] = alpha_x;
        packed_weights[1] = alpha_y;
        indirection_buffer += 4;
        packed_weights += 2;
      }
    }
  }
}

void xnn_indirection_init_resize_bilinear2d_hwc_q11(
  size_t output_y_start,
  size_t output_y_end,
  size_t input_pixel_stride,
  size_t input_height,
  size_t input_width,
  size_t output_height,
  size_t output_width,
  const void* input,
  const void** indirection_buffer,
  void* packed_weights_ptr,
  bool align_corners,
  bool tensorflow_legacy)
{
  int16_t* packed_weights = (int16_t*) packed_weights_ptr;
  if (indirection_buffer == NULL || packed_weights == NULL || input == NULL ||
      output_y_start >= output_y_end || output_y_end > output_height ||
      input_height == 0 || input_width == 0 ||
      output_height == 0 || output_width == 0 ||
      input_height >= 16777216 || input_width >= 16777216 ||
      output_height >= 16777216 || output_width >= 16777216) {
    return;
  }
  assert(input_height != 0);
  assert(input_height < 16777216 /* 2**24 */);
  assert(input_width != 0);
  assert(input_width < 16777216 /* 2**24 */);
  assert(output_height != 0);
  assert(output_height < 16777216 /* 2**24 */);
  assert(output_width != 0);
  assert(output_width < 16777216 /* 2**24 */);

  const int32_t width_adjustment = (int32_t) (align_corners && output_width != 1);
  const int32_t height_adjustment = (int32_t) (align_corners && output_height != 1);
  const float width_scale =
    (float) ((int32_t) input_width - width_adjustment) / (float) ((int32_t) output_width - width_adjustment);
  const float height_scale =
    (float) ((int32_t) input_height - height_adjustment) / (float) ((int32_t) output_height - height_adjustment);

  const uint32_t input_y_max = (uint32_t) input_height - 1;
  const uint32_t input_x_max = (uint32_t) input_width - 1;

  indirection_buffer += 4 * output_y_start * output_width;
  packed_weights += 2 * output_y_start * output_width;

  if (tensorflow_legacy || align_corners) {
    for (size_t output_y = output_y_start; output_y < output_y_end; output_y++) {
      const float input_y = math_min_f32((float) (int32_t) output_y * height_scale, (float) input_y_max);
      assert(input_y >= 0.0f);
      assert(input_y < (float) input_height);

      const uint32_t input_y_top = (uint32_t) (int32_t) input_y;
      const uint32_t input_y_bottom = math_min_u32(input_y_top + 1, input_y_max);
      const float alpha_y = input_y - (float) input_y_top;
      for (size_t output_x = 0; output_x < output_width; output_x++) {
        const float input_x = math_min_f32((float) (int32_t) output_x * width_scale, (float) input_x_max);
        assert(input_x >= 0.0f);
        assert(input_x < (float) input_width);

        const uint32_t input_x_left = (uint32_t) (int32_t) input_x;
        const uint32_t input_x_right = math_min_u32(input_x_left + 1, input_x_max);
        const float alpha_x = input_x - (float) input_x_left;
        indirection_buffer[0] =
          (void*) ((uintptr_t) input + (input_y_top * input_width + input_x_left) * input_pixel_stride);
        indirection_buffer[1] =
          (void*) ((uintptr_t) input + (input_y_top * input_width + input_x_right) * input_pixel_stride);
        indirection_buffer[2] =
          (void*) ((uintptr_t) input + (input_y_bottom * input_width + input_x_left) * input_pixel_stride);
        indirection_buffer[3] =
          (void*) ((uintptr_t) input + (input_y_bottom * input_width + input_x_right) * input_pixel_stride);
        packed_weights[0] = (int16_t) lrintf(alpha_x * 0x1.0p+11f);
        packed_weights[1] = (int16_t) lrintf(alpha_y * 0x1.0p+11f);
        indirection_buffer += 4;
        packed_weights += 2;
      }
    }
  } else {
    const float height_offset = 0.5f * height_scale - 0.5f;
    const float width_offset = 0.5f * width_scale - 0.5f;
    for (size_t output_y = output_y_start; output_y < output_y_end; output_y++) {
      float input_y = (float) (int32_t) output_y * height_scale + height_offset;
      input_y = math_min_f32(math_max_f32(input_y, 0.0f), (float) input_y_max);
      const uint32_t input_y_top = (uint32_t) (int32_t) input_y;
      assert((int32_t) input_y_top >= 0);
      const uint32_t input_y_bottom = math_min_u32(input_y_top + 1, input_y_max);
      const float alpha_y = input_y - (float) input_y_top;
      for (size_t output_x = 0; output_x < output_width; output_x++) {
        float input_x = (float) (int32_t) output_x * width_scale + width_offset;
        input_x = math_min_f32(math_max_f32(input_x, 0.0f), (float) input_x_max);
        const uint32_t input_x_left = (uint32_t) (int32_t) input_x;
        assert((int32_t) input_x_left >= 0);
        const uint32_t input_x_right = math_min_u32(input_x_left + 1, input_x_max);
        const float alpha_x = input_x - (float) input_x_left;
        indirection_buffer[0] =
          (void*) ((uintptr_t) input + (input_y_top * input_width + input_x_left) * input_pixel_stride);
        indirection_buffer[1] =
          (void*) ((uintptr_t) input + (input_y_top * input_width + input_x_right) * input_pixel_stride);
        indirection_buffer[2] =
          (void*) ((uintptr_t) input + (input_y_bottom * input_width + input_x_left) * input_pixel_stride);
        indirection_buffer[3] =
          (void*) ((uintptr_t) input + (input_y_bottom * input_width + input_x_right) * input_pixel_stride);
        packed_weights[0] = (int16_t) lrintf(alpha_x * 0x1.0p+11f);
        packed_weights[1] = (int16_t) lrintf(alpha_y * 0x1.0p+11f);
        indirection_buffer += 4;
        packed_weights += 2;
      }
    }
  }
}

void xnn_indirection_init_resize_bilinear2d_chw_f16(
  size_t input_pixel_stride,
  size_t input_height,
  size_t input_width,
  size_t output_height,
  size_t output_width,
  const void* input,
  const void** indirection_buffer,
  void* packed_weights,
  bool align_corners,
  bool tensorflow_legacy)
{
  if (indirection_buffer == NULL || packed_weights == NULL || input == NULL ||
      input_height <= 1 || input_width <= 1 ||
      output_height == 0 || output_width == 0 ||
      input_height >= 16777216 || input_width >= 16777216 ||
      output_height >= 16777216 || output_width >= 16777216) {
    return;
  }
  assert(input_height > 1);
  assert(input_height < 16777216 /* 2**24 */);
  assert(input_width > 1);
  assert(input_width < 16777216 /* 2**24 */);
  assert(output_height != 0);
  assert(output_height < 16777216 /* 2**24 */);
  assert(output_width != 0);
  assert(output_width < 16777216 /* 2**24 */);

  const int32_t width_adjustment = (int32_t) (align_corners && output_width != 1);
  const int32_t height_adjustment = (int32_t) (align_corners && output_height != 1);
  const float width_scale =
    (float) ((int32_t) input_width - width_adjustment) / (float) ((int32_t) output_width - width_adjustment);
  const float height_scale =
    (float) ((int32_t) input_height - height_adjustment) / (float) ((int32_t) output_height - height_adjustment);

  xnn_float16* w = (xnn_float16*) packed_weights;
  const uint32_t input_y_max = (uint32_t) input_height - 1;
  const uint32_t input_x_max = (uint32_t) input_width - 1;
  if (tensorflow_legacy || align_corners) {
    for (size_t output_y = 0; output_y < output_height; output_y++) {
      const float input_y = math_min_f32((float) (int32_t) output_y * height_scale, (float) input_y_max);
      assert(input_y >= 0.0f);
      assert(input_y < (float) input_height);

      const uint32_t input_y_top = (uint32_t) (int32_t) input_y;
      const uint32_t input_y_bottom = math_min_u32(input_y_top + 1, input_y_max);
      const float alpha_y = input_y - (float) input_y_top;
      for (size_t output_x = 0; output_x < output_width; output_x++) {
        const float input_x = math_min_f32((float) (int32_t) output_x * width_scale, (float) input_x_max);
        assert(input_x >= 0.0f);
        assert(input_x < (float) input_width);

        uint32_t input_x_left = (uint32_t) (int32_t) input_x;

        float alpha_x = input_x - (float) input_x_left;
        if (input_x_left == input_x_max) {
          // Ensure that there is a pixel to the right of the one pointed at,
          // as required by some CHW kernels.
          --input_x_left;
          alpha_x = 1.0f;
        }
       indirection_buffer[0] =
          (void*) ((uintptr_t) input + (input_y_top * input_width + input_x_left) * input_pixel_stride);
       indirection_buffer[1] =
          (void*) ((uintptr_t) input + (input_y_bottom * input_width + input_x_left) * input_pixel_stride);
        w[0] = xnn_float16_from_float(alpha_x);
        w[1] = xnn_float16_from_float(alpha_y);
        indirection_buffer += 2;
        w += 2;
      }
    }
  } else {
    const float height_offset = 0.5f * height_scale - 0.5f;
    const float width_offset = 0.5f * width_scale - 0.5f;
    for (size_t output_y = 0; output_y < output_height; output_y++) {
      float input_y = (float) (int32_t) output_y * height_scale + height_offset;
      input_y = math_min_f32(math_max_f32(input_y, 0.0f), (float) input_y_max);
      const uint32_t input_y_top = (uint32_t) (int32_t) input_y;
      assert((int32_t) input_y_top >= 0);
      const uint32_t input_y_bottom = math_min_u32(input_y_top + 1, input_y_max);
      const float alpha_y = input_y - (float) input_y_top;
      for (size_t output_x = 0; output_x < output_width; output_x++) {
        float input_x = (float) (int32_t) output_x * width_scale + width_offset;
        input_x = math_min_f32(math_max_f32(input_x, 0.0f), (float) input_x_max);
        uint32_t input_x_left = (uint32_t) (int32_t) input_x;
        assert((int32_t) input_x_left >= 0);

        float alpha_x = input_x - (float) input_x_left;
        if (input_x_left == input_x_max) {
          // Ensure that there is a pixel to the right of the one pointed at,
          // as required by some CHW kernels.
          --input_x_left;
          alpha_x = 1.0f;
        }

        indirection_buffer[0] =
          (void*) ((uintptr_t) input + (input_y_top * input_width + input_x_left) * input_pixel_stride);
        indirection_buffer[1] =
          (void*) ((uintptr_t) input + (input_y_bottom * input_width + input_x_left) * input_pixel_stride);
        w[0] = xnn_float16_from_float(alpha_x);
        w[1] = xnn_float16_from_float(alpha_y);
        indirection_buffer += 2;
        w += 2;
      }
    }
  }
}

void xnn_indirection_init_resize_bilinear2d_chw_f32(
  size_t input_pixel_stride,
  size_t input_height,
  size_t input_width,
  size_t output_height,
  size_t output_width,
  const void* input,
  const void** indirection_buffer,
  void* packed_weights_ptr,
  bool align_corners,
  bool tensorflow_legacy)
{
  float* packed_weights = (float*) packed_weights_ptr;
  if (indirection_buffer == NULL || packed_weights == NULL || input == NULL ||
      input_height <= 1 || input_width <= 1 ||
      output_height == 0 || output_width == 0 ||
      input_height >= 16777216 || input_width >= 16777216 ||
      output_height >= 16777216 || output_width >= 16777216) {
    return;
  }
  assert(input_height > 1);
  assert(input_height < 16777216 /* 2**24 */);
  assert(input_width > 1);
  assert(input_width < 16777216 /* 2**24 */);
  assert(output_height != 0);
  assert(output_height < 16777216 /* 2**24 */);
  assert(output_width != 0);
  assert(output_width < 16777216 /* 2**24 */);

  const int32_t width_adjustment = (int32_t) (align_corners && output_width != 1);
  const int32_t height_adjustment = (int32_t) (align_corners && output_height != 1);
  const float width_scale =
    (float) ((int32_t) input_width - width_adjustment) / (float) ((int32_t) output_width - width_adjustment);
  const float height_scale =
    (float) ((int32_t) input_height - height_adjustment) / (float) ((int32_t) output_height - height_adjustment);

  const uint32_t input_y_max = (uint32_t) input_height - 1;
  const uint32_t input_x_max = (uint32_t) input_width - 1;
  if (tensorflow_legacy || align_corners) {
    for (size_t output_y = 0; output_y < output_height; output_y++) {
      const float input_y = math_min_f32((float) (int32_t) output_y * height_scale, (float) input_y_max);
      assert(input_y >= 0.0f);
      assert(input_y < (float) input_height);

      const uint32_t input_y_top = (uint32_t) (int32_t) input_y;
      const uint32_t input_y_bottom = math_min_u32(input_y_top + 1, input_y_max);
      const float alpha_y = input_y - (float) input_y_top;
      for (size_t output_x = 0; output_x < output_width; output_x++) {
        const float input_x = math_min_f32((float) (int32_t) output_x * width_scale, (float) input_x_max);
        assert(input_x >= 0.0f);
        assert(input_x < (float) input_width);

        uint32_t input_x_left = (uint32_t) (int32_t) input_x;

        float alpha_x = input_x - (float) input_x_left;
        if (input_x_left == input_x_max) {
          // Ensure that there is a pixel to the right of the one pointed at,
          // as required by some CHW kernels.
          --input_x_left;
          alpha_x = 1.0f;
        }
       indirection_buffer[0] =
          (void*) ((uintptr_t) input + (input_y_top * input_width + input_x_left) * input_pixel_stride);
       indirection_buffer[1] =
          (void*) ((uintptr_t) input + (input_y_bottom * input_width + input_x_left) * input_pixel_stride);
        packed_weights[0] = alpha_x;
        packed_weights[1] = alpha_y;
        indirection_buffer += 2;
        packed_weights += 2;
      }
    }
  } else {
    const float height_offset = 0.5f * height_scale - 0.5f;
    const float width_offset = 0.5f * width_scale - 0.5f;
    for (size_t output_y = 0; output_y < output_height; output_y++) {
      float input_y = (float) (int32_t) output_y * height_scale + height_offset;
      input_y = math_min_f32(math_max_f32(input_y, 0.0f), (float) input_y_max);
      const uint32_t input_y_top = (uint32_t) (int32_t) input_y;
      assert((int32_t) input_y_top >= 0);
      const uint32_t input_y_bottom = math_min_u32(input_y_top + 1, input_y_max);
      const float alpha_y = input_y - (float) input_y_top;
      for (size_t output_x = 0; output_x < output_width; output_x++) {
        float input_x = (float) (int32_t) output_x * width_scale + width_offset;
        input_x = math_min_f32(math_max_f32(input_x, 0.0f), (float) input_x_max);
        uint32_t input_x_left = (uint32_t) (int32_t) input_x;
        assert((int32_t) input_x_left >= 0);

        float alpha_x = input_x - (float) input_x_left;
        if (input_x_left == input_x_max) {
          // Ensure that there is a pixel to the right of the one pointed at,
          // as required by some CHW kernels.
          --input_x_left;
          alpha_x = 1.0f;
        }

        indirection_buffer[0] =
          (void*) ((uintptr_t) input + (input_y_top * input_width + input_x_left) * input_pixel_stride);
        indirection_buffer[1] =
          (void*) ((uintptr_t) input + (input_y_bottom * input_width + input_x_left) * input_pixel_stride);
        packed_weights[0] = alpha_x;
        packed_weights[1] = alpha_y;
        indirection_buffer += 2;
        packed_weights += 2;
      }
    }
  }
}

void xnn_indirection_init_unpool2d(
  const void** indirection_buffer,
  const void* output,
  const size_t output_pixel_stride,
  const size_t batch_size,
  const size_t input_height,
  const size_t input_width,
  const size_t output_height,
  const size_t output_width,
  const size_t kernel_height,
  const size_t kernel_width,
  const size_t output_padding_top,
  const size_t output_padding_left,
  size_t batch_start)
{
  if (indirection_buffer == NULL || batch_start >= batch_size ||
      input_height == 0 || input_width == 0 ||
      output_height == 0 || output_width == 0) {
    return;
  }
  for (size_t image = batch_start; image < batch_size; image++) {
    for (size_t input_y = 0; input_y < input_height; input_y++) {
      for (size_t pooling_y = 0; pooling_y < kernel_height; pooling_y++) {
        const size_t output_y = min(doz(input_y * kernel_height + pooling_y, output_padding_top), output_height - 1);
        for (size_t input_x = 0; input_x < input_width; input_x++) {
          for (size_t pooling_x = 0; pooling_x < kernel_width; pooling_x++) {
            const size_t output_x = min(doz(input_x * kernel_width + pooling_x, output_padding_left), output_width - 1);
            const size_t index = (((image * input_height + input_y) * input_width + input_x) * kernel_width + pooling_x) * kernel_height + pooling_y;
            indirection_buffer[index] =
              (const void*) ((uintptr_t) output + ((image * output_height + output_y) * output_width + output_x) * output_pixel_stride);
          }
        }
      }
    }
  }
}

void xnn_indirection_init_pavgpool2d_f16(
  size_t input_height,
  size_t input_width,
  size_t output_height,
  size_t output_width,
  size_t pooling_height,
  size_t pooling_width,
  size_t stride_height,
  size_t stride_width,
  size_t padding_top,
  size_t padding_left,
  float scale,
  void* pixelwise_buffer_ptr)
{
  xnn_float16* pixelwise_buffer = (xnn_float16*) pixelwise_buffer_ptr;
  if (pixelwise_buffer == NULL || output_height == 0 || output_width == 0) {
    return;
  }
  for (size_t output_y = 0; output_y < output_height; output_y++) {
    const size_t input_y_start = doz(output_y * stride_height, padding_top);
    const size_t input_y_end = min(
      doz(output_y * stride_height + pooling_height, padding_top),
      input_height);
    const uint32_t input_y_range = (uint32_t) (input_y_end - input_y_start);
    for (size_t output_x = 0; output_x < output_width; output_x++) {
      const size_t input_x_start = doz(output_x * stride_width, padding_left);
      const size_t input_x_end = min(
        doz(output_x * stride_width + pooling_width, padding_left),
        input_width);
      const uint32_t input_x_range = (uint32_t) (input_x_end - input_x_start);
      const uint32_t area = input_y_range * input_x_range;
      *pixelwise_buffer++ =
        area > 0 ? xnn_float16_from_float(scale / (float) area)
                 : xnn_float16_from_float(0.0f);
    }
  }
}

void xnn_indirection_init_pavgpool2d_f32(
  size_t input_height,
  size_t input_width,
  size_t output_height,
  size_t output_width,
  size_t pooling_height,
  size_t pooling_width,
  size_t stride_height,
  size_t stride_width,
  size_t padding_top,
  size_t padding_left,
  float scale,
  void* pixelwise_buffer_ptr)
{
  float* pixelwise_buffer = (float*) pixelwise_buffer_ptr;
  if (pixelwise_buffer == NULL || output_height == 0 || output_width == 0) {
    return;
  }
  for (size_t output_y = 0; output_y < output_height; output_y++) {
    const size_t input_y_start = doz(output_y * stride_height, padding_top);
    const size_t input_y_end = min(
      doz(output_y * stride_height + pooling_height, padding_top),
      input_height);
    const uint32_t input_y_range = (uint32_t) (input_y_end - input_y_start);
    for (size_t output_x = 0; output_x < output_width; output_x++) {
      const size_t input_x_start = doz(output_x * stride_width, padding_left);
      const size_t input_x_end = min(
        doz(output_x * stride_width + pooling_width, padding_left),
        input_width);
      const uint32_t input_x_range = (uint32_t) (input_x_end - input_x_start);
      const uint32_t area = input_y_range * input_x_range;
      *pixelwise_buffer++ = area > 0 ? scale / (float) area : 0.0f;
    }
  }
}
