// Copyright © 2024 Apple Inc.

#include "mlx/backend/common/custom_kernel.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/metal/jit/includes.h"
#include "mlx/backend/metal/utils.h"
#include "mlx/fast_primitives.h"

#include <fmt/format.h>

namespace mlx::core::fast {

namespace {

struct TextureBindInfo {
  MTL::PixelFormat pixel_format{MTL::PixelFormatInvalid};
  size_t width{0};
  size_t height{0};
  size_t bytes_per_row{0};
};

MTL::PixelFormat get_texture_pixel_format(Dtype dt, int channels) {
  switch (dt) {
    case float16:
      return channels == 1 ? MTL::PixelFormatR16Float
                           : (channels == 2 ? MTL::PixelFormatRG16Float
                                            : MTL::PixelFormatRGBA16Float);
    case float32:
      return channels == 1 ? MTL::PixelFormatR32Float
                           : (channels == 2 ? MTL::PixelFormatRG32Float
                                            : MTL::PixelFormatRGBA32Float);
    case uint8:
      return channels == 1 ? MTL::PixelFormatR8Uint
                           : (channels == 2 ? MTL::PixelFormatRG8Uint
                                            : MTL::PixelFormatRGBA8Uint);
    case uint16:
      return channels == 1 ? MTL::PixelFormatR16Uint
                           : (channels == 2 ? MTL::PixelFormatRG16Uint
                                            : MTL::PixelFormatRGBA16Uint);
    case uint32:
      return channels == 1 ? MTL::PixelFormatR32Uint
                           : (channels == 2 ? MTL::PixelFormatRG32Uint
                                            : MTL::PixelFormatRGBA32Uint);
    case int8:
      return channels == 1 ? MTL::PixelFormatR8Sint
                           : (channels == 2 ? MTL::PixelFormatRG8Sint
                                            : MTL::PixelFormatRGBA8Sint);
    case int16:
      return channels == 1 ? MTL::PixelFormatR16Sint
                           : (channels == 2 ? MTL::PixelFormatRG16Sint
                                            : MTL::PixelFormatRGBA16Sint);
    case int32:
      return channels == 1 ? MTL::PixelFormatR32Sint
                           : (channels == 2 ? MTL::PixelFormatRG32Sint
                                            : MTL::PixelFormatRGBA32Sint);
    default:
      throw std::invalid_argument(
          "[CustomKernel::eval_gpu] Unsupported 2D texture dtype.");
  }
}

} // namespace

void CustomKernel::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  // silence some warnings
  (void)is_precompiled_;
  (void)shared_memory_;

  auto& s = stream();
  auto& d = metal::device(s.device);

  std::vector<array> copies;

  for (auto& out : outputs) {
    if (init_value_) {
      copies.emplace_back(init_value_.value(), out.dtype());
      fill_gpu(copies.back(), out, s);
    } else {
      out.set_data(allocator::malloc(out.nbytes()));
    }
  }

  std::vector<array> checked_inputs;
  checked_inputs.reserve(inputs.size());
  std::vector<TextureBindInfo> tex_infos(inputs.size());

  for (size_t i = 0; i < inputs.size(); ++i) {
    const array& x = inputs[i];
    bool is_tex = i < texture_inputs_.size() && texture_inputs_[i] != 0;
    if (!is_tex) {
      if (!ensure_row_contiguous_ || x.flags().row_contiguous) {
        checked_inputs.push_back(x);
      } else {
        copies.push_back(array(x.shape(), x.dtype(), nullptr, {}));
        copy_gpu(x, copies.back(), CopyType::General, s);
        checked_inputs.push_back(copies.back());
      }
      continue;
    }

    int channels = x.ndim() == 3 ? x.shape(2) : 1;
    if ((x.ndim() != 2 && !(x.ndim() == 3 && (channels == 2 || channels == 4))) ||
        x.shape(0) < 1 || x.shape(0) > 16384 || x.shape(1) < 1 ||
        x.shape(1) > 16384) {
      throw std::invalid_argument(
          "[CustomKernel::eval_gpu] Invalid 2D texture input shape.");
    }
    int height = x.shape(0);
    int width = x.shape(1);
    MTL::PixelFormat fmt = get_texture_pixel_format(x.dtype(), channels);
    size_t pixel_bytes = x.itemsize() * static_cast<size_t>(channels);
    size_t bytes_per_row = static_cast<size_t>(width) * pixel_bytes;

    size_t align = static_cast<size_t>(
        d.mtl_device()->minimumLinearTextureAlignmentForPixelFormat(fmt));
    if (align == 0) {
      align = 16;
    }
    size_t aligned_bpr = ((bytes_per_row + align - 1) / align) * align;

    if (x.flags().row_contiguous && aligned_bpr == bytes_per_row &&
        (static_cast<size_t>(x.offset()) % align == 0)) {
      checked_inputs.push_back(x);
    } else if (aligned_bpr == bytes_per_row) {
      copies.push_back(array(x.shape(), x.dtype(), nullptr, {}));
      copy_gpu(x, copies.back(), CopyType::General, s);
      checked_inputs.push_back(copies.back());
    } else {
      int padded_w = static_cast<int>(aligned_bpr / pixel_bytes);
      Shape padded_shape = channels == 1 ? Shape{height, padded_w}
                                         : Shape{height, padded_w, channels};
      copies.emplace_back(
          padded_shape, x.dtype(), nullptr, std::vector<array>{});
      copies.back().set_data(
          allocator::malloc(static_cast<size_t>(height) * aligned_bpr));
      Strides o_strides = channels == 1
          ? Strides{padded_w, 1}
          : Strides{padded_w * channels, channels, 1};
      copy_gpu_inplace(
          x,
          copies.back(),
          x.shape(),
          x.strides(),
          o_strides,
          0,
          0,
          CopyType::GeneralGeneral,
          s);
      checked_inputs.push_back(copies.back());
    }
    tex_infos[i] = TextureBindInfo{
        fmt,
        static_cast<size_t>(width),
        static_cast<size_t>(height),
        aligned_bpr};
  }

  std::string lib_name =
      fmt::format("{}_{:x}_{}", name_, source_hash_, compile_options_);
  auto lib = d.get_library(
      lib_name, compile_options_, [this] { return metal::utils() + source_; });
  auto kernel = d.get_kernel(name_, lib);
  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.set_compute_pipeline_state(kernel);
  int buf_index = 0;
  int tex_index = 0;
  for (size_t i = 0; i < checked_inputs.size(); i++) {
    const array& in = checked_inputs[i];
    const array& orig_in = inputs[i];
    auto& shape_info = shape_infos_[i];
    bool is_tex = i < texture_inputs_.size() && texture_inputs_[i] != 0;
    if (is_tex) {
      compute_encoder.set_input_texture(
          in,
          tex_index,
          tex_infos[i].pixel_format,
          tex_infos[i].width,
          tex_infos[i].height,
          tex_infos[i].bytes_per_row);
      tex_index++;
    } else {
      compute_encoder.set_input_array(in, buf_index);
      buf_index++;
    }
    if (orig_in.ndim() > 0) {
      int ndim = orig_in.ndim();
      if (std::get<0>(shape_info)) {
        compute_encoder.set_vector_bytes(orig_in.shape(), ndim, buf_index);
        buf_index++;
      }
      if (std::get<1>(shape_info)) {
        compute_encoder.set_vector_bytes(in.strides(), ndim, buf_index);
        buf_index++;
      }
      if (std::get<2>(shape_info)) {
        compute_encoder.set_bytes(ndim, buf_index);
        buf_index++;
      }
    }
  }
  for (auto& out : outputs) {
    compute_encoder.set_output_array(out, buf_index);
    buf_index++;
  }

  const auto [tx, ty, tz] = threadgroup_;
  auto tg_size = tx * ty * tz;
  auto max_tg_size = kernel->maxTotalThreadsPerThreadgroup();
  if (tg_size > max_tg_size) {
    std::ostringstream msg;
    msg << "Thread group size (" << tg_size << ") is greater than "
        << " the maximum allowed threads per threadgroup (" << max_tg_size
        << ").";
    throw std::invalid_argument(msg.str());
  }

  const auto [gx, gy, gz] = grid_;
  MTL::Size group_dims =
      MTL::Size(std::min(tx, gx), std::min(ty, gy), std::min(tz, gz));
  MTL::Size grid_dims = MTL::Size(gx, gy, gz);
  compute_encoder.dispatch_threads(grid_dims, group_dims);

  compute_encoder.add_temporaries(std::move(copies));
}

} // namespace mlx::core::fast
