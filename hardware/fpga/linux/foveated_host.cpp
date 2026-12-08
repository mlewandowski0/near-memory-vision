#include "foveated_host.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace cereals_fvt {
namespace {

constexpr int kHeads = 8;
constexpr int kQueries = 4;
constexpr int kDecoderLayers = 3;

struct Tensor {
  uint8_t type = 0;
  std::vector<uint32_t> dims;
  std::vector<uint8_t> bytes;

  size_t count() const {
    size_t result = 1;
    for (uint32_t dim : dims) result *= dim;
    return result;
  }
  const float *f32() const {
    if (type != 1) throw std::runtime_error("model tensor is not float32");
    return reinterpret_cast<const float *>(bytes.data());
  }
  const int16_t *i16() const {
    if (type != 2) throw std::runtime_error("model tensor is not int16");
    return reinterpret_cast<const int16_t *>(bytes.data());
  }
};

template <typename T>
void read_exact(std::ifstream &stream, T *value, size_t count = 1) {
  stream.read(reinterpret_cast<char *>(value), static_cast<std::streamsize>(sizeof(T) * count));
  if (!stream) throw std::runtime_error("truncated foveated model file");
}

std::array<int16_t, 16 * 16> make_token_map() {
  std::array<int16_t, 16 * 16> result{};
  result.fill(-1);
  int tid = 0;
  for (int row = 6; row < 10; ++row)
    for (int col = 6; col < 10; ++col) result[row * 16 + col] = static_cast<int16_t>(tid++);
  for (int block_row = 0; block_row < 4; ++block_row) {
    for (int block_col = 0; block_col < 4; ++block_col) {
      if (block_row >= 1 && block_row <= 2 && block_col >= 1 && block_col <= 2) continue;
      for (int dy = 0; dy < 2; ++dy)
        for (int dx = 0; dx < 2; ++dx)
          result[(4 + block_row * 2 + dy) * 16 + 4 + block_col * 2 + dx] =
              static_cast<int16_t>(tid);
      ++tid;
    }
  }
  for (int block_row = 0; block_row < 4; ++block_row) {
    for (int block_col = 0; block_col < 4; ++block_col) {
      if (block_row >= 1 && block_row <= 2 && block_col >= 1 && block_col <= 2) continue;
      for (int dy = 0; dy < 4; ++dy)
        for (int dx = 0; dx < 4; ++dx)
          result[(block_row * 4 + dy) * 16 + block_col * 4 + dx] = static_cast<int16_t>(tid);
      ++tid;
    }
  }
  if (tid != kTokens || std::find(result.begin(), result.end(), -1) != result.end())
    throw std::runtime_error("internal foveated token-map construction failed");
  return result;
}

int16_t clip_i16(int32_t value) {
  return static_cast<int16_t>(std::max(-32768, std::min(32767, value)));
}

int8_t clip_i8(int32_t value) {
  return static_cast<int8_t>(std::max(-128, std::min(127, value)));
}

int16_t div_round(int32_t numerator, int denominator) {
  const int half = denominator / 2;
  return clip_i16((numerator + (numerator >= 0 ? half : -half)) / denominator);
}

void linear(const float *input, int rows, int in_dim, const float *weight,
            const float *bias, int out_dim, std::vector<float> &output) {
  output.assign(static_cast<size_t>(rows) * out_dim, 0.0f);
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if(rows * out_dim >= 512)
#endif
  for (int row = 0; row < rows; ++row) {
    for (int out = 0; out < out_dim; ++out) {
      float acc = bias ? bias[out] : 0.0f;
      const float *w = weight + static_cast<size_t>(out) * in_dim;
      const float *x = input + static_cast<size_t>(row) * in_dim;
      for (int in = 0; in < in_dim; ++in) acc += x[in] * w[in];
      output[static_cast<size_t>(row) * out_dim + out] = acc;
    }
  }
}

void layer_norm(const std::vector<float> &input, int rows, int dim,
                const float *weight, const float *bias, std::vector<float> &output,
                float epsilon = 1e-5f) {
  output.resize(input.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(rows >= 4)
#endif
  for (int row = 0; row < rows; ++row) {
    const float *x = input.data() + static_cast<size_t>(row) * dim;
    float mean = 0.0f;
    for (int col = 0; col < dim; ++col) mean += x[col];
    mean /= static_cast<float>(dim);
    float variance = 0.0f;
    for (int col = 0; col < dim; ++col) {
      const float delta = x[col] - mean;
      variance += delta * delta;
    }
    variance /= static_cast<float>(dim);
    const float inv_std = 1.0f / std::sqrt(variance + epsilon);
    float *y = output.data() + static_cast<size_t>(row) * dim;
    for (int col = 0; col < dim; ++col)
      y[col] = (x[col] - mean) * inv_std * weight[col] + bias[col];
  }
}

float gelu(float value) {
  return 0.5f * value * (1.0f + std::erf(value * 0.7071067811865475244f));
}

void add_in_place(std::vector<float> &dest, const std::vector<float> &source) {
  if (dest.size() != source.size()) throw std::runtime_error("residual shape mismatch");
  for (size_t i = 0; i < dest.size(); ++i) dest[i] += source[i];
}

void attention_core(const std::vector<float> &q, const std::vector<float> &k,
                    const std::vector<float> &v, int q_rows, int context_rows,
                    int heads, int head_dim, std::vector<float> &output) {
  const int projected_dim = heads * head_dim;
  output.assign(static_cast<size_t>(q_rows) * projected_dim, 0.0f);
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
  for (int head = 0; head < heads; ++head) {
    for (int qr = 0; qr < q_rows; ++qr) {
      std::array<float, kTokens> scores{};
      float maximum = -std::numeric_limits<float>::infinity();
      for (int kr = 0; kr < context_rows; ++kr) {
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
          dot += q[static_cast<size_t>(qr) * projected_dim + head * head_dim + d] *
                 k[static_cast<size_t>(kr) * projected_dim + head * head_dim + d];
        }
        scores[kr] = dot * scale;
        maximum = std::max(maximum, scores[kr]);
      }
      float denominator = 0.0f;
      for (int kr = 0; kr < context_rows; ++kr) {
        scores[kr] = std::exp(scores[kr] - maximum);
        denominator += scores[kr];
      }
      for (int kr = 0; kr < context_rows; ++kr) {
        const float probability = scores[kr] / denominator;
        for (int d = 0; d < head_dim; ++d) {
          output[static_cast<size_t>(qr) * projected_dim + head * head_dim + d] +=
              probability * v[static_cast<size_t>(kr) * projected_dim + head * head_dim + d];
        }
      }
    }
  }
}

void resize_bilinear(const float *input, int in_h, int in_w, float *output,
                     int out_h, int out_w) {
  const float scale_y = static_cast<float>(in_h) / out_h;
  const float scale_x = static_cast<float>(in_w) / out_w;
  for (int oy = 0; oy < out_h; ++oy) {
    const float sy = std::max(0.0f, (oy + 0.5f) * scale_y - 0.5f);
    const int y0 = std::min(static_cast<int>(sy), in_h - 1);
    const int y1 = std::min(y0 + 1, in_h - 1);
    const float ly = sy - y0;
    for (int ox = 0; ox < out_w; ++ox) {
      const float sx = std::max(0.0f, (ox + 0.5f) * scale_x - 0.5f);
      const int x0 = std::min(static_cast<int>(sx), in_w - 1);
      const int x1 = std::min(x0 + 1, in_w - 1);
      const float lx = sx - x0;
      const float top = input[y0 * in_w + x0] * (1.0f - lx) + input[y0 * in_w + x1] * lx;
      const float bottom = input[y1 * in_w + x0] * (1.0f - lx) + input[y1 * in_w + x1] * lx;
      output[oy * out_w + ox] = top * (1.0f - ly) + bottom * ly;
    }
  }
}

std::string ppm_token(std::ifstream &stream) {
  std::string token;
  while (stream >> token) {
    if (!token.empty() && token[0] == '#') {
      stream.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
      continue;
    }
    return token;
  }
  throw std::runtime_error("truncated PPM header");
}

}  // namespace

struct Model::Impl {
  std::unordered_map<std::string, Tensor> tensors;
  std::array<int16_t, 16 * 16> token_map = make_token_map();

  explicit Impl(const std::string &path) {
#ifdef _OPENMP
    omp_set_dynamic(0);
    omp_set_num_threads(std::min(4, omp_get_num_procs()));
#endif
    std::ifstream stream(path, std::ios::binary);
    if (!stream) throw std::runtime_error("cannot open model: " + path);
    char magic[8];
    read_exact(stream, magic, 8);
    if (std::memcmp(magic, "CFVTM001", 8) != 0) throw std::runtime_error("wrong model magic");
    uint32_t tensor_count = 0;
    read_exact(stream, &tensor_count);
    for (uint32_t index = 0; index < tensor_count; ++index) {
      uint16_t name_size = 0;
      uint8_t type = 0, dimensions = 0;
      uint64_t declared_count = 0;
      read_exact(stream, &name_size);
      read_exact(stream, &type);
      read_exact(stream, &dimensions);
      read_exact(stream, &declared_count);
      std::string name(name_size, '\0');
      read_exact(stream, name.data(), name.size());
      Tensor tensor;
      tensor.type = type;
      tensor.dims.resize(dimensions);
      read_exact(stream, tensor.dims.data(), tensor.dims.size());
      if (tensor.count() != declared_count) throw std::runtime_error("bad tensor count: " + name);
      const size_t item_size = type == 1 ? sizeof(float) : type == 2 ? sizeof(int16_t) : 0;
      if (!item_size) throw std::runtime_error("bad tensor type: " + name);
      tensor.bytes.resize(tensor.count() * item_size);
      read_exact(stream, tensor.bytes.data(), tensor.bytes.size());
      tensors.emplace(std::move(name), std::move(tensor));
    }
  }

  const Tensor &tensor(const std::string &name, size_t count) const {
    auto found = tensors.find(name);
    if (found == tensors.end()) throw std::runtime_error("missing model tensor: " + name);
    if (found->second.count() != count) throw std::runtime_error("wrong model tensor shape: " + name);
    return found->second;
  }

  const float *f(const std::string &name, size_t count) const { return tensor(name, count).f32(); }
  const int16_t *i(const std::string &name, size_t count) const { return tensor(name, count).i16(); }

  void self_attention(std::vector<float> &query, int layer) const {
    const std::string base = "decoder.transformer.layers." + std::to_string(layer) + ".self_attn.";
    std::vector<float> qkv;
    linear(query.data(), kQueries, kModelDim, f(base + "in_proj_weight", 192 * 64),
           f(base + "in_proj_bias", 192), 192, qkv);
    std::vector<float> q(kQueries * 64), k(kQueries * 64), v(kQueries * 64);
    for (int row = 0; row < kQueries; ++row) {
      std::copy_n(qkv.data() + row * 192, 64, q.data() + row * 64);
      std::copy_n(qkv.data() + row * 192 + 64, 64, k.data() + row * 64);
      std::copy_n(qkv.data() + row * 192 + 128, 64, v.data() + row * 64);
    }
    std::vector<float> attended, projected;
    attention_core(q, k, v, kQueries, kQueries, kHeads, 8, attended);
    linear(attended.data(), kQueries, 64, f(base + "out_proj.weight", 64 * 64),
           f(base + "out_proj.bias", 64), 64, projected);
    query.swap(projected);
  }

  void cross_attention(const std::vector<float> &query, int query_rows,
                       const std::vector<float> &context, int context_rows,
                       const std::string &base, std::vector<float> &output) const {
    std::vector<float> q, kv;
    linear(query.data(), query_rows, 64, f(base + "q_proj.weight", 32 * 64),
           f(base + "q_proj.bias", 32), 32, q);
    linear(context.data(), context_rows, 64, f(base + "kv_proj.weight", 64 * 64),
           f(base + "kv_proj.bias", 64), 64, kv);
    std::vector<float> k(context_rows * 32), v(context_rows * 32);
    for (int row = 0; row < context_rows; ++row) {
      std::copy_n(kv.data() + row * 64, 32, k.data() + row * 32);
      std::copy_n(kv.data() + row * 64 + 32, 32, v.data() + row * 32);
    }
    std::vector<float> attended;
    attention_core(q, k, v, query_rows, context_rows, kHeads, 4, attended);
    linear(attended.data(), query_rows, 32, f(base + "out_proj.weight", 64 * 32),
           f(base + "out_proj.bias", 64), 64, output);
  }

  void mlp(std::vector<float> &value, int rows, const std::string &base) const {
    std::vector<float> hidden, output;
    linear(value.data(), rows, 64, f(base + "0.weight", 128 * 64),
           f(base + "0.bias", 128), 128, hidden);
    for (float &element : hidden) element = gelu(element);
    linear(hidden.data(), rows, 128, f(base + "2.weight", 64 * 128),
           f(base + "2.bias", 64), 64, output);
    value.swap(output);
  }
};

Model::Model(const std::string &path) : impl_(std::make_unique<Impl>(path)) {}
Model::~Model() = default;
Model::Model(Model &&) noexcept = default;
Model &Model::operator=(Model &&) noexcept = default;

void Model::tokenize(const Image &image, int8_t *tokens) const {
  if (image.width != kImageSize || image.height != kImageSize ||
      image.rgb.size() != static_cast<size_t>(kImageSize * kImageSize * 3))
    throw std::runtime_error("tokenizer requires a 48x48 RGB image");
  const int16_t *weight = impl_->i("tokenizer.weight", 64 * 3 * 3 * 3);
  const int16_t *bias = impl_->i("tokenizer.bias", 64);
  const int16_t *pos_enc = impl_->i("tokenizer.pos_enc", 40 * 64);
  std::array<int8_t, 16 * 16 * 64> features{};
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int out = 0; out < 64; ++out) {
    for (int gy = 0; gy < 16; ++gy) {
      for (int gx = 0; gx < 16; ++gx) {
        int16_t acc = bias[out];
        for (int in = 0; in < 3; ++in) {
          for (int ky = 0; ky < 3; ++ky) {
            for (int kx = 0; kx < 3; ++kx) {
              const uint8_t pixel = image.rgb[((gy * 3 + ky) * 48 + gx * 3 + kx) * 3 + in];
              const int16_t image_q = static_cast<int16_t>(std::lround(pixel * 64.0 / 255.0));
              const int16_t w = weight[((out * 3 + in) * 3 + ky) * 3 + kx];
              const int16_t part = div_round(static_cast<int32_t>(image_q) * w, 64);
              acc = clip_i16(static_cast<int32_t>(acc) + part);
            }
          }
        }
        features[(gy * 16 + gx) * 64 + out] = clip_i8(acc);
      }
    }
  }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int tid = 0; tid < 40; ++tid) {
    int count = 0;
    std::array<int16_t, 64> sums{};
    for (int cell = 0; cell < 256; ++cell) {
      if (impl_->token_map[cell] != tid) continue;
      ++count;
      for (int channel = 0; channel < 64; ++channel)
        sums[channel] = clip_i16(static_cast<int32_t>(sums[channel]) +
                                 features[cell * 64 + channel]);
    }
    for (int channel = 0; channel < 64; ++channel) {
      const int16_t pooled = div_round(sums[channel], count);
      tokens[tid * 64 + channel] =
          clip_i8(static_cast<int32_t>(pooled) + pos_enc[tid * 64 + channel]);
    }
  }
}

DecodeResult Model::decode(const int16_t *latent) const {
  std::vector<float> context(40 * 64), query(4 * 64);
  const float *decoder_pos = impl_->f("decoder.pos_enc", 40 * 64);
  for (int i = 0; i < 40 * 64; ++i) context[i] = latent[i] / 64.0f + decoder_pos[i];
  const float *iou_token = impl_->f("decoder.iou_token", 64);
  const float *mask_tokens = impl_->f("decoder.mask_tokens", 3 * 64);
  std::copy_n(iou_token, 64, query.data());
  std::copy_n(mask_tokens, 3 * 64, query.data() + 64);

  for (int layer = 0; layer < kDecoderLayers; ++layer) {
    const std::string prefix = "decoder.transformer.layers." + std::to_string(layer) + ".";
    std::vector<float> normalized, value, shortcut;
    shortcut = query;
    layer_norm(query, 4, 64, impl_->f(prefix + "norm1.weight", 64),
               impl_->f(prefix + "norm1.bias", 64), normalized);
    impl_->self_attention(normalized, layer);
    query = shortcut;
    add_in_place(query, normalized);

    shortcut = query;
    layer_norm(query, 4, 64, impl_->f(prefix + "norm2.weight", 64),
               impl_->f(prefix + "norm2.bias", 64), normalized);
    impl_->cross_attention(normalized, 4, context, 40,
                           prefix + "cross_attn_token_to_image.", value);
    query = shortcut;
    add_in_place(query, value);

    shortcut = query;
    layer_norm(query, 4, 64, impl_->f(prefix + "norm3.weight", 64),
               impl_->f(prefix + "norm3.bias", 64), normalized);
    impl_->mlp(normalized, 4, prefix + "mlp.");
    query = shortcut;
    add_in_place(query, normalized);

    shortcut = context;
    layer_norm(context, 40, 64, impl_->f(prefix + "norm4.weight", 64),
               impl_->f(prefix + "norm4.bias", 64), normalized);
    impl_->cross_attention(normalized, 40, query, 4,
                           prefix + "cross_attn_image_to_token.", value);
    context = shortcut;
    add_in_place(context, value);
  }

  std::vector<float> normalized, value;
  layer_norm(query, 4, 64, impl_->f("decoder.transformer.final_norm.weight", 64),
             impl_->f("decoder.transformer.final_norm.bias", 64), normalized);
  impl_->cross_attention(normalized, 4, context, 40,
                         "decoder.transformer.final_attn_token_to_image.", value);
  add_in_place(query, value);

  // ConvTranspose 64->32, 1x1 -> 2x2; then LayerNorm2d and GELU.
  const float *up1_w = impl_->f("decoder.output_upscaling.0.weight", 64 * 32 * 2 * 2);
  const float *up1_b = impl_->f("decoder.output_upscaling.0.bias", 32);
  const float *up1_ln_w = impl_->f("decoder.output_upscaling.1.weight", 32);
  const float *up1_ln_b = impl_->f("decoder.output_upscaling.1.bias", 32);
  std::vector<float> up1(40 * 2 * 2 * 32);
#ifdef _OPENMP
#pragma omp parallel for collapse(3) schedule(static)
#endif
  for (int token = 0; token < 40; ++token) {
    for (int y = 0; y < 2; ++y) for (int x = 0; x < 2; ++x) {
      for (int out = 0; out < 32; ++out) {
        float acc = up1_b[out];
        for (int in = 0; in < 64; ++in)
          acc += context[token * 64 + in] * up1_w[((in * 32 + out) * 2 + y) * 2 + x];
        up1[((token * 2 + y) * 2 + x) * 32 + out] = acc;
      }
      float mean = 0.0f;
      for (int out = 0; out < 32; ++out) mean += up1[((token * 2 + y) * 2 + x) * 32 + out];
      mean /= 32.0f;
      float variance = 0.0f;
      for (int out = 0; out < 32; ++out) {
        const float delta = up1[((token * 2 + y) * 2 + x) * 32 + out] - mean;
        variance += delta * delta;
      }
      const float inv_std = 1.0f / std::sqrt(variance / 32.0f + 1e-6f);
      for (int out = 0; out < 32; ++out) {
        float &element = up1[((token * 2 + y) * 2 + x) * 32 + out];
        element = gelu((element - mean) * inv_std * up1_ln_w[out] + up1_ln_b[out]);
      }
    }
  }

  // ConvTranspose 32->16, 2x2 -> 6x6; kernel=stride=3, so tiles do not overlap.
  const float *up2_w = impl_->f("decoder.output_upscaling.3.weight", 32 * 16 * 3 * 3);
  const float *up2_b = impl_->f("decoder.output_upscaling.3.bias", 16);
  std::vector<float> up2(40 * 6 * 6 * 16);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int token = 0; token < 40; ++token) {
    for (int y = 0; y < 6; ++y) for (int x = 0; x < 6; ++x)
      for (int out = 0; out < 16; ++out) up2[((token * 6 + y) * 6 + x) * 16 + out] = up2_b[out];
    for (int iy = 0; iy < 2; ++iy) for (int ix = 0; ix < 2; ++ix)
      for (int in = 0; in < 32; ++in) for (int out = 0; out < 16; ++out)
        for (int ky = 0; ky < 3; ++ky) for (int kx = 0; kx < 3; ++kx)
          up2[((token * 6 + iy * 3 + ky) * 6 + ix * 3 + kx) * 16 + out] +=
              up1[((token * 2 + iy) * 2 + ix) * 32 + in] *
              up2_w[((in * 16 + out) * 3 + ky) * 3 + kx];
  }
  for (float &element : up2) element = gelu(element);

  // First mask-token MLP (the model returns mask slot zero).
  std::vector<float> mask_state(64), next(64);
  std::copy_n(query.data() + 64, 64, mask_state.data());
  for (int layer = 0; layer < 2; ++layer) {
    const std::string base = "decoder.mask_heads.layers." + std::to_string(layer) + ".0.";
    const float *weight = impl_->f(base + "weight", 192 * 64);
    const float *bias = impl_->f(base + "bias", 192);
    for (int out = 0; out < 64; ++out) {
      float acc = bias[out];
      for (int in = 0; in < 64; ++in) acc += mask_state[in] * weight[out * 64 + in];
      next[out] = std::max(0.0f, acc);
    }
    mask_state.swap(next);
  }
  const float *mask_fc_w = impl_->f("decoder.mask_heads.fc.weight", 48 * 64);
  const float *mask_fc_b = impl_->f("decoder.mask_heads.fc.bias", 48);
  std::array<float, 16> mask_embedding{};
  for (int out = 0; out < 16; ++out) {
    float acc = mask_fc_b[out];
    for (int in = 0; in < 64; ++in) acc += mask_state[in] * mask_fc_w[out * 64 + in];
    mask_embedding[out] = acc;
  }

  std::array<float, 40 * 6 * 6> token_patches{};
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int token = 0; token < 40; ++token) for (int y = 0; y < 6; ++y)
    for (int x = 0; x < 6; ++x) {
      float acc = 0.0f;
      for (int channel = 0; channel < 16; ++channel)
        acc += mask_embedding[channel] * up2[((token * 6 + y) * 6 + x) * 16 + channel];
      token_patches[(token * 6 + y) * 6 + x] = acc;
    }

  std::array<float, 96 * 96> dense{};
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int token = 0; token < 40; ++token) {
    int min_row = 16, min_col = 16, max_row = -1, max_col = -1;
    for (int row = 0; row < 16; ++row) for (int col = 0; col < 16; ++col)
      if (impl_->token_map[row * 16 + col] == token) {
        min_row = std::min(min_row, row); min_col = std::min(min_col, col);
        max_row = std::max(max_row, row); max_col = std::max(max_col, col);
      }
    const int stride = max_row - min_row + 1;
    std::vector<float> resized(static_cast<size_t>(6 * stride) * 6 * stride);
    resize_bilinear(token_patches.data() + token * 36, 6, 6, resized.data(), 6 * stride, 6 * stride);
    for (int y = 0; y < 6 * stride; ++y)
      std::copy_n(resized.data() + y * 6 * stride, 6 * stride,
                  dense.data() + (min_row * 6 + y) * 96 + min_col * 6);
  }

  DecodeResult result;
  resize_bilinear(dense.data(), 96, 96, result.logits.data(), 48, 48);

  // IoU prediction head: two 64-wide ReLU layers and a 3-wide output.
  std::vector<float> iou_state(64), iou_next(64);
  std::copy_n(query.data(), 64, iou_state.data());
  for (int layer = 0; layer < 2; ++layer) {
    const std::string base = "decoder.iou_prediction_head.layers." + std::to_string(layer) + ".0.";
    const float *weight = impl_->f(base + "weight", 64 * 64);
    const float *bias = impl_->f(base + "bias", 64);
    for (int out = 0; out < 64; ++out) {
      float acc = bias[out];
      for (int in = 0; in < 64; ++in) acc += iou_state[in] * weight[out * 64 + in];
      iou_next[out] = std::max(0.0f, acc);
    }
    iou_state.swap(iou_next);
  }
  const float *iou_w = impl_->f("decoder.iou_prediction_head.fc.weight", 3 * 64);
  const float *iou_b = impl_->f("decoder.iou_prediction_head.fc.bias", 3);
  for (int out = 0; out < 3; ++out) {
    float acc = iou_b[out];
    for (int in = 0; in < 64; ++in) acc += iou_state[in] * iou_w[out * 64 + in];
    result.iou[out] = acc;
  }
  return result;
}

Image read_ppm(const std::string &path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) throw std::runtime_error("cannot open image: " + path);
  if (ppm_token(stream) != "P6") throw std::runtime_error("only binary P6 PPM is supported");
  Image result;
  result.width = std::stoi(ppm_token(stream));
  result.height = std::stoi(ppm_token(stream));
  if (std::stoi(ppm_token(stream)) != 255) throw std::runtime_error("PPM max value must be 255");
  stream.get();
  result.rgb.resize(static_cast<size_t>(result.width) * result.height * 3);
  read_exact(stream, result.rgb.data(), result.rgb.size());
  return result;
}

void write_pgm_mask(const std::string &path, const DecodeResult &decoded) {
  std::ofstream stream(path, std::ios::binary);
  if (!stream) throw std::runtime_error("cannot create mask: " + path);
  stream << "P5\n48 48\n255\n";
  for (float logit : decoded.logits) {
    const uint8_t value = logit > 0.0f ? 255 : 0;
    stream.write(reinterpret_cast<const char *>(&value), 1);
  }
}

void write_ppm_overlay(const std::string &path, const Image &image,
                       const DecodeResult &decoded) {
  std::ofstream stream(path, std::ios::binary);
  if (!stream) throw std::runtime_error("cannot create overlay: " + path);
  stream << "P6\n48 48\n255\n";
  for (int pixel = 0; pixel < 48 * 48; ++pixel) {
    uint8_t rgb[3] = {image.rgb[pixel * 3], image.rgb[pixel * 3 + 1], image.rgb[pixel * 3 + 2]};
    if (decoded.logits[pixel] > 0.0f) {
      rgb[0] = static_cast<uint8_t>(std::lround(0.45 * rgb[0] + 0.55 * 255.0));
      rgb[1] = static_cast<uint8_t>(std::lround(0.45 * rgb[1] + 0.55 * 64.0));
      rgb[2] = static_cast<uint8_t>(std::lround(0.45 * rgb[2] + 0.55 * 64.0));
    }
    stream.write(reinterpret_cast<const char *>(rgb), 3);
  }
}

}  // namespace cereals_fvt
