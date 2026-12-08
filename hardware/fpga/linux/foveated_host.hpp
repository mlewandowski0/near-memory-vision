#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cereals_fvt {

constexpr int kImageSize = 48;
constexpr int kTokens = 40;
constexpr int kModelDim = 64;

struct Image {
  int width = 0;
  int height = 0;
  std::vector<uint8_t> rgb;
};

struct DecodeResult {
  std::array<float, kImageSize * kImageSize> logits{};
  std::array<float, 3> iou{};
};

class Model {
 public:
  explicit Model(const std::string &path);
  ~Model();
  Model(Model &&) noexcept;
  Model &operator=(Model &&) noexcept;
  Model(const Model &) = delete;
  Model &operator=(const Model &) = delete;

  void tokenize(const Image &image, int8_t *tokens) const;
  DecodeResult decode(const int16_t *latent) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

Image read_ppm(const std::string &path);
void write_pgm_mask(const std::string &path, const DecodeResult &decoded);
void write_ppm_overlay(const std::string &path, const Image &image,
                       const DecodeResult &decoded);

}  // namespace cereals_fvt
