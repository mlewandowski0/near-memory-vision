#include "foveated_host.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

template <typename T>
std::vector<T> read_values(const std::string &path, size_t count) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) throw std::runtime_error("cannot open reference: " + path);
  std::vector<T> values(count);
  stream.read(reinterpret_cast<char *>(values.data()), static_cast<std::streamsize>(count * sizeof(T)));
  if (!stream || stream.peek() != std::ifstream::traits_type::eof())
    throw std::runtime_error("wrong reference size: " + path);
  return values;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc != 7) {
    std::cerr << "usage: foveated_host_test MODEL INPUT.ppm TOKENS.i16 LATENT.i16 LOGITS.f32 IOU.f32\n";
    return 2;
  }
  try {
    cereals_fvt::Model model(argv[1]);
    const cereals_fvt::Image image = cereals_fvt::read_ppm(argv[2]);
    const auto expected_tokens = read_values<int16_t>(argv[3], 40 * 64);
    const auto latent = read_values<int16_t>(argv[4], 40 * 64);
    const auto expected_logits = read_values<float>(argv[5], 48 * 48);
    const auto expected_iou = read_values<float>(argv[6], 3);

    std::vector<int8_t> tokens(40 * 64);
    model.tokenize(image, tokens.data());
    size_t token_mismatches = 0;
    for (size_t i = 0; i < tokens.size(); ++i)
      token_mismatches += static_cast<int16_t>(tokens[i]) != expected_tokens[i];

    const cereals_fvt::DecodeResult decoded = model.decode(latent.data());
    float maximum_logit_error = 0.0f;
    size_t mask_mismatches = 0;
    for (size_t i = 0; i < decoded.logits.size(); ++i) {
      maximum_logit_error = std::max(maximum_logit_error,
                                     std::abs(decoded.logits[i] - expected_logits[i]));
      mask_mismatches += (decoded.logits[i] > 0.0f) != (expected_logits[i] > 0.0f);
    }
    float maximum_iou_error = 0.0f;
    for (size_t i = 0; i < decoded.iou.size(); ++i)
      maximum_iou_error = std::max(maximum_iou_error, std::abs(decoded.iou[i] - expected_iou[i]));

    constexpr int runs = 100;
    const auto token_start = std::chrono::steady_clock::now();
    for (int run = 0; run < runs; ++run) model.tokenize(image, tokens.data());
    const auto token_end = std::chrono::steady_clock::now();
    const auto decoder_start = std::chrono::steady_clock::now();
    for (int run = 0; run < runs; ++run) (void)model.decode(latent.data());
    const auto decoder_end = std::chrono::steady_clock::now();
    const double token_ms = std::chrono::duration<double, std::milli>(token_end - token_start).count() / runs;
    const double decoder_ms = std::chrono::duration<double, std::milli>(decoder_end - decoder_start).count() / runs;

    std::cout << "token mismatches: " << token_mismatches << "/" << tokens.size() << '\n'
              << "decoder max |logit error|: " << maximum_logit_error << '\n'
              << "decoder mask mismatches: " << mask_mismatches << "/" << decoded.logits.size() << '\n'
              << "decoder max |IoU error|: " << maximum_iou_error << '\n'
              << "native tokenizer: " << token_ms << " ms\n"
              << "native decoder: " << decoder_ms << " ms\n";
    return token_mismatches == 0 && mask_mismatches == 0 && maximum_logit_error < 1e-4f &&
                   maximum_iou_error < 1e-5f
               ? 0
               : 1;
  } catch (const std::exception &error) {
    std::cerr << "ERROR: " << error.what() << '\n';
    return 2;
  }
}
