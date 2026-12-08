// A53 harness helpers that are not templates (see harness.hpp).
// sha256_hex uses the SHA-256 of the DIP C++ reference (software/dip/reference/reference.hpp, a dependency-free
// FIPS 180-4 implementation), so that the tree carries one SHA-256 implementation, not two.
#include "harness.hpp"
#include "dip/reference/reference.hpp"

namespace a53 {

std::string sha256_hex(const void *data, size_t size) {
    descriptor_in_pixel::ref::Sha256 h;
    h.update(static_cast<const uint8_t *>(data), size);
    return h.hex();
}

}  // namespace a53
