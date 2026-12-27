#include "../cuda/tree_kernel.hpp"

#include <stdexcept>

namespace lattice {

bool cuda_available() noexcept {
    return false;
}

std::vector<double> price_batch_cuda(const OptionBatch& /*batch*/, const TreeConfig& /*config*/) {
    throw std::runtime_error(
        "lattice was built without CUDA support (install CUDA Toolkit / nvcc and rebuild with "
        "-DLNG_ENABLE_CUDA=ON)");
}

} // namespace lattice
