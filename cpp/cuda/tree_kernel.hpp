#pragma once

#include <vector>

#include "lattice/batch.hpp"
#include "lattice/types.hpp"

namespace lattice {

/// Returns true when compiled with CUDA support and at least one CUDA device is detected.
bool cuda_available() noexcept;

/// Price an OptionBatch on the GPU using one CUDA thread block per option.
/// Throws std::runtime_error if built without CUDA support or if no CUDA device is available.
std::vector<double> price_batch_cuda(const OptionBatch& batch, const TreeConfig& config = {});

} // namespace lattice
