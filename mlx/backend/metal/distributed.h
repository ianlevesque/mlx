// Copyright © 2026 Apple Inc.

#pragma once

#include <functional>
#include <vector>

#include "mlx/array.h"
#include "mlx/stream.h"

namespace mlx::core::metal {

// Enqueue an RDMA operation on the dedicated high-priority worker thread,
// synchronizing with Metal stream `s` via MTL::SharedEvent tx/rx barriers
// without blocking eval_gpu().
void enqueue_rdma_op(
    Stream s,
    std::vector<array> keep_alive,
    std::function<void()> op);

} // namespace mlx::core::metal
