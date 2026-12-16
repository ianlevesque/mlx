// Copyright © 2026 Apple Inc.

#include "jaccl/mesh.h"
#include "jaccl/reduction_ops.h"
#include "jaccl/types.h"

#include <algorithm>
#include <cstring>
#include <ranges>

namespace jaccl {

MeshGroup::MeshGroup(
    int rank,
    const std::vector<std::vector<std::string>>& device_names,
    SideChannel sc)
    : rank_(rank),
      size_(device_names[0].size()),
      n_wires_(device_names.size()),
      side_channel_(std::move(sc)),
      pool_(n_wires_ - 1) {
  if (size_ > MESH_MAX_PEERS) {
    std::ostringstream msg;
    msg << "[jaccl] The JACCL mesh supports up to " << MESH_MAX_PEERS
        << " peers but " << size_ << " were provided.";
    throw std::runtime_error(msg.str());
  }

  for (auto& names : device_names) {
    connections_.push_back(create_connections(names));
  }
  std::ranges::for_each(
      connections_ | std::views::join,
      [failure = std::make_shared<FailureState>()](Connection& c) {
        c.share_failure(failure);
      });

  // Initialize all the connections and allocate buffers
  initialize();

  // Make sure every node has reached here before continuing
  side_channel_.barrier();

  // Create the mesh implementation objects
  for (int w = 0; w < n_wires_; w++) {
    meshes_.emplace_back(
        rank_, size_, connections_[w], buffers_[w], scatter_buffers_[w]);
  }
}

MeshGroup::~MeshGroup() {
  for (auto& wire : connections_) {
    for (auto& conn : wire) {
      conn.destroy_queues();
    }
  }
}

void MeshGroup::initialize() {
  // Create the queue pairs
  for (auto& wire : connections_) {
    for (auto& conn : wire) {
      if (conn.ctx == nullptr) {
        continue;
      }
      conn.allocate_protection_domain();
      conn.create_completion_queue(MAX_SEND_WR + MAX_RECV_WR);
      conn.create_queue_pair();
    }
  }

  allocate_buffers();

  // First init all connections
  for (auto& wire : connections_) {
    for (int peer = 0; peer < size_; peer++) {
      if (peer == rank_) {
        continue;
      }
      wire[peer].queue_pair_init();
    }
  }

  // Gather the information to be exchanged, this also serves as a barrier
  // so that all peers have initialized their connections before attempting
  // to transition to RTS.
  std::vector<Destination> info;
  for (auto& wire : connections_) {
    for (auto& conn : wire) {
      info.emplace_back(conn.info());
    }
  }
  auto all_infos = side_channel_.all_gather(info);

  // Transition queue pairs to RTS
  for (int w = 0; w < n_wires_; w++) {
    for (int peer = 0; peer < size_; peer++) {
      if (peer == rank_) {
        continue;
      }
      auto peer_info = all_infos[peer][w * size_ + rank_];
      connections_[w][peer].queue_pair_rtr(peer_info);
      connections_[w][peer].queue_pair_rts();
    }
  }
}

void MeshGroup::allocate_buffers() {
  // Deregister any buffers and free the memory
  buffers_.clear();
  scatter_buffers_.clear();
  buffers_.resize(n_wires_);
  scatter_buffers_.resize(n_wires_);

  for (int w = 0; w < n_wires_; w++) {
    auto& conns = connections_[w];
    auto& buffers = buffers_[w];
    auto& scatter_buffers = scatter_buffers_[w];

    // Allocate the memory
    for (int k = 0; k < BUFFER_SIZES; k++) {
      for (int i = 0; i < NUM_BUFFERS; i++) {
        // Mesh buffers
        for (int j = 0; j < size_; j++) {
          buffers.emplace_back(FRAME_SIZE * (1 << k));
        }
        // Scatter buffers (size_ send slots followed by size_ recv slots)
        for (int j = 0; j < 2 * size_; j++) {
          scatter_buffers.emplace_back(FRAME_SIZE * (1 << k));
        }
      }
    }

    for (int k = 0; k < BUFFER_SIZES; k++) {
      for (int i = 0; i < NUM_BUFFERS; i++) {
        // Mesh buffers
        for (int j = 0; j < size_; j++) {
          if (j == rank_) {
            // This is our send buffer so register it with all pds so we can
            // send it to all connected devices.
            for (auto& conn : conns) {
              if (conn.ctx != nullptr) {
                buffers[k * NUM_BUFFERS * size_ + i * size_ + j]
                    .register_to_protection_domain(conn.protection_domain);
              }
            }
          } else {
            // This is the recv buffer from rank j so register it to rank j's
            // protection domain.
            buffers[k * NUM_BUFFERS * size_ + i * size_ + j]
                .register_to_protection_domain(conns[j].protection_domain);
          }
        }

        // Scatter buffers. Slot p (send to peer p) and slot size_ + p (recv
        // from peer p) are both registered to peer p's protection domain. The
        // slots for our own rank are unused but kept for uniform indexing.
        int scatter_base = k * NUM_BUFFERS * 2 * size_ + i * 2 * size_;
        for (int j = 0; j < size_; j++) {
          if (j == rank_) {
            continue;
          }
          scatter_buffers[scatter_base + j].register_to_protection_domain(
              conns[j].protection_domain);
          scatter_buffers[scatter_base + size_ + j]
              .register_to_protection_domain(conns[j].protection_domain);
        }
      }
    }
  }
}

void MeshGroup::all_sum(
    const void* input,
    void* output,
    size_t n_bytes,
    int dtype) {
  dispatch_all_types(dtype, [&](auto type_tag) {
    using T = JACCL_GET_TYPE(type_tag);
    all_reduce<T>(input, output, n_bytes, SumOp<T>{});
  });
}

void MeshGroup::all_max(
    const void* input,
    void* output,
    size_t n_bytes,
    int dtype) {
  dispatch_all_types(dtype, [&](auto type_tag) {
    using T = JACCL_GET_TYPE(type_tag);
    all_reduce<T>(input, output, n_bytes, MaxOp<T>{});
  });
}

void MeshGroup::all_min(
    const void* input,
    void* output,
    size_t n_bytes,
    int dtype) {
  dispatch_all_types(dtype, [&](auto type_tag) {
    using T = JACCL_GET_TYPE(type_tag);
    all_reduce<T>(input, output, n_bytes, MinOp<T>{});
  });
}

void MeshGroup::all_gather(const void* input, void* output, size_t n_bytes) {
  auto in_ptr = static_cast<const char*>(input);
  auto out_ptr = static_cast<char*>(output);
  int64_t total_b = static_cast<int64_t>(n_bytes);
  if (size_ == 2 && n_wires_ >= 2 && n_wires_ <= MESH_2RANK_MAX_FAST_WIRES &&
      n_bytes >= MESH_2RANK_DUAL_WIRE_MIN_BYTES && total_b >= n_wires_) {
    int64_t per_wire = (total_b + n_wires_ - 1) / n_wires_;
    int64_t off[MESH_2RANK_MAX_FAST_WIRES];
    int64_t cnt[MESH_2RANK_MAX_FAST_WIRES];
    int active_wires = 0;
    bool ok = true;
    for (int w = 0; w < n_wires_; w++) {
      int64_t o = std::min(total_b, w * per_wire);
      int64_t c = std::min(per_wire, total_b - o);
      if (c <= 0) {
        break;
      }
      if (!meshes_[w].can_single_chunk_2rank(static_cast<size_t>(c))) {
        ok = false;
        break;
      }
      off[active_wires] = o;
      cnt[active_wires] = c;
      active_wires++;
    }
    if (ok && active_wires >= 2) {
      MeshImpl::Pending2RankSlice st[MESH_2RANK_MAX_FAST_WIRES];
      bool done[MESH_2RANK_MAX_FAST_WIRES] = {false};
      for (int w = 0; w < active_wires; w++) {
        st[w] = meshes_[w].prepare_recv_2rank(static_cast<size_t>(cnt[w]));
      }
      for (int w = 0; w < active_wires; w++) {
        meshes_[w].stage_and_send_2rank(st[w], in_ptr + off[w]);
      }
      char* our_out = out_ptr + static_cast<size_t>(rank_) * n_bytes;
      if (in_ptr != our_out) {
        std::memmove(our_out, in_ptr, n_bytes);
      }
      char* peer_out = out_ptr + static_cast<size_t>(1 - rank_) * n_bytes;
      int remaining = active_wires;
      while (remaining > 0) {
        for (int w = 0; w < active_wires; w++) {
          if (!done[w] && meshes_[w].poll_recv_ready_2rank(st[w])) {
            std::memcpy(
                peer_out + off[w],
                meshes_[w].recv_data_2rank(st[w]),
                static_cast<size_t>(cnt[w]));
            done[w] = true;
            remaining--;
          }
        }
      }
      for (int w = 0; w < active_wires; w++) {
        meshes_[w].drain_2rank(st[w]);
      }
      return;
    }
  }
  split_wires(n_bytes, n_bytes, [&](int w, int64_t offset, int64_t n) {
    meshes_[w].all_gather(in_ptr + offset, out_ptr + offset, n, n_bytes);
  });
}

void MeshGroup::sum_scatter(
    const void* input,
    void* output,
    size_t n_bytes,
    int dtype) {
  dispatch_all_types(dtype, [&](auto type_tag) {
    using T = JACCL_GET_TYPE(type_tag);
    reduce_scatter<T>(input, output, n_bytes, SumOp<T>{});
  });
}

void MeshGroup::send(const void* input, size_t n_bytes, int dst) {
  auto in_ptr = static_cast<const char*>(input);
  split_wires(n_bytes, n_bytes, [&](int w, int64_t offset, int64_t n) {
    meshes_[w].send(in_ptr + offset, n, dst);
  });
}

void MeshGroup::recv(void* output, size_t n_bytes, int src) {
  auto out_ptr = static_cast<char*>(output);
  split_wires(n_bytes, n_bytes, [&](int w, int64_t offset, int64_t n) {
    meshes_[w].recv(out_ptr + offset, n, src);
  });
}

void MeshGroup::barrier() {
  uint8_t b = 0;
  all_sum(&b, &b, sizeof(b), Dtype::UInt8);
}

template <typename Fn>
void MeshGroup::split_wires(size_t n_bytes, int64_t total, Fn&& fn) {
  int n_wires = n_bytes >= MESH_MULTI_WIRE_MIN_BYTES ? n_wires_ : 1;
  int64_t per_wire = (total + n_wires - 1) / n_wires;
  dispatch_wires(&pool_, n_wires, [&](int w) {
    int64_t offset = std::min(total, w * per_wire);
    fn(w, offset, std::min(per_wire, total - offset));
  });
}

template <typename T, typename ReduceOp>
void MeshGroup::all_reduce(
    const void* input,
    void* output,
    size_t n_bytes,
    ReduceOp reduce_op) {
  auto in_ptr = static_cast<const T*>(input);
  auto out_ptr = static_cast<T*>(output);
  int64_t count = n_bytes / sizeof(T);
  if (size_ == 2 && n_wires_ >= 2 && n_wires_ <= MESH_2RANK_MAX_FAST_WIRES &&
      n_bytes >= MESH_2RANK_DUAL_WIRE_MIN_BYTES && count >= n_wires_) {
    int64_t per_wire = (count + n_wires_ - 1) / n_wires_;
    int64_t off[MESH_2RANK_MAX_FAST_WIRES];
    int64_t cnt[MESH_2RANK_MAX_FAST_WIRES];
    int active_wires = 0;
    bool ok = true;
    for (int w = 0; w < n_wires_; w++) {
      int64_t o = std::min(count, w * per_wire);
      int64_t c = std::min(per_wire, count - o);
      if (c <= 0) {
        break;
      }
      if (!meshes_[w].can_single_chunk_2rank(
              static_cast<size_t>(c) * sizeof(T))) {
        ok = false;
        break;
      }
      off[active_wires] = o;
      cnt[active_wires] = c;
      active_wires++;
    }
    if (ok && active_wires >= 2) {
      MeshImpl::Pending2RankSlice st[MESH_2RANK_MAX_FAST_WIRES];
      bool done[MESH_2RANK_MAX_FAST_WIRES] = {false};
      for (int w = 0; w < active_wires; w++) {
        st[w] = meshes_[w].prepare_recv_2rank(
            static_cast<size_t>(cnt[w]) * sizeof(T));
      }
      for (int w = 0; w < active_wires; w++) {
        meshes_[w].stage_and_send_2rank(
            st[w], reinterpret_cast<const char*>(in_ptr + off[w]));
      }
      int remaining = active_wires;
      while (remaining > 0) {
        for (int w = 0; w < active_wires; w++) {
          if (!done[w] && meshes_[w].poll_recv_ready_2rank(st[w])) {
            meshes_[w].reduce_2rank(
                st[w],
                out_ptr + off[w],
                static_cast<size_t>(cnt[w]),
                reduce_op);
            done[w] = true;
            remaining--;
          }
        }
      }
      for (int w = 0; w < active_wires; w++) {
        meshes_[w].drain_2rank(st[w]);
      }
      return;
    }
  }
  split_wires(n_bytes, count, [&](int w, int64_t offset, int64_t n) {
    if (size_ > 2 && n * sizeof(T) > 32 * 1024) {
      // Large messages are bandwidth bound so use the reduce scatter + all
      // gather path which moves size_x less data per link than the fully
      // connected all_reduce.
      meshes_[w].all_reduce_scatter_gather(
          in_ptr + offset, out_ptr + offset, n, reduce_op);
    } else {
      // Small messages are latency bound so use the single phase fully
      // connected all_reduce cause it is a bit better.
      meshes_[w].all_reduce(in_ptr + offset, out_ptr + offset, n, reduce_op);
    }
  });
}

template <typename T, typename ReduceOp>
void MeshGroup::reduce_scatter(
    const void* input,
    void* output,
    size_t n_bytes,
    ReduceOp reduce_op) {
  // n_bytes is the size of the output (one chunk). The input holds size_ such
  // chunks laid out contiguously.
  auto in_ptr = static_cast<const T*>(input);
  auto out_ptr = static_cast<T*>(output);
  int64_t count = n_bytes / sizeof(T);
  split_wires(n_bytes, count, [&](int w, int64_t offset, int64_t n) {
    meshes_[w].sum_scatter(
        in_ptr + offset, out_ptr + offset, n, count, reduce_op);
  });
}

} // namespace jaccl
