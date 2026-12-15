// Copyright © 2023-2026 Apple Inc.

#include "mlx/backend/metal/distributed.h"

#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#ifdef __APPLE__
#include <pthread/qos.h>
#endif

#include "mlx/allocator.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/event.h"
#include "mlx/backend/metal/utils.h"
#include "mlx/distributed/distributed_impl.h"
#include "mlx/distributed/ops.h"
#include "mlx/distributed/primitives.h"
#include "mlx/event.h"
#include "mlx/scheduler.h"

namespace mlx::core::metal {

namespace {

int64_t read_spin_us() {
  const char* env = std::getenv("MLX_JACCL_SPIN_US");
  if (!env || !*env) {
    return 25000;
  }
  char* end = nullptr;
  long long val = std::strtoll(env, &end, 10);
  if (end == env || val < 0) {
    return 25000;
  }
  return static_cast<int64_t>(val);
}

struct StreamEvents {
  Event tx;
  Event rx;
  std::shared_ptr<Error> rx_error;
  uint64_t seq = 0;

  explicit StreamEvents(Stream s)
      : tx(s), rx(s), rx_error(std::make_shared<Error>()) {}
};

struct RdmaJob {
  Event tx_event;
  MTL::SharedEvent* tx_mtl = nullptr;
  Event rx_event;
  std::shared_ptr<Error> rx_error;
  uint64_t seq = 0;
  std::vector<array> keep_alive;
  std::function<void()> op;
};

class RdmaCoordinator {
 public:
  static RdmaCoordinator& instance() {
    static RdmaCoordinator coord;
    return coord;
  }

  void enqueue(
      Stream s,
      std::vector<array> keep_alive,
      std::function<void()> op) {
    Event tx;
    MTL::SharedEvent* tx_mtl = nullptr;
    Event rx;
    std::shared_ptr<Error> rx_error;
    uint64_t seq = 0;

    {
      std::lock_guard<std::mutex> lk(mu_);
      auto& entry_ptr = streams_[s.index];
      if (!entry_ptr) {
        entry_ptr = std::make_unique<StreamEvents>(s);
      } else if (entry_ptr->rx.load_error() != nullptr) {
        // Recover cleanly on a subsequent graph by isolating the previous
        // poisoned Error/Event pair from new work.
        entry_ptr->rx = Event(s);
        entry_ptr->rx_error = std::make_shared<Error>();
        entry_ptr->seq = 0;
      }
      seq = ++entry_ptr->seq;
      tx = entry_ptr->tx;
      tx_mtl = tx.cast<EventImpl>().mtl_event();
      rx = entry_ptr->rx;
      rx_error = entry_ptr->rx_error;
    }

    // Signal tx after any prior GPU kernels on this stream complete, commit
    // immediately so the GPU can execute them right away, then enqueue a GPU
    // wait on rx for subsequent operations without blocking eval_gpu().
    auto& encoder = metal::get_command_encoder(s);
    encoder.signal_event(tx, seq);
    encoder.end_encoding();
    scheduler::notify_new_task(s);
    encoder.commit([s]() { scheduler::notify_task_completion(s); });

    {
      std::lock_guard<std::mutex> lk(mu_);
      queue_.push_back(RdmaJob{
          std::move(tx),
          tx_mtl,
          rx,
          std::move(rx_error),
          seq,
          std::move(keep_alive),
          std::move(op)});
    }
    cv_.notify_one();

    encoder.wait_event(std::move(rx), seq);
  }

 private:
  RdmaCoordinator() : spin_us_(read_spin_us()) {
    worker_ = std::thread([this]() { run(); });
  }

  ~RdmaCoordinator() {
    stop_.store(true, std::memory_order_release);
    cv_.notify_all();
    if (worker_.joinable()) {
      worker_.join();
    }
    auto pool = new_scoped_memory_pool();
    std::lock_guard<std::mutex> lk(mu_);
    queue_.clear();
    streams_.clear();
  }

  RdmaCoordinator(const RdmaCoordinator&) = delete;
  RdmaCoordinator& operator=(const RdmaCoordinator&) = delete;

  void run() {
#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    auto outer_pool = new_scoped_memory_pool();
    while (true) {
      RdmaJob job;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this]() {
          return stop_.load(std::memory_order_acquire) || !queue_.empty();
        });
        if (stop_.load(std::memory_order_acquire) && queue_.empty()) {
          return;
        }
        job = std::move(queue_.front());
        queue_.pop_front();
      }

      auto iter_pool = new_scoped_memory_pool();
      if (job.tx_mtl->signaledValue() < job.seq && spin_us_ > 0) {
        auto deadline = std::chrono::steady_clock::now() +
            std::chrono::microseconds(spin_us_);
        while (job.tx_mtl->signaledValue() < job.seq) {
          if (stop_.load(std::memory_order_acquire) ||
              std::chrono::steady_clock::now() >= deadline) {
            break;
          }
#if defined(__aarch64__)
          __builtin_arm_yield();
#endif
        }
      }
      while (!stop_.load(std::memory_order_acquire) &&
             job.tx_mtl->signaledValue() < job.seq) {
        job.tx_mtl->waitUntilSignaledValue(job.seq, 500);
      }

      if (stop_.load(std::memory_order_acquire)) {
        job.rx_error->set_message(std::make_shared<std::string>(
            "[jaccl] RDMA coordinator shut down cleanly."));
        job.rx_event.set_error(*job.rx_error);
      } else if (auto* tx_err = job.tx_event.load_error(); tx_err != nullptr) {
        job.rx_error->store_if_valid(tx_err);
        job.rx_event.set_error(*job.rx_error);
      } else {
        try {
          job.op();
        } catch (const std::exception& e) {
          job.rx_error->set_message(std::make_shared<std::string>(e.what()));
          job.rx_event.set_error(*job.rx_error);
        } catch (...) {
          job.rx_error->set_message(std::make_shared<std::string>(
              "[jaccl] Unknown RDMA exception on Metal stream."));
          job.rx_event.set_error(*job.rx_error);
        }
      }
      job.rx_event.cast<EventImpl>().signal(job.seq);
    }
  }

  int64_t spin_us_;
  std::atomic<bool> stop_{false};
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<RdmaJob> queue_;
  std::unordered_map<int, std::unique_ptr<StreamEvents>> streams_;
  std::thread worker_;
};

} // namespace

void enqueue_rdma_op(
    Stream s,
    std::vector<array> keep_alive,
    std::function<void()> op) {
  RdmaCoordinator::instance().enqueue(s, std::move(keep_alive), std::move(op));
}

} // namespace mlx::core::metal

namespace mlx::core::distributed {

void AllReduce::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  assert(inputs.size() == 1);
  assert(outputs.size() == 1);

  auto& s = stream();
  auto set_input_output = [&s](const array& in, array& out) -> array {
    if (!in.flags().row_contiguous) {
      copy_gpu(in, out, CopyType::General, s);
      return out;
    } else if (in.is_donatable()) {
      out.copy_shared_buffer(in);
      return in;
    } else {
      out.set_data(allocator::malloc(out.nbytes()));
      return in;
    }
  };

  auto input = set_input_output(inputs[0], outputs[0]);
  if (outputs[0].nbytes() == 0) {
    return;
  }

  switch (reduce_type_) {
    case Sum:
      distributed::detail::all_sum(group(), input, outputs[0], s);
      break;
    case Max:
      distributed::detail::all_max(group(), input, outputs[0], s);
      break;
    case Min:
      distributed::detail::all_min(group(), input, outputs[0], s);
      break;
    default:
      throw std::runtime_error(
          "Only all reduce sum, min and max are supported for now");
  }
}

void AllGather::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  assert(inputs.size() == 1);
  assert(outputs.size() == 1);

  auto& s = stream();
  array in = inputs[0].flags().row_contiguous
      ? inputs[0]
      : contiguous_copy_gpu(inputs[0], s);
  outputs[0].set_data(allocator::malloc(outputs[0].nbytes()));
  if (in.nbytes() == 0) {
    return;
  }
  distributed::detail::all_gather(group(), in, outputs[0], s);
}

void Send::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  assert(inputs.size() == 1);
  assert(outputs.size() == 1);

  auto& s = stream();
  array in = inputs[0].flags().row_contiguous
      ? inputs[0]
      : contiguous_copy_gpu(inputs[0], s);
  outputs[0].copy_shared_buffer(inputs[0]);
  if (in.nbytes() == 0) {
    return;
  }
  distributed::detail::send(group(), in, dst_, s);
}

void Recv::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  assert(inputs.size() == 0);
  assert(outputs.size() == 1);

  auto& s = stream();
  outputs[0].set_data(allocator::malloc(outputs[0].nbytes()));
  if (outputs[0].nbytes() == 0) {
    return;
  }
  distributed::detail::recv(group(), outputs[0], src_, s);
}

void ReduceScatter::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  assert(inputs.size() == 1);
  assert(outputs.size() == 1);

  auto& s = stream();
  array in = inputs[0].flags().row_contiguous
      ? inputs[0]
      : contiguous_copy_gpu(inputs[0], s);
  outputs[0].set_data(allocator::malloc(outputs[0].nbytes()));
  if (outputs[0].nbytes() == 0) {
    return;
  }

  switch (reduce_type_) {
    case Sum:
      distributed::detail::sum_scatter(group(), in, outputs[0], s);
      break;
    default:
      throw std::runtime_error("Only scatter sum is supported for now");
  }
}

} // namespace mlx::core::distributed
