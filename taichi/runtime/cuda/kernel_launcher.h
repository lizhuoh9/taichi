// Changed in the fork lizhuoh9/taichi on 2026-12-07 (see FORK.md): a kernel
// that takes only values and returns nothing keeps its argument buffer on the
// device and the functions of its tasks between launches.
#pragma once

#include <deque>
#include <mutex>

#include "taichi/codegen/llvm/compiled_kernel_data.h"
#include "taichi/runtime/llvm/kernel_launcher.h"

namespace taichi::lang {
namespace cuda {

class KernelLauncher : public LLVM::KernelLauncher {
  using Base = LLVM::KernelLauncher;

  struct Context {
    JITModule *jit_module{nullptr};
    std::vector<std::pair<std::vector<int>, Callable::Parameter>> parameters;
    std::vector<OffloadedTask> offloaded_tasks;

    // Whether every parameter is passed by value (no array, no argument pack),
    // and the size of the arguments that the kernel was compiled for.
    bool only_value_parameters{false};
    std::size_t args_size{0};
    // The argument buffer on the device that is kept between launches, and the
    // arguments that the last copy put there (empty: none).
    char *kept_arg_buffer{nullptr};
    std::vector<char> kept_args;
    // The functions of `offloaded_tasks` in the kernel's module (empty: not
    // looked up yet).
    std::vector<void *> task_functions;
  };

 public:
  using Base::Base;

  ~KernelLauncher() override;

  void launch_llvm_kernel(Handle handle, LaunchContextBuilder &ctx) override;
  Handle register_llvm_kernel(
      const LLVM::CompiledKernelData &compiled) override;

 private:
  static bool read_launch_fastpath();

  bool on_cuda_device(void *ptr);
  bool can_keep_arg_buffer(const Context &launcher_ctx,
                           const LaunchContextBuilder &ctx) const;
  char *update_kept_arg_buffer(Context &launcher_ctx,
                               LaunchContextBuilder &ctx);
  void look_up_task_functions(Context &launcher_ctx);
  void launch_with_kept_arg_buffer(Context &launcher_ctx,
                                   LaunchContextBuilder &ctx);

  // A deque, which does not move a context that a launch refers to when it
  // grows. As in Taichi 1.7.4, a launch must not start while another thread
  // registers a kernel.
  std::deque<Context> contexts_;
  // Held from the copy into a kept buffer to the last launch that reads it.
  std::mutex kept_arg_buffers_lock_;
  // Off: every launch takes the general path.
  const bool keep_arg_buffers_{read_launch_fastpath()};
};

}  // namespace cuda
}  // namespace taichi::lang
