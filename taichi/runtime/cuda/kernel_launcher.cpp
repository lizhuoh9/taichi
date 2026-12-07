// Changed in the fork lizhuoh9/taichi on 2026-12-07 (see FORK.md): a kernel
// that takes only values and returns nothing keeps its argument buffer on the
// device and the functions of its tasks between launches.
#include "taichi/runtime/cuda/kernel_launcher.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>

#include "taichi/rhi/cuda/cuda_context.h"

namespace taichi::lang {
namespace cuda {

bool KernelLauncher::on_cuda_device(void *ptr) {
  unsigned int attr_val = 0;
  uint32_t ret_code = CUDADriver::get_instance().mem_get_attribute.call(
      &attr_val, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, (void *)ptr);

  return ret_code == CUDA_SUCCESS && attr_val == CU_MEMORYTYPE_DEVICE;
}

// The switch of the Python launch fast paths (python/taichi/_fork.py), with the
// same values: unset or 1 is on, 0 is off.
bool KernelLauncher::read_launch_fastpath() {
  const char *variable = std::getenv("TI_LAUNCH_FASTPATH");
  const std::string value = variable == nullptr ? "1" : variable;
  TI_ERROR_IF(value != "0" && value != "1",
              "TI_LAUNCH_FASTPATH must be 1 (on, as when it is unset) or 0 "
              "(off); got '{}'",
              value);
  return value == "1";
}

KernelLauncher::~KernelLauncher() {
  // A destructor must not throw, and at process exit the driver may already be
  // shut down, so the errors of these calls are ignored.
  auto &driver = CUDADriver::get_instance();
  auto &cuda_context = CUDAContext::get_instance();
  bool freed = false;
  for (const auto &launcher_ctx : contexts_) {
    if (launcher_ctx.kept_arg_buffer == nullptr) {
      continue;
    }
    driver.context_set_current.call(cuda_context.get_context());
    if (cuda_context.supports_mem_pool()) {
      driver.mem_free_async_impl.call(launcher_ctx.kept_arg_buffer, nullptr);
    } else {
      driver.mem_free.call(launcher_ctx.kept_arg_buffer);
    }
    freed = true;
  }
  if (freed) {
    // The driver's memory pool gives memory back when the stream is waited for,
    // and the program's own last wait came before these frees.
    driver.stream_synchronize.call(nullptr);
  }
}

// The argument buffer of a kernel that takes only values is complete when the
// launch starts, and a kernel that returns nothing needs no result buffer. A
// launch on a stream that the application set takes the general path: copies go
// to the null stream, which need not be in order with that stream.
bool KernelLauncher::can_keep_arg_buffer(
    const Context &launcher_ctx,
    const LaunchContextBuilder &ctx) const {
  return keep_arg_buffers_ && launcher_ctx.only_value_parameters &&
         ctx.arg_buffer_size == launcher_ctx.args_size &&
         ctx.result_buffer_size == 0 &&
         CUDAContext::get_instance().get_stream() == nullptr;
}

// Returns the kernel's kept buffer with the arguments of this launch in it: the
// bytes that the general path copies at every launch are copied only when the
// buffer holds others.
//
// Earlier launches of the kernel may not have run yet. They still read their
// own arguments: the copy is in the same stream as the launches (the null
// stream), so it runs after the earlier ones and before this one. A compiled
// kernel never writes its arguments, so the buffer holds what the last copy put
// there. The driver has read the source, which is pageable memory, when the
// call returns.
char *KernelLauncher::update_kept_arg_buffer(Context &launcher_ctx,
                                             LaunchContextBuilder &ctx) {
  char *args = ctx.get_context().arg_buffer;
  const auto size = launcher_ctx.args_size;
  auto &kept_args = launcher_ctx.kept_args;
  if (kept_args.size() == size &&
      std::memcmp(kept_args.data(), args, size) == 0) {
    return launcher_ctx.kept_arg_buffer;
  }
  auto &driver = CUDADriver::get_instance();
  if (launcher_ctx.kept_arg_buffer == nullptr) {
    void *buffer{nullptr};
    driver.malloc_async(&buffer, size, nullptr);
    launcher_ctx.kept_arg_buffer = (char *)buffer;
  }
  kept_args.clear();  // What the buffer holds is unknown if the copy fails.
  driver.memcpy_host_to_device_async(launcher_ctx.kept_arg_buffer, args, size,
                                     nullptr);
  kept_args.assign(args, args + size);
  return launcher_ctx.kept_arg_buffer;
}

// A function keeps its handle as long as its module is loaded, and modules are
// never unloaded.
void KernelLauncher::look_up_task_functions(Context &launcher_ctx) {
  std::vector<void *> functions;
  for (const auto &task : launcher_ctx.offloaded_tasks) {
    functions.push_back(launcher_ctx.jit_module->lookup_function(task.name));
  }
  launcher_ctx.task_functions = std::move(functions);
}

void KernelLauncher::launch_with_kept_arg_buffer(Context &launcher_ctx,
                                                 LaunchContextBuilder &ctx) {
  auto &cuda_context = CUDAContext::get_instance();
  cuda_context.make_current();
  auto context = ctx.get_context();
  context.runtime = get_runtime_executor()->get_llvm_runtime();

  std::lock_guard<std::mutex> _(kept_arg_buffers_lock_);
  if (ctx.arg_buffer_size > 0) {
    context.arg_buffer = update_kept_arg_buffer(launcher_ctx, ctx);
  }
  const auto &tasks = launcher_ctx.offloaded_tasks;
  if (launcher_ctx.task_functions.size() != tasks.size()) {
    look_up_task_functions(launcher_ctx);
  }
  // Taichi formats the text of a trace message before it looks at the level.
  const bool trace = Logger::get_instance().is_level_effective("trace");
  for (std::size_t i = 0; i < tasks.size(); i++) {
    const auto &task = tasks[i];
    TI_TRACE_IF(trace, "Launching kernel {}<<<{}, {}>>>", task.name,
                task.grid_dim, task.block_dim);
    cuda_context.launch(launcher_ctx.task_functions[i], task.name, {&context},
                        {}, task.grid_dim, task.block_dim,
                        /*dynamic_shared_mem_bytes=*/0);
  }
}

void KernelLauncher::launch_llvm_kernel(Handle handle,
                                        LaunchContextBuilder &ctx) {
  TI_ASSERT(handle.get_launch_id() < contexts_.size());
  if (can_keep_arg_buffer(contexts_[handle.get_launch_id()], ctx)) {
    launch_with_kept_arg_buffer(contexts_[handle.get_launch_id()], ctx);
    return;
  }
  auto launcher_ctx = contexts_[handle.get_launch_id()];
  auto *executor = get_runtime_executor();
  auto *cuda_module = launcher_ctx.jit_module;
  const auto &parameters = launcher_ctx.parameters;
  const auto &offloaded_tasks = launcher_ctx.offloaded_tasks;

  CUDAContext::get_instance().make_current();

  // |transfers| is only used for external arrays whose data is originally on
  // host. They are first transferred onto device and that device pointer is
  // stored in |device_ptrs| below. |transfers| saves its original pointer so
  // that we can copy the data back once kernel finishes. as well as the
  // temporary device allocations, which can be freed after kernel finishes. Key
  // is [arg_id, ptr_pos], where ptr_pos is TypeFactory::DATA_PTR_POS_IN_NDARRAY
  // for data_ptr and TypeFactory::GRAD_PTR_POS_IN_NDARRAY for grad_ptr. Value
  // is [host_ptr, temporary_device_alloc]. Invariant: temp_devallocs.size() !=
  // 0 <==> transfer happened.
  std::unordered_map<std::vector<int>, std::pair<void *, DeviceAllocation>,
                     hashing::Hasher<std::vector<int>>>
      transfers;

  // |device_ptrs| stores pointers on device for all arrays args, including
  // external arrays and ndarrays, no matter whether the data is originally on
  // device or host.
  // This is the source of truth for us to look for device pointers used in CUDA
  // kernels.
  std::unordered_map<std::vector<int>, void *,
                     hashing::Hasher<std::vector<int>>>
      device_ptrs;

  char *device_result_buffer{nullptr};
  CUDADriver::get_instance().malloc_async(
      (void **)&device_result_buffer,
      std::max(ctx.result_buffer_size, sizeof(uint64)), nullptr);
  ctx.get_context().runtime = executor->get_llvm_runtime();

  for (int i = 0; i < (int)parameters.size(); i++) {
    const auto &kv = parameters[i];
    const auto &key = kv.first;
    const auto &parameter = kv.second;
    if (parameter.is_array) {
      const auto arr_sz = ctx.array_runtime_sizes[key];
      // Note: both numpy and PyTorch support arrays/tensors with zeros
      // in shapes, e.g., shape=(0) or shape=(100, 0, 200). This makes
      // `arr_sz` zero.
      if (arr_sz == 0) {
        continue;
      }

      std::vector<int> data_ptr_idx = key;
      data_ptr_idx.push_back(TypeFactory::DATA_PTR_POS_IN_NDARRAY);
      auto data_ptr = ctx.array_ptrs[data_ptr_idx];
      std::vector<int> grad_ptr_idx = key;
      grad_ptr_idx.push_back(TypeFactory::GRAD_PTR_POS_IN_NDARRAY);

      auto grad_ptr = ctx.array_ptrs[grad_ptr_idx];
      if (ctx.device_allocation_type[key] ==
          LaunchContextBuilder::DevAllocType::kNone) {
        // External array
        // Note: assuming both data & grad are on the same device
        if (on_cuda_device(data_ptr)) {
          // data_ptr is a raw ptr on CUDA device
          device_ptrs[data_ptr_idx] = data_ptr;
          device_ptrs[grad_ptr_idx] = grad_ptr;
        } else {
          DeviceAllocation devalloc = executor->allocate_memory_on_device(
              arr_sz, (uint64 *)device_result_buffer);
          device_ptrs[data_ptr_idx] =
              executor->get_device_alloc_info_ptr(devalloc);
          transfers[data_ptr_idx] = {data_ptr, devalloc};

          CUDADriver::get_instance().memcpy_host_to_device(
              (void *)device_ptrs[data_ptr_idx], data_ptr, arr_sz);
          if (grad_ptr != nullptr) {
            DeviceAllocation grad_devalloc =
                executor->allocate_memory_on_device(
                    arr_sz, (uint64 *)device_result_buffer);
            device_ptrs[grad_ptr_idx] =
                executor->get_device_alloc_info_ptr(grad_devalloc);
            transfers[grad_ptr_idx] = {grad_ptr, grad_devalloc};

            CUDADriver::get_instance().memcpy_host_to_device(
                (void *)device_ptrs[grad_ptr_idx], grad_ptr, arr_sz);
          } else {
            device_ptrs[grad_ptr_idx] = nullptr;
          }
        }

        ctx.set_ndarray_ptrs(key, (uint64)device_ptrs[data_ptr_idx],
                             (uint64)device_ptrs[grad_ptr_idx]);
      } else if (arr_sz > 0) {
        // Ndarray
        DeviceAllocation *ptr = static_cast<DeviceAllocation *>(data_ptr);
        // Unwrapped raw ptr on device
        device_ptrs[data_ptr_idx] = executor->get_device_alloc_info_ptr(*ptr);

        if (grad_ptr != nullptr) {
          ptr = static_cast<DeviceAllocation *>(grad_ptr);
          device_ptrs[grad_ptr_idx] = executor->get_device_alloc_info_ptr(*ptr);
        } else {
          device_ptrs[grad_ptr_idx] = nullptr;
        }

        ctx.set_ndarray_ptrs(key, (uint64)device_ptrs[data_ptr_idx],
                             (uint64)device_ptrs[grad_ptr_idx]);
      }
    } else if (parameter.is_argpack) {
      std::vector<int> data_ptr_idx = key;
      data_ptr_idx.push_back(TypeFactory::DATA_PTR_POS_IN_ARGPACK);
      auto *argpack = ctx.argpack_ptrs[key];
      auto argpack_ptr = argpack->get_device_allocation();
      device_ptrs[data_ptr_idx] =
          executor->get_device_alloc_info_ptr(argpack_ptr);
      if (key.size() == 1) {
        ctx.set_argpack_ptr(key, (uint64)device_ptrs[data_ptr_idx]);
      } else {
        auto key_parent = key;
        key_parent.pop_back();
        auto *argpack_parent = ctx.argpack_ptrs[key_parent];
        argpack_parent->set_arg_nested_argpack_ptr(
            key.back(), (uint64)device_ptrs[data_ptr_idx]);
      }
    }
  }
  if (transfers.size() > 0) {
    CUDADriver::get_instance().stream_synchronize(nullptr);
  }
  char *host_result_buffer = (char *)ctx.get_context().result_buffer;
  if (ctx.result_buffer_size > 0) {
    ctx.get_context().result_buffer = (uint64 *)device_result_buffer;
  }
  char *device_arg_buffer = nullptr;
  if (ctx.arg_buffer_size > 0) {
    CUDADriver::get_instance().malloc_async((void **)&device_arg_buffer,
                                            ctx.arg_buffer_size, nullptr);
    CUDADriver::get_instance().memcpy_host_to_device_async(
        device_arg_buffer, ctx.get_context().arg_buffer, ctx.arg_buffer_size,
        nullptr);
    ctx.get_context().arg_buffer = device_arg_buffer;
  }

  for (auto task : offloaded_tasks) {
    TI_TRACE("Launching kernel {}<<<{}, {}>>>", task.name, task.grid_dim,
             task.block_dim);
    cuda_module->launch(task.name, task.grid_dim, task.block_dim, 0,
                        {&ctx.get_context()}, {});
  }
  if (ctx.arg_buffer_size > 0) {
    CUDADriver::get_instance().mem_free_async(device_arg_buffer, nullptr);
  }
  if (ctx.result_buffer_size > 0) {
    CUDADriver::get_instance().memcpy_device_to_host_async(
        host_result_buffer, device_result_buffer, ctx.result_buffer_size,
        nullptr);
  }
  CUDADriver::get_instance().mem_free_async(device_result_buffer, nullptr);
  // copy data back to host
  if (transfers.size() > 0) {
    CUDADriver::get_instance().stream_synchronize(nullptr);
    for (auto itr = transfers.begin(); itr != transfers.end(); itr++) {
      auto &idx = itr->first;
      auto arg_id = idx;
      arg_id.pop_back();
      CUDADriver::get_instance().memcpy_device_to_host(
          itr->second.first, (void *)device_ptrs[idx],
          ctx.array_runtime_sizes[arg_id]);
      executor->deallocate_memory_on_device(itr->second.second);
    }
  }
}

KernelLauncher::Handle KernelLauncher::register_llvm_kernel(
    const LLVM::CompiledKernelData &compiled) {
  TI_ASSERT(compiled.arch() == Arch::cuda);

  if (!compiled.get_handle()) {
    auto handle = make_handle();
    auto index = handle.get_launch_id();
    contexts_.resize(index + 1);

    auto &ctx = contexts_[index];
    auto *executor = get_runtime_executor();

    auto data = compiled.get_internal_data().compiled_data.clone();
    auto parameters = compiled.get_internal_data().args;
    auto *jit_module = executor->create_jit_module(std::move(data.module));

    // Populate ctx
    ctx.jit_module = jit_module;
    ctx.parameters = std::move(parameters);
    ctx.offloaded_tasks = std::move(data.tasks);
    ctx.only_value_parameters = std::none_of(
        ctx.parameters.begin(), ctx.parameters.end(),
        [](const auto &parameter) {
          return parameter.second.is_array || parameter.second.is_argpack;
        });
    ctx.args_size = compiled.get_internal_data().args_size;

    compiled.set_handle(handle);
  }
  return *compiled.get_handle();
}

}  // namespace cuda
}  // namespace taichi::lang
