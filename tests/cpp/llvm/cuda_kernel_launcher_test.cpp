// Added in the fork lizhuoh9/taichi on 2026-12-07 (see FORK.md): the driver
// calls that the CUDA kernel launcher makes for a kernel's arguments, return
// value and functions, and the values that reach the kernel.
#include "gtest/gtest.h"

#include "taichi/common/platform_macros.h"

#if defined(TI_WITH_CUDA) && defined(TI_PLATFORM_LINUX)

#include <dlfcn.h>

#include <cstdlib>
#include <memory>
#include <string>
#include <thread>

#include "taichi/ir/ir_builder.h"
#include "taichi/ir/statements.h"
#include "taichi/platform/cuda/detect_cuda.h"
#include "taichi/program/program.h"
#include "taichi/rhi/cuda/cuda_context.h"
#include "taichi/rhi/cuda/cuda_driver.h"

namespace taichi::lang {
namespace {

using CopyFunction = uint32_t(void *, void *, std::size_t, void *);
using AllocateFunction = uint32_t(void **, std::size_t, void *);
using FreeFunction = uint32_t(void *, void *);
using WaitFunction = uint32_t(void *);
using LookUpFunction = uint32_t(void **, void *, const char *);

constexpr uint32_t kOutOfMemory = 2;  // CUDA_ERROR_OUT_OF_MEMORY
constexpr uint32_t kNotFound = 500;   // CUDA_ERROR_NOT_FOUND

// The calls since the last reset, counted on their way to the driver. Only
// allocations and frees that succeed count.
struct DriverCalls {
  int copies_to_device{0};
  int copies_to_host{0};
  int allocations{0};
  int frees{0};
  int waits_since_the_last_free{0};
  int look_ups{0};
};

DriverCalls calls;
bool fail_next_copy_to_device{false};
int fail_look_up{0};  // counted from 1 since the last reset; 0: none fails
CopyFunction *copy_to_device{nullptr};
CopyFunction *copy_to_host{nullptr};
AllocateFunction *allocate{nullptr};
FreeFunction *free_memory{nullptr};
WaitFunction *wait_for_stream{nullptr};
LookUpFunction *look_up{nullptr};

uint32_t count_copy_to_device(void *dst, void *src, std::size_t size, void *s) {
  calls.copies_to_device++;
  if (fail_next_copy_to_device) {
    fail_next_copy_to_device = false;
    return kOutOfMemory;
  }
  return copy_to_device(dst, src, size, s);
}

uint32_t count_copy_to_host(void *dst, void *src, std::size_t size, void *s) {
  calls.copies_to_host++;
  return copy_to_host(dst, src, size, s);
}

uint32_t count_allocation(void **ptr, std::size_t size, void *stream) {
  const uint32_t error = allocate(ptr, size, stream);
  calls.allocations += error == CUDA_SUCCESS;
  return error;
}

uint32_t count_free(void *ptr, void *stream) {
  const uint32_t error = free_memory(ptr, stream);
  calls.frees += error == CUDA_SUCCESS;
  calls.waits_since_the_last_free = 0;
  return error;
}

uint32_t count_wait(void *stream) {
  calls.waits_since_the_last_free++;
  return wait_for_stream(stream);
}

uint32_t count_look_up(void **function, void *module, const char *name) {
  calls.look_ups++;
  if (calls.look_ups == fail_look_up) {
    fail_look_up = 0;
    return kNotFound;
  }
  return look_up(function, module, name);
}

class CudaKernelLauncherTest : public ::testing::Test {
 protected:
  static constexpr int kSize = 256;

  void SetUp() override {
    if (!is_cuda_api_available()) {
      GTEST_SKIP() << "no CUDA device";
    }
    if (!CUDAContext::get_instance().supports_mem_pool()) {
      GTEST_SKIP() << "no stream-ordered allocations to count";
    }
    void *library = dlopen("libcuda.so", RTLD_NOW);
    ASSERT_NE(library, nullptr);
    copy_to_device = (CopyFunction *)dlsym(library, "cuMemcpyHtoDAsync_v2");
    copy_to_host = (CopyFunction *)dlsym(library, "cuMemcpyDtoHAsync_v2");
    allocate = (AllocateFunction *)dlsym(library, "cuMemAllocAsync");
    free_memory = (FreeFunction *)dlsym(library, "cuMemFreeAsync");
    wait_for_stream = (WaitFunction *)dlsym(library, "cuStreamSynchronize");
    look_up = (LookUpFunction *)dlsym(library, "cuModuleGetFunction");
    auto &driver = CUDADriver::get_instance();
    driver.memcpy_host_to_device_async.set((void *)count_copy_to_device);
    driver.memcpy_device_to_host_async.set((void *)count_copy_to_host);
    driver.malloc_async_impl.set((void *)count_allocation);
    driver.mem_free_async_impl.set((void *)count_free);
    driver.stream_synchronize.set((void *)count_wait);
    driver.module_get_function.set((void *)count_look_up);
    start_program();
  }

  void TearDown() override {
    if (!prog_) {
      return;
    }
    stop_program();
    auto &driver = CUDADriver::get_instance();
    driver.memcpy_host_to_device_async.set((void *)copy_to_device);
    driver.memcpy_device_to_host_async.set((void *)copy_to_host);
    driver.malloc_async_impl.set((void *)allocate);
    driver.mem_free_async_impl.set((void *)free_memory);
    driver.stream_synchronize.set((void *)wait_for_stream);
    driver.module_get_function.set((void *)look_up);
  }

  // A program with two fields of kSize i32 and, for each, a kernel that writes
  // one element and returns nothing, and a kernel that returns one element.
  // Their names differ, because a kernel made from IR is compiled once per
  // name.
  void start_program() {
    prog_ = std::make_unique<Program>(Arch::cuda);
    prog_->materialize_runtime();
    auto root = std::make_unique<SNode>(/*depth=*/0, SNodeType::root);
    for (int i = 0; i < 2; i++) {
      auto &dense = root->dense(Axis{0}, kSize);
      fields_[i] = &dense.insert_children(SNodeType::place);
      fields_[i]->dt = PrimitiveType::i32;
    }
    prog_->add_snode_tree(std::move(root), /*compile_only=*/false);
    for (int i = 0; i < 2; i++) {
      writers_[i] = make_writer(fields_[i], "write_" + std::to_string(i));
      readers_[i] = make_reader(fields_[i], "read_" + std::to_string(i));
    }
  }

  void stop_program() {
    for (int i = 0; i < 2; i++) {
      writers_[i].reset();
      readers_[i].reset();
    }
    prog_.reset();
  }

  void restart_program() {
    stop_program();
    start_program();
  }

  std::unique_ptr<Kernel> make_writer(SNode *field, const std::string &name) {
    IRBuilder builder;
    auto *index = builder.create_arg_load(/*arg_id=*/{0}, PrimitiveType::i32,
                                          /*is_ptr=*/false, /*arg_depth=*/0);
    auto *value = builder.create_arg_load(/*arg_id=*/{1}, PrimitiveType::i32,
                                          /*is_ptr=*/false, /*arg_depth=*/0);
    builder.create_global_store(builder.create_global_ptr(field, {index}),
                                value);
    auto kernel = std::make_unique<Kernel>(*prog_, builder.extract_ir(), name);
    kernel->insert_scalar_param(PrimitiveType::i32);
    kernel->insert_scalar_param(PrimitiveType::i32);
    kernel->finalize_params();
    kernel->finalize_rets();
    return kernel;
  }

  std::unique_ptr<Kernel> make_reader(SNode *field, const std::string &name) {
    IRBuilder builder;
    auto *index = builder.create_arg_load(/*arg_id=*/{0}, PrimitiveType::i32,
                                          /*is_ptr=*/false, /*arg_depth=*/0);
    builder.create_return(
        builder.create_global_load(builder.create_global_ptr(field, {index})));
    auto kernel = std::make_unique<Kernel>(*prog_, builder.extract_ir(), name);
    kernel->insert_scalar_param(PrimitiveType::i32);
    kernel->insert_ret(PrimitiveType::i32);
    kernel->finalize_params();
    kernel->finalize_rets();
    return kernel;
  }

  // Writes 1 to the first element and takes no argument.
  std::unique_ptr<Kernel> make_kernel_without_arguments(SNode *field) {
    IRBuilder builder;
    auto *zero = builder.get_int32(0);
    auto *one = builder.get_int32(1);
    builder.create_global_store(builder.create_global_ptr(field, {zero}), one);
    auto kernel =
        std::make_unique<Kernel>(*prog_, builder.extract_ir(), "write_one");
    kernel->finalize_params();
    kernel->finalize_rets();
    return kernel;
  }

  // Two loops, so two tasks: they write 1 to every element of the first field
  // and 2 to every element of the second one.
  std::unique_ptr<Kernel> make_kernel_with_two_tasks() {
    IRBuilder builder;
    for (int i = 0; i < 2; i++) {
      auto *loop = builder.create_range_for(builder.get_int32(0),
                                            builder.get_int32(kSize));
      auto guard = builder.get_loop_guard(loop);
      auto *index = builder.get_loop_index(loop);
      builder.create_global_store(
          builder.create_global_ptr(fields_[i], {index}),
          builder.get_int32(i + 1));
    }
    auto kernel =
        std::make_unique<Kernel>(*prog_, builder.extract_ir(), "two_tasks");
    kernel->finalize_params();
    kernel->finalize_rets();
    return kernel;
  }

  void launch(Kernel &kernel, LaunchContextBuilder &ctx) {
    prog_->launch_kernel(
        prog_->compile_kernel(prog_->compile_config(), prog_->get_device_caps(),
                              kernel),
        ctx);
  }

  void write(int field, int index, int value) {
    auto ctx = writers_[field]->make_launch_context();
    ctx.set_arg_int({0}, index);
    ctx.set_arg_int({1}, value);
    launch(*writers_[field], ctx);
  }

  int read(int field, int index) {
    auto ctx = readers_[field]->make_launch_context();
    ctx.set_arg_int({0}, index);
    launch(*readers_[field], ctx);
    prog_->synchronize();
    return (int)ctx.get_struct_ret_int({0});
  }

  std::unique_ptr<Program> prog_;
  SNode *fields_[2]{};
  std::unique_ptr<Kernel> writers_[2];
  std::unique_ptr<Kernel> readers_[2];
};

TEST_F(CudaKernelLauncherTest, RepeatedArgumentsAreCopiedOnce) {
  calls = {};
  for (int i = 0; i < 10; i++) {
    write(/*field=*/0, /*index=*/3, /*value=*/7);
  }
  EXPECT_EQ(calls.copies_to_device, 1);
  EXPECT_EQ(calls.allocations, 1);
  EXPECT_EQ(calls.frees, 0);
  EXPECT_EQ(calls.copies_to_host, 0);
  EXPECT_EQ(read(0, 3), 7);
}

TEST_F(CudaKernelLauncherTest, ChangedArgumentsReachTheirLaunch) {
  // tests/python/test_launch_fastpath_cuda.py repeats this while the launches
  // queue behind a long kernel, so that none has read its arguments when the
  // next ones are copied.
  calls = {};
  for (int i = 0; i < kSize; i++) {
    write(/*field=*/0, /*index=*/i, /*value=*/1000 + 3 * i);
  }
  EXPECT_EQ(calls.copies_to_device, kSize);
  EXPECT_EQ(calls.allocations, 1);
  for (int i = 0; i < kSize; i++) {
    EXPECT_EQ(read(0, i), 1000 + 3 * i) << "element " << i;
  }
}

TEST_F(CudaKernelLauncherTest, ThreadsReadTheirOwnArguments) {
  // Users of the C-API may launch one kernel from two threads. A launch that
  // read the arguments of the other thread would leave its element unwritten.
  write(/*field=*/0, /*index=*/0, /*value=*/0);
  const auto &compiled = prog_->compile_kernel(
      prog_->compile_config(), prog_->get_device_caps(), *writers_[0]);
  for (int round = 1; round <= 50; round++) {
    auto write_every_second = [&](int first) {
      for (int i = first; i < kSize; i += 2) {
        auto ctx = writers_[0]->make_launch_context();
        ctx.set_arg_int({0}, i);
        ctx.set_arg_int({1}, 1000 * round + i);
        prog_->launch_kernel(compiled, ctx);
      }
    };
    std::thread other(write_every_second, 1);
    write_every_second(0);
    other.join();
    for (int i = 0; i < kSize; i++) {
      ASSERT_EQ(read(0, i), 1000 * round + i) << "round " << round;
    }
  }
}

TEST_F(CudaKernelLauncherTest, EachKernelKeepsItsOwnArguments) {
  calls = {};
  for (int i = 0; i < 10; i++) {
    write(/*field=*/0, /*index=*/5, /*value=*/11);
    write(/*field=*/1, /*index=*/6, /*value=*/12);
  }
  EXPECT_EQ(calls.copies_to_device, 2);
  EXPECT_EQ(read(0, 5), 11);
  EXPECT_EQ(read(0, 6), 0);
  EXPECT_EQ(read(1, 6), 12);
  EXPECT_EQ(read(1, 5), 0);
}

TEST_F(CudaKernelLauncherTest, AnEarlierArgumentSetIsCopiedAgain) {
  // Only the last argument changes, so its bytes have to be compared as well.
  for (int value : {21, 22, 21}) {
    write(/*field=*/0, /*index=*/1, value);
    EXPECT_EQ(read(0, 1), value);
  }
}

TEST_F(CudaKernelLauncherTest, ArgumentsAreCopiedAgainAfterAFailedCopy) {
  write(/*field=*/0, /*index=*/1, /*value=*/21);
  fail_next_copy_to_device = true;
  EXPECT_ANY_THROW(write(/*field=*/0, /*index=*/2, /*value=*/22));
  EXPECT_FALSE(fail_next_copy_to_device);
  calls = {};
  write(/*field=*/0, /*index=*/1, /*value=*/21);
  EXPECT_EQ(calls.copies_to_device, 1);
  write(/*field=*/0, /*index=*/2, /*value=*/22);
  EXPECT_EQ(read(0, 1), 21);
  EXPECT_EQ(read(0, 2), 22);
}

TEST_F(CudaKernelLauncherTest, TasksAreLookedUpOnce) {
  write(/*field=*/0, /*index=*/0, /*value=*/30);
  calls = {};
  for (int i = 1; i < 10; i++) {
    write(/*field=*/0, /*index=*/i, /*value=*/30 + i);
  }
  EXPECT_EQ(calls.look_ups, 0);
  for (int i = 0; i < 10; i++) {
    EXPECT_EQ(read(0, i), 30 + i) << "element " << i;
  }
}

TEST_F(CudaKernelLauncherTest, EveryTaskIsLookedUpAgainAfterAFailedLookUp) {
  auto kernel = make_kernel_with_two_tasks();
  auto launch_kernel = [&] {
    auto ctx = kernel->make_launch_context();
    launch(*kernel, ctx);
  };
  calls = {};
  fail_look_up = 2;
  EXPECT_ANY_THROW(launch_kernel());
  EXPECT_EQ(calls.look_ups, 2);
  launch_kernel();
  EXPECT_EQ(calls.look_ups, 4);
  launch_kernel();
  EXPECT_EQ(calls.look_ups, 4);
  for (int i = 0; i < kSize; i++) {
    EXPECT_EQ(read(0, i), 1) << "element " << i;
    EXPECT_EQ(read(1, i), 2) << "element " << i;
  }
}

TEST_F(CudaKernelLauncherTest, NoArgumentsNeedNoBuffer) {
  auto kernel = make_kernel_without_arguments(fields_[0]);
  calls = {};
  for (int i = 0; i < 5; i++) {
    auto ctx = kernel->make_launch_context();
    launch(*kernel, ctx);
  }
  EXPECT_EQ(calls.copies_to_device, 0);
  EXPECT_EQ(calls.allocations, 0);
  EXPECT_EQ(calls.frees, 0);
  EXPECT_EQ(read(0, 0), 1);
}

TEST_F(CudaKernelLauncherTest, AReturnValueTakesTheGeneralPath) {
  // As in Taichi 1.7.4, every launch of a kernel that returns a value allocates
  // and frees an argument buffer and a result buffer.
  write(/*field=*/0, /*index=*/9, /*value=*/41);
  calls = {};
  for (int i = 0; i < 5; i++) {
    EXPECT_EQ(read(0, 9), 41);
  }
  EXPECT_EQ(calls.copies_to_device, 5);
  EXPECT_EQ(calls.copies_to_host, 5);
  EXPECT_EQ(calls.allocations, 10);
  EXPECT_EQ(calls.frees, 10);
}

TEST_F(CudaKernelLauncherTest, ArgumentsOfAnotherSizeTakeTheGeneralPath) {
  // Two kernels made from IR under one name share the first one's code, so a
  // launch can bring more arguments than a kept buffer holds.
  IRBuilder builder;
  Kernel wider(*prog_, builder.extract_ir(), "wider");
  for (int i = 0; i < 4; i++) {
    wider.insert_scalar_param(PrimitiveType::i32);
  }
  wider.finalize_params();
  wider.finalize_rets();
  write(/*field=*/0, /*index=*/1, /*value=*/71);
  calls = {};
  for (int i = 0; i < 5; i++) {
    auto ctx = wider.make_launch_context();
    ctx.set_arg_int({0}, /*index=*/2);
    ctx.set_arg_int({1}, /*value=*/72);
    launch(*writers_[0], ctx);
  }
  EXPECT_EQ(calls.copies_to_device, 5);
  EXPECT_EQ(calls.allocations, 10);
  EXPECT_EQ(calls.frees, 10);
  EXPECT_EQ(read(0, 1), 71);
  EXPECT_EQ(read(0, 2), 72);
}

TEST_F(CudaKernelLauncherTest, AStreamOfTheApplicationTakesTheGeneralPath) {
  void *stream{nullptr};
  CUDADriver::get_instance().stream_create(&stream, CU_STREAM_DEFAULT);
  write(/*field=*/0, /*index=*/1, /*value=*/51);
  CUDAContext::get_instance().set_stream(stream);
  calls = {};
  for (int i = 0; i < 5; i++) {
    write(/*field=*/0, /*index=*/2, /*value=*/52);
  }
  const auto calls_on_stream = calls;
  CUDADriver::get_instance().stream_synchronize(stream);
  CUDAContext::get_instance().set_stream(nullptr);
  EXPECT_EQ(calls_on_stream.copies_to_device, 5);
  EXPECT_EQ(calls_on_stream.allocations, 10);
  EXPECT_EQ(calls_on_stream.frees, 10);
  EXPECT_EQ(read(0, 1), 51);
  EXPECT_EQ(read(0, 2), 52);
}

TEST_F(CudaKernelLauncherTest, TheSwitchGivesTheGeneralPath) {
  // The launcher reads the switch when the program's first launch makes it.
  restart_program();
  setenv("TI_LAUNCH_FASTPATH", "0", /*overwrite=*/1);
  write(/*field=*/0, /*index=*/1, /*value=*/61);
  unsetenv("TI_LAUNCH_FASTPATH");
  calls = {};
  for (int i = 0; i < 5; i++) {
    write(/*field=*/0, /*index=*/1, /*value=*/61);
  }
  EXPECT_EQ(calls.copies_to_device, 5);
  EXPECT_EQ(calls.allocations, 10);
  EXPECT_EQ(calls.frees, 10);
  EXPECT_EQ(calls.look_ups, 5);
  EXPECT_EQ(read(0, 1), 61);
}

TEST_F(CudaKernelLauncherTest, AnotherValueOfTheSwitchIsRefused) {
  for (const char *value : {"2", "", "off", "1 "}) {
    restart_program();
    setenv("TI_LAUNCH_FASTPATH", value, /*overwrite=*/1);
    EXPECT_ANY_THROW(write(/*field=*/0, /*index=*/1, /*value=*/62)) << value;
    unsetenv("TI_LAUNCH_FASTPATH");
    write(/*field=*/0, /*index=*/1, /*value=*/63);
    EXPECT_EQ(read(0, 1), 63);
  }
}

TEST_F(CudaKernelLauncherTest, KeptBuffersAreFreedWithTheirProgram) {
  // The wait after the last free is what lets the driver give memory back.
  stop_program();
  calls = {};
  for (int round = 0; round < 3; round++) {
    start_program();
    write(/*field=*/0, /*index=*/4, /*value=*/50 + round);
    write(/*field=*/1, /*index=*/4, /*value=*/60 + round);
    EXPECT_EQ(read(0, 4), 50 + round);
    EXPECT_EQ(read(1, 4), 60 + round);
    stop_program();
    EXPECT_GT(calls.allocations, 0);
    EXPECT_EQ(calls.allocations, calls.frees) << "round " << round;
    EXPECT_GT(calls.waits_since_the_last_free, 0) << "round " << round;
  }
  start_program();
}

}  // namespace
}  // namespace taichi::lang

#endif  // TI_WITH_CUDA && TI_PLATFORM_LINUX
