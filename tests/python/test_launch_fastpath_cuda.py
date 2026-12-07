# Added in the fork lizhuoh9/taichi on 2026-12-07 (see FORK.md): tests of the arguments that the CUDA launcher keeps.
"""On CUDA, a kernel that takes only values and returns nothing keeps its argument buffer on the device between launches
(FORK.md).  Its results are those of Taichi 1.7.4's path, which TI_LAUNCH_FASTPATH=0 gives.  The risks: a launch that
reads the arguments of another launch, because a copy into the kept buffer came too early or was left out; two sets of
arguments taken for equal that are not; a parameter kind that needs the general path and does not take it; and arguments
kept past their program.

The launcher reads the switch at a program's first launch, so one process can run both ways, one program after the
other.  The driver calls behind the two ways are counted in tests/cpp/llvm/cuda_kernel_launcher_test.cpp.  Here, the
memory in use in the driver's pool tells which way a program went.
"""

import ctypes
import sys
import time

import numpy as np
import pytest

import taichi as ti
from tests import test_utils

VALUES = {  # two values of each primitive type, with every byte of the second in use
    ti.u1: (False, True),
    ti.i8: (3, -117),
    ti.i16: (5, -31234),
    ti.i32: (7, -2012345678),
    ti.i64: (11, -9012345678901234567),
    ti.u8: (13, 243),
    ti.u16: (17, 61234),
    ti.u32: (19, 4012345678),
    ti.u64: (23, 18012345678901234567),
    ti.f16: (0.5, -1.2998046875),
    ti.f32: (0.25, -1.2345678806304932),
    ti.f64: (0.125, -1.2345678901234567),
}


def pool_bytes_in_use():
    """The bytes that are allocated from the driver's memory pool once all launches have run, or None without a pool."""
    driver = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
    device, pool, has_pool, used = ctypes.c_int(), ctypes.c_void_p(), ctypes.c_int(), ctypes.c_uint64()
    ti.sync()
    assert driver.cuDeviceGet(ctypes.byref(device), 0) == 0
    memory_pools_supported = 115  # CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED
    assert driver.cuDeviceGetAttribute(ctypes.byref(has_pool), memory_pools_supported, device) == 0
    if not has_pool.value:
        return None
    assert driver.cuDeviceGetDefaultMemPool(ctypes.byref(pool), device) == 0
    used_memory_current = 7  # CU_MEMPOOL_ATTR_USED_MEM_CURRENT
    assert driver.cuMemPoolGetAttribute(pool, used_memory_current, ctypes.byref(used)) == 0
    return used.value


def bytes_kept_by_a_launch():
    """What the launches of a kernel with a value leave allocated in the driver's memory pool."""
    stored = ti.field(ti.i32, shape=4)

    @ti.kernel
    def clear():
        for i in stored:
            stored[i] = 0

    @ti.kernel
    def store(value: ti.i32):
        stored[0] = value

    clear()
    before = pool_bytes_in_use()
    if before is None:
        pytest.skip("the driver has no memory pool")
    store(1)
    store(2)
    return pool_bytes_in_use() - before


def on_and_off(monkeypatch, compute, **options):
    """The results of compute() in a program that keeps argument buffers and in one that does not."""
    results = []
    for switch in ("1", "0"):
        monkeypatch.setenv("TI_LAUNCH_FASTPATH", switch)
        ti.init(arch=ti.cuda, enable_fallback=False, device_memory_GB=0.3, log_level=ti.ERROR, **options)
        results.append(compute())
        ti.reset()
    return results


@test_utils.test(arch=ti.cuda)
def test_the_switch_decides_whether_buffers_are_kept(monkeypatch):
    """Without this, the comparisons below would also pass if neither program, or both, kept their buffers."""
    kept, general = on_and_off(monkeypatch, bytes_kept_by_a_launch)
    assert kept > 0
    assert general == 0


@test_utils.test(arch=ti.cuda)
def test_queued_launches_read_their_own_arguments():
    """All launches of `store` are made while the GPU still runs the kernel before them, so every copy of new arguments
    is asked for while earlier launches of the same kernel have yet to read theirs."""
    count = 100
    cells = ti.field(ti.f32, shape=1 << 20)
    stored = ti.field(ti.f64, shape=(2, count))

    @ti.kernel
    def occupy(rounds: ti.i32):
        for i in cells:
            x = cells[i] + i
            for _ in range(rounds):
                x = ti.sin(x) + 1.0
            cells[i] = x

    @ti.kernel
    def store(row: ti.i32, column: ti.i32, value: ti.f64):
        stored[row, column] = value

    store(0, 0, 0.0)
    rounds, seconds = 64, 0.0
    while seconds < 0.5:  # how long `occupy` has to run to outlast the launches
        rounds *= 2
        occupy(1)
        ti.sync()
        start = time.perf_counter()
        occupy(rounds)
        ti.sync()
        seconds = time.perf_counter() - start

    start = time.perf_counter()
    occupy(rounds)
    for column in range(count):
        store(0, column, 1.0 + column / 7)
        store(1, column, -3.0 - column / 11)
    launched = time.perf_counter() - start
    result = stored.to_numpy()
    assert launched < 0.5 * seconds, "the launches were not queued behind the first kernel"
    columns = range(count)
    expected = np.array([[1.0 + column / 7 for column in columns], [-3.0 - column / 11 for column in columns]])
    assert result.tobytes() == expected.tobytes()


@pytest.mark.parametrize("dtype", VALUES, ids=str)
@test_utils.test(arch=ti.cuda)
def test_every_primitive_type(dtype):
    """Repeated and changed values of each type arrive as they were passed."""
    first, second = VALUES[dtype]
    sequence = [first, first, second, first, second, second, first]
    last = len(sequence) - 1
    stored = ti.field(dtype, shape=len(sequence))

    @ti.kernel
    def store(index: ti.i32, value: dtype):
        stored[index] = value

    @ti.kernel
    def store_last(value: dtype):
        stored[last] = value

    for index, value in enumerate(sequence[:-1]):
        store(index, value)
    for value in (second, second, first):
        store_last(value)
    result = stored.to_numpy()
    assert result.tobytes() == np.array(sequence, dtype=result.dtype).tobytes()


@test_utils.test(arch=ti.cuda)
def test_equal_values_with_other_bits_are_other_arguments():
    """0.0 and -0.0 compare equal, and a NaN does not equal itself: what counts is the bytes."""
    stored = ti.field(ti.f32, shape=4)

    @ti.kernel
    def store_all(value: ti.f32):
        for i in stored:
            stored[i] = value

    for value in (0.0, -0.0, 0.0, -0.0):
        store_all(value)
    assert np.signbit(stored.to_numpy()).all()
    store_all(0.0)
    assert not np.signbit(stored.to_numpy()).any()
    store_all(float("nan"))
    store_all(float("nan"))
    assert np.isnan(stored.to_numpy()).all()


def every_parameter_kind():
    """Bytes of all that kernels with every kind of parameter write and return.  Vectors, matrices and structs are
    values; arrays and argument packs, and kernels with a return value, take the general path."""
    pair = ti.types.struct(count=ti.i32, weight=ti.f64)
    nested = ti.types.struct(inner=pair, axis=ti.types.vector(3, ti.f32))
    pack = ti.types.argpack(scale=ti.f32, offset=ti.types.vector(2, ti.f64))
    out = ti.field(ti.f64, shape=64)
    array = ti.ndarray(ti.f32, shape=8)

    @ti.kernel
    def vectors(a: ti.types.vector(3, ti.f32), b: ti.types.matrix(2, 2, ti.f64), shift: ti.i8):
        for i in range(3):
            out[i + shift] += a[i]
        for i in range(2):
            for j in range(2):
                out[3 + 2 * i + j + shift] += b[i, j]

    @ti.kernel
    def structs(a: pair, b: nested):
        out[20] += a.count * a.weight
        out[21] += b.inner.count * b.inner.weight
        for i in range(3):
            out[22 + i] += b.axis[i]

    @ti.kernel
    def arrays(a: ti.types.ndarray(dtype=ti.f32, ndim=1), host: ti.types.ndarray(), factor: ti.f32):
        for i in a:
            a[i] += host[i] * factor
            host[i] += 1

    @ti.kernel
    def packs(a: pack, factor: ti.f64):
        out[30] += a.scale * factor
        out[31] += a.offset[0] - a.offset[1] * factor

    @ti.kernel
    def returns(a: ti.f64, b: ti.i32) -> ti.types.vector(2, ti.f64):
        out[40] += a
        return ti.Vector([out[40] * b, a - b])

    @ti.kernel
    def without_parameters():
        for i in range(8):
            out[50 + i] += out[i] + 1

    host = np.arange(8, dtype=np.float32)
    returned = []
    for step in (0, 0, 1, 1, 0, 2):
        vectors(ti.Vector([0.1 + step, 0.2, 0.3]), ti.Matrix([[1.1, 2.2], [3.3 * step, 4.4]]), step)
        structs(pair(count=3 + step, weight=0.7), nested(inner=pair(count=step, weight=1.3), axis=[0.5, 0.6, step]))
        arrays(array, host, 0.3 + step)
        packs(pack(scale=1.5 * step, offset=[0.1, 0.2]), 2.0 + step)
        returned.append(returns(0.9 * step, 5).to_numpy())
        without_parameters()
        out[60] = out[0] + step  # a write and a read of one element are kernels too
    return [out.to_numpy().tobytes(), array.to_numpy().tobytes(), host.tobytes(), np.array(returned).tobytes()]


@test_utils.test(arch=ti.cuda)
def test_every_parameter_kind_as_without_kept_arguments(monkeypatch):
    """The same bytes as with TI_LAUNCH_FASTPATH=0, for every parameter kind and for return values."""
    kept, general = on_and_off(monkeypatch, every_parameter_kind)
    assert kept == general


def gradients():
    """Bytes of a field's gradient after a tape of launches whose values change."""
    x = ti.field(ti.f32, shape=16, needs_grad=True)
    y = ti.field(ti.f32, shape=(4, 16), needs_grad=True)
    loss = ti.field(ti.f32, shape=(), needs_grad=True)

    @ti.kernel
    def power(row: ti.i32, factor: ti.f32):
        for i in x:
            y[row, i] = x[i] * x[i] * factor

    @ti.kernel
    def total(scale: ti.f32):
        ti.loop_config(serialize=True)  # a parallel sum would depend on the order of its threads
        for row in range(4):
            for j in range(16):
                loss[None] += y[row, j] * scale

    for i in range(16):
        x[i] = 0.1 * i
    with ti.ad.Tape(loss):
        for row in range(4):
            power(row, 0.5 + row)
        total(0.25)
    return [x.grad.to_numpy().tobytes(), loss.to_numpy().tobytes()]


@test_utils.test(arch=ti.cuda)
def test_gradients_as_without_kept_arguments(monkeypatch):
    """A tape launches the gradient kernels with the arguments it recorded, last call first."""
    kept, general = on_and_off(monkeypatch, gradients)
    assert kept == general


def failing_assertion():
    """The message of an assertion that fails in a kernel with values, and the value stored after it."""
    stored = ti.field(ti.i32, shape=4)

    @ti.kernel
    def store(index: ti.i32, value: ti.i32):
        assert value >= 0, "negative value"
        stored[index] = value

    store(1, 5)
    with pytest.raises(AssertionError) as error:
        store(1, -5)
    store(2, 6)
    return ["negative value" in str(error.value), stored.to_numpy()[2].item()]


@test_utils.test(arch=ti.cuda)
def test_assertions_as_without_kept_arguments(monkeypatch):
    """In debug mode a failed assertion in a kernel is raised by the launch that caused it."""
    kept, general = on_and_off(monkeypatch, failing_assertion, debug=True)
    assert kept == general == [True, 6]


def profiled_launches():
    """How often the kernel profiler saw a kernel with a value."""
    stored = ti.field(ti.i32, shape=4)

    @ti.kernel
    def store(value: ti.i32):
        stored[0] = value

    store(0)
    ti.sync()
    ti.profiler.clear_kernel_profiler_info()
    for value in (1, 1, 2):
        store(value)
    return ti.profiler.query_kernel_profiler_info(store.__name__).counter


@test_utils.test(arch=ti.cuda)
def test_the_profiler_sees_every_launch(monkeypatch):
    """The kernel profiler counts the launches as without kept arguments."""
    kept, general = on_and_off(monkeypatch, profiled_launches, kernel_profiler=True)
    assert kept == general == 3


@test_utils.test(arch=ti.cuda)
def test_a_new_program_gets_its_arguments_again():
    """The buffers go with their program: the next one starts without any, also for the same kernel and values."""
    for _ in range(3):
        ti.init(arch=ti.cuda, enable_fallback=False, device_memory_GB=0.3, log_level=ti.ERROR)
        stored = ti.field(ti.i32, shape=4)

        @ti.kernel
        def store(index: ti.i32, value: ti.i32):
            stored[index] = value

        store(2, 77)
        store(2, 77)
        assert stored.to_numpy().tolist() == [0, 0, 77, 0]
