#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <thread>
#include "torch_musa/csrc/core/MUSACachingAllocator.h"

namespace {
void begin_current_thread(c10::DeviceIndex device, c10::musa::MempoolId_t pool) {
  const auto owner = std::this_thread::get_id();
  c10::musa::MUSACachingAllocator::beginAllocateToPool(
      device, pool, [owner](musaStream_t) { return std::this_thread::get_id() == owner; });
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("begin_current_thread", &begin_current_thread);
}
