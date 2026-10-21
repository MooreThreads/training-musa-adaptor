// Ownership repair for the audited Torch 2.9.0.post1 TLS binding.
// SafePyObject takes ownership; a borrowed py::handle must first be retained.
#include <ATen/ThreadLocalPythonObjects.h>
#include <torch/csrc/PyInterpreter.h>
#include <pybind11/pybind11.h>
#include <memory>

namespace py = pybind11;

static void stash(const std::string& key, py::handle arg) {
  auto owned = py::reinterpret_borrow<py::object>(arg);
  auto value = std::make_shared<c10::SafePyObject>(owned.ptr(), getPyInterpreter());
  owned.release();
  at::impl::ThreadLocalPythonObjects::set(key, std::move(value));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("_stash_obj_in_tls", &stash);
}
