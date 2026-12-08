#include <torch/csrc/utils/pybind.h>
#include "torch_musa/csrc/aten/musa/MUSAGraph.h"

namespace py = pybind11;

void register_generator_state(at::musa::MUSAGraph& graph,
                              const at::Generator& generator) {
  TORCH_CHECK(generator.defined() && generator.device().type() == c10::DeviceType::PrivateUse1,
              "MUSA graph registration requires a MUSA generator");
  graph.register_generator_state(generator);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("register_generator_state", &register_generator_state);
}
