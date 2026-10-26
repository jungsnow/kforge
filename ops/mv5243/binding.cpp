// Fixed binding for MV-5243 candidates (part of the frozen evaluator; agents edit kernel.cu only).
#include <torch/extension.h>

void glm53flash_sparse_mla_prefill(torch::Tensor q, torch::Tensor kv, torch::Tensor indices, torch::Tensor indptr,
                                   torch::Tensor out, double scale);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("run", &glm53flash_sparse_mla_prefill, "MV-5243 sparse MLA prefill: run(q, kv, indices, indptr, out, scale)");
}
