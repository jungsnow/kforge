// Fixed binding for MV-5244 candidates (part of the frozen evaluator; agents edit kernel.cu only).
// run() owns the split workspace: units = min(max(T, 260), 32 T) records of fp32 partial O [64, 512] and
// log-sum-exp [64], plus 2 T + 1 int32 (row offsets, and T more a kernel may use as per-row counters; nothing is
// zeroed, the kernel's launcher clears what it needs with hipMemsetAsync). It calls the kernel's decode() with that
// many workgroups and variant 0. The caching allocator hands back the same blocks every call: no allocation is timed.
#include <torch/extension.h>

#include <algorithm>

void decode(torch::Tensor q, torch::Tensor kv, torch::Tensor idx, torch::Tensor indptr, double scale,
            torch::Tensor out, torch::Tensor part_o, torch::Tensor part_lse, torch::Tensor row_off, int64_t num_groups,
            int64_t variant);

static void run(torch::Tensor q, torch::Tensor kv, torch::Tensor indices, torch::Tensor indptr, torch::Tensor out,
                double scale) {
  const int64_t T = q.size(0);
  const int64_t units = std::max<int64_t>(1, std::min<int64_t>(std::max<int64_t>(T, 260), 32 * T));
  const auto f32 = q.options().dtype(torch::kFloat32);
  auto part_o = torch::empty({units, q.size(1), q.size(2)}, f32);
  auto part_lse = torch::empty({units, q.size(1)}, f32);
  auto row_off = torch::empty({2 * T + 1}, q.options().dtype(torch::kInt32));
  decode(q, kv, indices, indptr, scale, out, part_o, part_lse, row_off, units, 0);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("run", &run, "MV-5244 sparse MLA decode: run(q, kv, indices, indptr, out, scale)");
}
