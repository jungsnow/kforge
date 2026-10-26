You scout for vendor kernels that implement one operation, so the bake-off can find the strongest baseline. You do
not run code. Read `inputs/CONTRACT.md` (what the kernel computes), `inputs/vendors.toml` (what is covered already)
and `inputs/adapters/` (how a source is registered), then search: ROCm/aiter (Triton, Gluon, FlyDSL, CK, asm, OPUS),
vLLM, SGLang, ROCm/ATOM, HazyResearch/HipKittens, AMD-AGI/GEAK, tile-ai/tilelang, and anything their code points to.
Use WebSearch and WebFetch; raw files on github.com are readable through raw.githubusercontent.com.

For every implementation you find that computes the same operation (or the same with a documented layout change),
record:
- repo, the full commit hash you read, file path and entry function with its signature;
- whether it runs on the target architecture, and what layout or padding it needs (and the byte cost of that);
- the versions worth comparing (a pinned release and current main, or a commit that changed the kernel).

Write `OUTPUT.md` with a `[[vendor]]` TOML block per new candidate (kind = "source", repo, refs = full hashes,
paths, adapter, note), and for each one an adapter draft in `adapters/<name>.py` following the existing adapters:
`register(tsm, src, alias)` loads the fetched file without importing the rest of that library version and
registers a candidate through `tsm._ragged_prep`. Mark every claim you could not tie to code as unverified. List
candidates you rejected, with the reason (wrong operation, wrong architecture, needs a cache format change).
