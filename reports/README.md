# Local experiments

Windows 11 · Core i7-12700H · RTX 3060 Laptop GPU (6 GiB) · 16 GB RAM.
Four PyTorch CPU threads, FP32 on CPU and FP16 on CUDA. Greedy decoding,
batch size one, four-token warmup, at most 32 new tokens including EOS.
No paid API or remote inference. Each CUDA run covers 80 unique requests
from eight templates with ten inputs each. There are 70 JSON cases, 40
cases with required object keys and ten arithmetic EBNF cases. Malformed
grammar and empty-domain cases run separately under pytest.

- [135M CUDA](135-cuda.md) · [chart](135-cuda.png) · [records](135-cuda.json)
- [360M CUDA](360-cuda.md) · [chart](360-cuda.png) · [records](360-cuda.json)
- [135M CPU](135-cpu.md) · [plain instruction comparison](135-plain.md)
- [Actual examples](demos.json) include wrong answers.

## Protocol

Raw and prompt repeat the same unconstrained generation with the same
structured instruction for a matched comparison. Validation reuses the
prompt output and adds a check, with no retries. Its rejected column gives
the fraction discarded by independent schema validation or EBNF acceptance.
Uncached and cached use that same prompt with token masking. Only the latter
retains transition and mask caches across repeated schemas. All use one
token trie and per-request model KV caching. The separate eight-task CPU
run with --plain removes the explicit schema or grammar suffix from the
first condition. The task question remains the same. Cases run in fixed
order. Each condition gets a single observation per input. The two CPU
runs use the first case of each family.

Syntax, schema and required are fractions over applicable cases. Accepted
uses the compact grammar. Accuracy compares parsed JSON with the reference
or compares arithmetic text literally. Complete means EOS. Truncated means
the length cap was reached. Dead ends indicate no usable token. These
measures are independent. A complete answer may fail validation and a
truncated prefix might already be accepted.

First, seconds and masking are mean seconds per request to the first token,
through decoding, and inside mask computation/application respectively.
Prompt tokenization and grammar compilation are excluded. CUDA masking is
synchronized. Hit is device index cache hits divided by calls. Throughput
is total sampled tokens divided by total seconds. RAM is process peak
working set so far, VRAM is peak allocated PyTorch memory per request,
both summarized as maxima in MiB. Local background load, including tests,
may affect timings. Shorter constrained responses can finish earlier without
a higher token rate. Do not extrapolate these results to arbitrary schemas.

## Reproduction

Run from a checkout with model and bench extras installed.

```powershell
grammarflow benchmark --model ./SmolLM2-135M-Instruct --device cuda --out 135-cuda
grammarflow benchmark --model ./SmolLM2-360M-Instruct --device cuda --out 360-cuda
grammarflow benchmark --model ./SmolLM2-135M-Instruct --device cpu --count 8 --out 135-cpu
grammarflow benchmark --model ./SmolLM2-135M-Instruct --device cpu --count 8 --plain --out 135-plain
python examples/masking.py ./SmolLM2-135M-Instruct
```

[Mask lookup](masking.json) compares full vocabulary scanning, trie traversal
and warm lookup with parser memoization on. Values are median microseconds
over seven rounds. Only one token was legal at this particular opening
brace. This is a selective-prefix microbenchmark, excluding GPU work.

Model safetensors SHA-256

- 135M · `5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c`
- 360M · `e6bffe7435d7ddc10fd3b9a9efd429dafbacb1cb17015fb5562664e7532bf86e`

