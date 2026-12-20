<div align="center">

# Amman Hussain Ansari

**AI Infrastructure · LLM Serving · Gateway Reliability**

I build LLM systems the way I'd build a database: **deterministic behavior under concurrency first,
marketing last.** Every optimization I ship is bounded by an empirical benchmark — measured on real
hardware, committed as CSV/JSON, and reproducible by command — because a number that can't be traced
to an artifact doesn't exist.

**Role fit:** LLM inference & serving engineer (Python / PyTorch / Triton) — engines, gateways, routing, KV quantization.

[![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/ammmanism)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://linkedin.com/in/ammmanism)
[![Email](https://img.shields.io/badge/Email-EA4335?style=for-the-badge&logo=gmail&logoColor=white)](mailto:ammmanism@gmail.com)

</div>

---

## 1 · Upstream Open-Source Contributions

<!-- LEDGER:START -->
| Repository | PR | Subsystem & Invariant Fixed | Status |
|---|---|---|---|
| [BerriAI/litellm](https://github.com/BerriAI/litellm) | [#59883](https://github.com/BerriAI/litellm/pull/59883) | fix(proxy): preserve known cost and usage on post-call rejection | in review |
| [BerriAI/litellm](https://github.com/BerriAI/litellm) | [#32896](https://github.com/BerriAI/litellm/pull/32896) | Support max_retries for non-OpenAI/Azure providers | closed (feedback incorporated) |
| [bentoml/BentoML](https://github.com/bentoml/BentoML) | [#5657](https://github.com/bentoml/BentoML/pull/5657) | fix: sanitize docker.env values to prevent Dockerfile injection | closed (feedback incorporated) |
| [OpenHands/OpenHands](https://github.com/OpenHands/OpenHands) | [#15244](https://github.com/OpenHands/OpenHands/pull/15244) | Prevent workspace archive loss when deleting conversations with sub-conversations | closed (feedback incorporated) |
| [bentoml/BentoML](https://github.com/bentoml/BentoML) | [#5654](https://github.com/bentoml/BentoML/pull/5654) | fix: apply timeout/max_concurrency middleware to mounted FastAPI/ASGI… | closed (feedback incorporated) |
| [huggingface/transformers](https://github.com/huggingface/transformers) | [#47247](https://github.com/huggingface/transformers/pull/47247) | Fix FA2 long-context perf regression from removed .item() sync (#46693) | closed (feedback incorporated) |
| [huggingface/transformers](https://github.com/huggingface/transformers) | [#47215](https://github.com/huggingface/transformers/pull/47215) | Fix FA2 long-context perf regression (#46693) | closed (feedback incorporated) |
| [huggingface/transformers](https://github.com/huggingface/transformers) | [#47214](https://github.com/huggingface/transformers/pull/47214) | Fix thread-safety of fast (Rust-backed) tokenizers (Issue #47085) | closed (feedback incorporated) |
| [langchain-ai/langchain](https://github.com/langchain-ai/langchain) | [#37433](https://github.com/langchain-ai/langchain/pull/37433) | fix(core): prevent all LangSmith identity string fields from concatenating in merge_dicts | closed (feedback incorporated) |
| [langchain-ai/langchain](https://github.com/langchain-ai/langchain) | [#37432](https://github.com/langchain-ai/langchain/pull/37432) | docs(qdrant, chroma, core): fix missing await in asimilarity_search docstring examples | closed (feedback incorporated) |
| [langchain-ai/langchain](https://github.com/langchain-ai/langchain) | [#37431](https://github.com/langchain-ai/langchain/pull/37431) | fix(langchain): glob_search returns files in arbitrary order despite … | closed (feedback incorporated) |
| [langchain-ai/langchain](https://github.com/langchain-ai/langchain) | [#37430](https://github.com/langchain-ai/langchain/pull/37430) | Feature/perl beast mode | closed (feedback incorporated) |
| [microsoft/physical-ai-toolchain](https://github.com/microsoft/physical-ai-toolchain) | [#691](https://github.com/microsoft/physical-ai-toolchain/pull/691) | fix(ci): repair ERE regex in pr-validation path filter | merged ✅ |
| [microsoft/physical-ai-toolchain](https://github.com/microsoft/physical-ai-toolchain) | [#690](https://github.com/microsoft/physical-ai-toolchain/pull/690) | fix(devcontainer): add postgresql-client and redis-tools to onCreateCommand | merged ✅ |
<!-- LEDGER:END -->

<sub>Active targets: [`pydantic/pydantic-ai`](https://github.com/pydantic/pydantic-ai) · [`BerriAI/litellm`](https://github.com/BerriAI/litellm) · [`vllm-project/vllm`](https://github.com/vllm-project/vllm) · [`OpenHands/OpenHands`](https://github.com/OpenHands/OpenHands). The ledger above is maintained weekly by CI.</sub>

---

## 2 · Core AI Infrastructure Systems

One vertical stack: GPU kernels up to multi-provider routing. Each row's proof is committed in that repo.

| System | Layer | Core Mechanism | Verified Proof |
|---|---|---|---|
| [`llm-gateway`](https://github.com/ammmanism/llm-gateway) | Gateway | FastAPI proxy · atomic Redis-Lua budget reservation · two-tier SHA-256 exact + FAISS semantic cache · OTLP/Grafana | **10.5 ms p50** overhead (500 paired samples) · **$0.00 overspend** across 200 concurrent reservations · **0% hard-negative FP** at 0.85 · 217 passed, 13 skipped |
| [`miniserve`](https://github.com/ammmanism/miniserve) | Engine | Continuous batching · paged KV-cache · async CPU/GPU overlap | **200/200 HuggingFace greedy parity gate** |
| [`kv-quant`](https://github.com/ammmanism/kv-quant) | KV quantization | INT4/FP8 KV-cache quantization · fused Split-K Triton attention kernels · per-head sensitivity maps | Layout-drift CI gates · SHA-256 benchmark CSV manifests · quality-cliff detection |
| [`agent-serve`](https://github.com/ammmanism/agent-serve) | Routing | Prefix-aware agent router · discrete-event simulator · CHBL bounded loads + EDF scheduling · MCP 2026-07-28 playground (one `docker run`) | Hypothesis property-based tests · **>2% CI regression gate** |
| [`fast-gpt-lab`](https://github.com/ammmanism/fast-gpt-lab) | Training & kernels | From-scratch GPT · SwiGLU/RoPE · fused Triton LayerNorm crossover · KV-cached decoding | **2.25×** decode (83.053 vs 186.47 ms/token) · Triton LN wins only above M≈4096 · 124M at **2922.7 tok/s** on T4 — all from committed `benchmarks/results/*.csv` |

---

## 3 · Visual Benchmark Highlight

<table>
<tr>
<td align="center" width="50%">

**`llm-gateway` — gateway overhead, measured not claimed**
500 interleaved paired samples vs the raw provider coroutine: p50 **10.5 ms**, p95 **22.4 ms**, p99 **33.7 ms**.
Source CSV: `data/evidence/gateway_overhead_benchmark.csv`.

<img src="https://raw.githubusercontent.com/ammmanism/llm-gateway/main/docs/evidence/figures/gateway_overhead.png" width="440" alt="Gateway overhead distribution: p50 10.5 ms, p95 22.4 ms, p99 33.7 ms over 500 paired samples, committed CSV behind every bar">

</td>
<td align="center" width="50%">

**`fast-gpt-lab` — measured kernels & KV-cache decode**
Triton fused LN+Residual crossover vs eager (wins only above M≈4096 — the loss is documented too) and
124M decode with the KV cache: **83.053 vs 186.47 ms/token (2.25×)**. Regenerate: `python benchmarks/colab_bench.py --device cuda`.

<img src="https://raw.githubusercontent.com/ammmanism/fast-gpt-lab/main/docs/assets/benchmark_hero.png" width="440" alt="Two-panel benchmark on Tesla T4: Triton-vs-eager LayerNorm crossover across M=128..8192, and KV-cache decode at 83.053 ms/token vs 186.47 ms/token full re-forward">

</td>
</tr>
</table>

---

## 4 · Focused Stack

| Inference & Kernels | Serving & Gateways | Verification & Testing | Infrastructure & Tooling |
|---|---|---|---|
| PyTorch · Triton · CUDA · FlashAttention · Nsight Compute | FastAPI · uvicorn · Redis (Lua) · FAISS · SSE streaming | pytest · Hypothesis · `torch.allclose` parity gates · adversarial review | GitHub Actions · Docker · Prometheus/Grafana · OpenTelemetry · uv |

---

<div align="center">

<sub>Every number above is committed as CSV/JSON in the referenced repo — run the repo's verification script and check for yourself.</sub>

**ammmanism@gmail.com** · [linkedin](https://linkedin.com/in/ammmanism) · [github](https://github.com/ammmanism)

</div>
