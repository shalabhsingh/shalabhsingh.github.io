---
layout: post
title: "Benchmarking Local LLM Performance on a MacBook"
excerpt: "vLLM-Metal vs Ollama on a 24 GB M4, four quantizations of Qwen3-8B, and HumanEval on Qwen3.5-9B. Ollama responds faster, vLLM-Metal generates faster, AWQ is a trap on Metal, and 4-bit is not 4-bit."
---

<style>
.entry table { width: 100%; border-collapse: collapse; margin: 1.5em 0; font-size: 0.88em; }
.entry table th, .entry table td { border: 1px solid #ddd; padding: 7px 10px; text-align: left; vertical-align: top; }
.entry table th { background: #f6f6f6; font-weight: 600; }
.entry table tbody tr:nth-child(even) { background: #fafafa; }
.entry .tbl { overflow-x: auto; -webkit-overflow-scrolling: touch; }
.entry .tbl table { min-width: 620px; }
.entry details { border: 1px solid #e2e2e2; border-left: 3px solid #999; border-radius: 3px; padding: 0 1em; margin: 1.6em 0; background: #fbfbfb; }
.entry details[open] { padding-bottom: 0.4em; }
.entry details > summary { cursor: pointer; font-weight: 600; padding: 0.7em 0; outline: none; }
.entry details > summary:hover { color: #000; }
.entry .note { border-left: 3px solid #4a90d9; background: #f4f8fc; padding: 0.9em 1.1em; margin: 1.6em 0; }
.entry .note p:last-child { margin-bottom: 0; }
.entry .note ul { margin-bottom: 0; }
</style>

My X feed has been full of people running Qwen3.6-27B on their laptops as a replacement for Claude Code or Codex. I wanted to try it too, but with one constraint most of those posts ignore: I still need to use my laptop while the model runs. On a 24 GB M4 MacBook I don't want to give an LLM more than ~16 GB. The editor, the browser and a couple of Docker containers need the rest. If a model needs more than that, I'd rather rent a cloud box.

The other reason was vLLM. It was built for serving on big NVIDIA machines, and it now has a [Metal plugin](https://github.com/vllm-project/vllm-metal) that runs on Macs. That puts it head to head with [Ollama](https://ollama.com/), which is what most people use locally, and I wanted to know which one to run.

So I benchmarked both engines on a 24 GB M4: four quantizations of Qwen3-8B, then Qwen3.5-9B on HumanEval to check that the fast configs aren't also the dumb ones. Everything (scripts, pinned versions, raw result JSONs) is at **[github.com/shalabhsingh/local-bench-mac](https://github.com/shalabhsingh/local-bench-mac)**, so you can run it on your own model and Mac.

<div class="note" markdown="1">
**TL;DR**

* Same model, same 4-bit width: vLLM-Metal generates **~1.8× faster** than Ollama (29.6 vs 16.5 tok/s). Ollama gets the first token out **~3.5× sooner** (158 vs 554 ms).
* On Apple Silicon, quantizing makes the model faster, not just smaller. BF16 → 4-bit took Qwen3-8B from 10.8 to **25.0 tok/s**.
* AWQ, the usual "better" 4-bit, ran at **7.4 tok/s** on Metal. That's 3.4× slower than plain MLX 4-bit, and slower than BF16.
* **4-bit is not 4-bit.** Ollama's `Q4_K_M` scored 90.9% on HumanEval, MLX 4-bit scored 86.6%. Same model, same bit width.
* What I run now: Qwen3.5-9B, 4-bit, on vLLM-Metal. If you don't want to read startup logs, use Ollama.
</div>

---

## Setup

<div class="tbl" markdown="1">

| Component | Version |
|-----------|---------|
| Hardware | Apple M4, 24 GB unified memory |
| OS | macOS (Darwin 25.6.0) |
| vLLM core | 0.27.1 (macOS arm64 wheel) |
| vllm-metal plugin | latest release at time of testing (MLX backend) |
| mlx-lm | 0.31.3 |
| Ollama | 0.33.3 |
| Python | 3.12 (native arm64) |

</div>

Pin your versions. vllm-metal is moving fast: the v0.1 → v0.2 release notes claim **83× better TTFT and 3.6× throughput** from a single attention-backend rewrite. Numbers from an unpinned setup won't mean much a month later. One caveat on mine: `install.sh` in the repo pins the vLLM core wheel at 0.27.1 but pulls the latest plugin release, so pin both if you want an exact reproduction.

### Installing vLLM-Metal

Use the [project's installer](https://github.com/vllm-project/vllm-metal). It gets the core wheel, the plugin and the prebuilt Metal kernels in one go:

```bash
curl -fsSL https://raw.githubusercontent.com/vllm-project/vllm-metal/main/install.sh | bash
source ~/.venv-vllm-metal/bin/activate
vllm --version
```

Two things will bite you if you skip them:

* Python has to be **native arm64 3.12**. A Rosetta/x86_64 Python isn't supported, and the error you get doesn't tell you that.
* You need Xcode Command Line Tools (`xcode-select --install`), because vLLM core compiles from source with `clang++`.

The Metal kernels ship prebuilt. If you install the plugin from a source checkout instead of a release wheel, you have to build them yourself, or the first request that hits paged attention dies with `Prebuilt native extension not found`. [`install.sh`](https://github.com/shalabhsingh/local-bench-mac/blob/main/install.sh) in my repo is the same flow with the core version pinned.

Ollama is the easy part:

```bash
brew install ollama
ollama serve
ollama pull qwen3:8b      # Q4_K_M, ~5 GB
ollama pull qwen3.5:9b    # Q4_K_M, ~6.6 GB
```

Ollama's default tags are `Q4_K_M`, llama.cpp's 4-bit GGUF format. Same bit width as MLX 4-bit, different algorithm. Keep that in mind for the HumanEval section.

---

## Picking the models

The original plan was Qwen3.6-27B, because that's what everyone on X was running for coding. At 4-bit the weights alone are ~16 GB. That leaves about 5 GB for KV cache, macOS (~3–4 GB) and everything else, and at the 8K–32K context a coding agent actually uses, you run out. It loads, but you can't work with it.

So I used two models instead.

**Qwen3-8B (dense) as the control.** This is the one I quantized four different ways. vllm-metal's [support matrix](https://github.com/vllm-project/vllm-metal/blob/main/docs/supported_models.md) lists dense Qwen3 as fully supported, including automatic prefix caching, on standard GQA paged attention. At 4-bit it's ~4.6 GB of weights, which leaves ~13 GB for KV cache. So memory pressure and experimental code paths don't muddy the quantization comparison.

**Qwen3.5-9B as the one I'd actually use.** Nobody would pick an 8B for coding today. Qwen3.5-9B is the biggest model I can run at 4-bit (~6 GB of weights) and still keep my editor, browser and a few containers open. Qwen's own benchmarks put it in the Qwen3-14B class for coding rather than the 8B class. I didn't verify that (I only measured HumanEval), so treat it as vendor-reported.

One catch with Qwen3.5: it's a hybrid architecture (SDPA + GDN linear attention), and the support matrix marks its prefix caching as 🔵 **experimental**. Prefix caching is exactly what a coding agent leans on, because it resends the same long system prompt and tool schema on every turn. So any conclusions about caching come from Qwen3-8B, and the 9B cache numbers are only indicative.

---

## BF16 doesn't fit

I started with unquantized BF16 weights (~16 GB) to get an upper bound. vLLM refused to start:

```
ValueError: Paged attention: not enough Metal memory for KV cache.
metal_limit=19.07GB, fraction=0.92, usable_metal=17.54GB,
model_memory=16.38GB, overhead=1.30GB, kv_budget=-0.13GB.
```

That error is the whole problem in one line. macOS and my open apps were holding ~5 GB of the 24 GB, so Metal could see 19.07 GB. vLLM uses 92% of that by default, so 17.54 GB. The weights are 16.38 GB, engine overhead is 1.30 GB, and the KV cache budget comes out **negative**.

There are three knobs, and I had to turn all of them as far as they go:

* `sudo purge` with every app closed, to keep `metal_limit` at 19.07 GB
* `VLLM_METAL_MEMORY_FRACTION=0.95` (+0.58 GB usable)
* `--max-model-len 4096` instead of 8192, which cuts engine overhead from 1.30 GB to 0.66 GB

That gets you `kv_budget=1.08GB`, or **7,296 tokens of KV cache**. A system prompt and one file read will fill it.

So BF16 is here as a data point, not something anyone should run on 24 GB. That's not vllm-metal's fault, the weights are just too big. The fix is quantization, which takes about 15 seconds:

```bash
mlx_lm.convert --hf-path ~/models/Qwen--Qwen3-8B \
  --mlx-path ~/models/Qwen3-8B-4bit-mlx -q --q-bits 4
```

Weights go from 16.38 to 4.61 GB and the KV budget from 1.08 to 12.81 GB. That's **86,880 cached tokens instead of 7,296**, 11.9× more usable context from one flag.

---

## Quantization on Metal: what works and what doesn't

Three schemes matter on this hardware. The main difference between them is what information they use to decide where the precision goes.

**MLX 8-bit and 4-bit** (`mlx_lm.convert --q-bits 8|4`) is round-to-nearest group quantization. The weight matrix is split into small contiguous groups. Each group gets a 16-bit scale and bias, and each weight is stored as an 8- or 4-bit integer offset from those. No calibration data and no forward passes, which is why it takes 15 seconds. Activations stay in BF16, so these are really **W8A16** and **W4A16**. At 8 bits the rounding error barely matters. At 4 bits you'd expect to start paying for it.

**AWQ W4A16** (activation-aware weight quantization) ends up at the same 4 bits, but uses more information to get there. It runs calibration data through the model, finds the input channels with large activations, and scales things so the weights that get multiplied by those activations keep more precision. It also leaves the most sensitive tensors in bfloat16 entirely. I used `q_group_size=128`, `zero_point=True` and the `GEMM` kernel. It takes 60–90 minutes of CPU time instead of 15 seconds.

Put simply, MLX rounds every weight to the nearest 4-bit value, and AWQ tries to spend its bits on the weights that actually move the output. On CUDA, AWQ is usually the better choice. On Metal it wasn't, as you'll see in the results.

**Ollama's `Q4_K_M`** is the third one, and the cross-engine comparison. It's llama.cpp's k-quant format: also 4-bit, also no calibration data, but with mixed per-group precision (the `_M` is the "medium" mix, which keeps some tensors at a higher bit width) and a more careful rounding scheme than MLX's.

### What doesn't work on Metal

Most quantization advice online assumes CUDA, and a lot of it doesn't carry over. I wish I'd known this before I started.

* **GPTQ** doesn't load in vllm-metal at all. Its inference path needs custom CUDA dequantization kernels, and there's no Metal version in vllm-metal or mlx-lm.
* **W4A8 and W8A8** don't do what the label says. The "A8" means quantizing activations to int8 at runtime, which only helps if the hardware has integer dot-product instructions (`dp4a`, IMMA). On Metal/MLX the activations stay BF16 whatever the checkpoint config says. You load a "W4A8" model and get W4A16 performance with a misleading label on it.
* **llm-compressor**, vLLM's official quantization toolkit, targets CUDA vLLM. Most of its output formats (GPTQ, W4A8, W8A8, FP8) don't map to the MLX backend. AWQ W4A16 is the exception, because mlx-lm can repack it.

What does work:

<div class="tbl" markdown="1">

| Scheme | Tool | What it does | vllm-metal |
|--------|------|--------------|-----------|
| BF16 | none | Full precision | ✅ (needs ~22 GB free) |
| MLX 8-bit | `mlx_lm.convert --q-bits 8` | Round-to-nearest, int8 weights, BF16 activations | ✅ |
| MLX 4-bit | `mlx_lm.convert --q-bits 4` | Round-to-nearest, int4 weights, BF16 activations | ✅ |
| AWQ W4A16 | AutoAWQ / llm-compressor | Calibrated int4, group size 128, BF16 activations | ✅ (via MLX repack) |
| GGUF `Q4_K_M` | llama.cpp / Ollama | K-quant grouping, mixed per-group precision | ✅ (via Ollama) |

</div>

So the experiment is: same BF16 source weights, same serving engine, four quantizations, plus Ollama's `Q4_K_M` at the same bit width as the cross-engine comparison. [`quantize.py`](https://github.com/shalabhsingh/local-bench-mac/blob/main/quantize.py) builds all the self-quantized checkpoints:

```bash
python quantize.py --method mlx4   # ~15s  → ~/models/Qwen3-8B-4bit-mlx
python quantize.py --method mlx8   # ~15s  → ~/models/Qwen3-8B-8bit-mlx
python quantize.py --method awq4   # 60–90 min, CPU
```

There's no AWQ 8-bit because AutoAWQ's GEMM kernel only does 4-bit. That's fair: AWQ exists to recover the quality you lose at 4 bits, and at 8 bits there isn't much left to recover.

<details markdown="1">
<summary>Getting AWQ to install on Apple Silicon (it took three tries)</summary>

AutoAWQ was deprecated in 2025 and folded into llm-compressor. It still works, it just warns on import.

**1. Build isolation can't find torch.**

```
ModuleNotFoundError: No module named 'torch'
```

The build subprocess doesn't see the venv. Fix: `pip install autoawq --no-build-isolation`.

**2. It depends on `triton`, which doesn't exist for Mac.**

```
autoawq 0.2.9 depends on triton
triton: no matching distributions available for your environment
ERROR: ResolutionImpossible
```

`triton` is CUDA-only, so this can never resolve. `pip install autoawq --no-deps` skips the resolver. What I didn't know was whether the CPU quantization path would call into triton at runtime. It doesn't. Calibration ran to the end and produced a valid checkpoint, so `--no-deps` is a real fix and not an error waiting to happen later.

**3. It tries to download the Pile for calibration.**

```
FileNotFoundError: Couldn't find 'mit-han-lab/pile-val-backup' on the Hub
```

Fix: pass `calib_data=` to `model.quantize()` as a list of strings. Working around this actually made the experiment better. AWQ protects the weights that light up on your calibration data, so calibrating a coding model on the Pile's generic text is the wrong choice anyway. `quantize.py` uses ~16 samples of real coding-agent traffic instead: implementations, SQL with joins, React hooks, Go HTTP handlers, TypeScript generics, plus debugging and code-review system prompts.

```python
model.quantize(tokenizer, quant_config={
    "zero_point": True, "q_group_size": 128,
    "w_bit": 4, "version": "GEMM",
}, calib_data=CALIB_DATA)
```

**One more patch after that.** AutoAWQ drops `rope_theta`, `rope_scaling` and `torch_dtype` from `config.json`, and mlx-lm needs them. `quantize.py` copies them back from the source config.

</details>

### AWQ 4-bit is 34% bigger than MLX 4-bit

The first surprise came before I sent a single request. AWQ 4-bit loads at **6.18 GB**, against 4.61 GB for MLX 4-bit at the same nominal bit width. The startup log says why:

```
AWQ load: aligned 147 non-quantized floating params to mlx.core.bfloat16
```

AWQ left 147 parameter tensors in bfloat16, typically the first and last layers and the most sensitive attention projections. That's the activation-aware part doing its job. But it costs memory, and that comes straight out of your context: KV budget drops from 12.81 to 10.48 GB, max cached tokens from 86,880 to 71,088.

It was also less stable. Every MLX config ran fine at `VLLM_METAL_MEMORY_FRACTION=0.95`. AWQ crashed mid-inference with a Metal OOM inside `mx.eval(logits_2d)`, because the bfloat16 tensors plus activation spikes pushed peak allocation past the `wired_limit=17.8GB` ceiling. It needed `0.90`. So when you read the results, remember AWQ ran at a lower memory fraction because it couldn't hold the same one. Also, vllm-metal documents its AWQ repack path as verified for Qwen2.5, Llama 3 and Mistral. Qwen3 isn't on that list, so some of what follows may be specific to this combination.

---

## What I measured

Three numbers, because these are the ones that decide whether a local coding agent is usable. [`bench.py`](https://github.com/shalabhsingh/local-bench-mac/blob/main/bench.py) and [`compare.py`](https://github.com/shalabhsingh/local-bench-mac/blob/main/compare.py) are plain standard-library Python hitting the OpenAI-compatible endpoint, so there's nothing to install to reproduce them.

**TTFT (time to first token).** Stream a chat completion and timestamp the first chunk with non-empty content. This is what makes inline or autocomplete-style use feel responsive or not.

**Throughput (tok/s).** Streamed content chunks over wall-clock time to the last token, at concurrency 1, `max_tokens=256`. One or two concurrent requests is what a local agent actually sends. High-batch server throughput is a different benchmark for a different machine.

**Prefix-cache speedup.** Coding agents resend a long system prompt and tool schema on every call, so reusing the KV cache for that prefix is where latency wins should come from. Neither engine exposes a cache hit rate over the API, so I measure it indirectly: send a ~500-token coding-agent system prompt, send it again, and report `first_TTFT / second_TTFT`. Above 1.0 means the second call was faster.

```python
SYSTEM_PROMPT = """You are an expert software engineer assistant...
Tool: read_file / write_file / bash / search_code
  <full parameter schemas>
"""  # ~500 tokens, resent on every call; this is the prefix under test
```

Be careful with that cache number, because it's a proxy and not a direct measurement. It's a TTFT ratio, so anything that moves TTFT moves it. And the two scripts measure it differently. `bench.py` (all the Qwen3-8B rows) pairs the same system prompt with a *different* user question each time, so after the first pair both calls are partial cache hits and the ratio partly reflects differences in prompt length. `compare.py` (the Qwen3.5-9B rows) sends exactly the same prompt twice, which is the cleaner test. **Compare cache numbers within a model, not across the two groups.**

```bash
# single vllm config; memory figures come from the serve log
python bench.py --config "4bit-MLX" --runs 5 \
  --model-memory-gb 4.61 --kv-budget-gb 12.81 --max-tokens-cached 86880

# cross-engine at matched quant
python compare.py --engine vllm   --model /path/to/model --config "qwen3.5-9b-vllm"
python compare.py --engine ollama --model qwen3.5:9b     --config "qwen3.5-9b-ollama"
```

Memory numbers come from the serve log on purpose: `model_memory`, `kv_budget` and `max_tokens_cached` are what vLLM actually allocated. On unified memory, process RSS doesn't tell you much, since the split between "GPU memory" and "process memory" is mostly fictional. Every [results JSON](https://github.com/shalabhsingh/local-bench-mac/tree/main/results) stores these next to the timings and the engine version.

---

## Results

### Memory

<div class="tbl" markdown="1">

| Model | Quant | Weights | KV budget | Max cached tokens |
|-------|-------|---------|-----------|-------------------|
| Qwen3-8B | BF16 | 16.38 GB | 1.08 GB | 7,296 |
| Qwen3-8B | MLX 8-bit | 8.70 GB | 8.71 GB | 59,072 |
| Qwen3-8B | MLX 4-bit | 4.61 GB | 12.81 GB | 86,880 |
| Qwen3-8B | AWQ 4-bit | 6.18 GB | 10.48 GB | 71,088 |
| Qwen3.5-9B | MLX 4-bit | ~5.95 GB | - | - |

</div>

### Speed and quality

All runs: M4 24 GB, prefix caching on, concurrency 1. TTFT and throughput are medians over five timed runs. When the first request to a freshly started vLLM server carried several seconds of engine warm-up, I dropped it as an outlier. Per-run timings for every config are in the [results JSONs](https://github.com/shalabhsingh/local-bench-mac/tree/main/results) if you want to check my medians.

<div class="tbl" markdown="1">

| Model | Engine | Quant | TTFT | tok/s | Cache | HumanEval | HumanEval+ |
|-------|--------|-------|------|-------|-------|-----------|------------|
| Qwen3-8B | vLLM | BF16 | 349 ms | 10.8 | 1.43× | - | - |
| Qwen3-8B | vLLM | MLX 8-bit | 390 ms | 17.8 | 1.12× | - | - |
| Qwen3-8B | vLLM | MLX 4-bit | 348 ms | 25.0 | 0.80× | - | - |
| Qwen3-8B | vLLM | AWQ 4-bit | 463 ms | 7.4 | 0.79× | - | - |
| Qwen3-8B | Ollama | `Q4_K_M` | **95 ms** | 21.3 | 0.67× | - | - |
| Qwen3.5-9B | Ollama | `Q4_K_M` | 158 ms | 16.5 | 1.31× | **90.9%** | **87.2%** |
| Qwen3.5-9B | vLLM | MLX 4-bit | 554 ms | **29.6** | 1.53× | 86.6% | 82.3% |

</div>

### Quantization makes it faster, not just smaller

BF16 → 8-bit → 4-bit runs at 10.8 → 17.8 → 25.0 tok/s, 2.3× from top to bottom. That makes sense once you remember that single-stream decoding on Apple Silicon is memory-bandwidth bound: every token needs the full set of weights streamed through memory. Cut the weights to a quarter and you roughly double the tokens per second. On this hardware quantization is the biggest lever you have, and it saves memory and adds speed at the same time.

### AWQ is the wrong choice on Metal

7.4 tok/s. That's 3.4× *slower* than MLX 4-bit at the same bit width, and slower than BF16. As far as I can tell there are two reasons. First, those 147 bfloat16 tensors don't go through the fast int4 matmul path, so every forward pass has to deal with mixed precision. Second, AWQ's group layout (128-element groups, interleaved zero-points) was designed around CUDA integer dot-products. mlx-lm's repack lets it *load*, but it doesn't make it native to MLX's contiguous-block layout. So you're not trading speed for quality here, the format just doesn't fit the hardware. "Use AWQ, it's the better algorithm" is good advice on an A100 and bad advice on a Mac.

### vLLM generates faster

Same Qwen3.5-9B, same 4-bit width: 29.6 vs 16.5 tok/s, almost 1.8×. On Qwen3-8B the gap is smaller (25.0 vs 21.3), but vLLM was ahead in every pairing. The MLX backend's matmuls are well tuned for this hardware, and llama.cpp's Metal backend isn't there yet.

### Ollama responds faster

95 ms vs 348 ms on Qwen3-8B, 158 ms vs 554 ms on Qwen3.5-9B. This is overhead in the request path, not compute. vLLM's TTFT is mostly KV allocation and chunked-prefill scheduling (`max_num_batched_tokens=2048`). That machinery exists to keep latency bounded when you're batching lots of requests. At concurrency 1 you pay for it and get nothing back.

### Prefix caching helps, but not much at concurrency 1

BF16's 1.43× is the cleanest number in the set (per-pair ratios between 1.37 and 1.46, tight enough to trust). Qwen3.5-9B on vLLM shows 1.53× on the stricter identical-prompt test. Ollama is inconsistent: 1.31× on the 9B but 0.67× on Qwen3-8B, where resending the prompt made it *slower*. The sub-1.0 numbers in the MLX 4-bit and AWQ rows are mostly the methodology issue I described above, not a broken cache. For a single user, prefix caching gives you about 1.3–1.5× on TTFT when it works, and it's not what decides which engine to use.

---

## Quality: HumanEval

Speed is only half of it. The whole point of 4-bit is trading some accuracy for memory, and if you don't measure the accuracy you're just admiring fast wrong answers.

First, a mistake I made. I wrote my own HumanEval harness and it scored Qwen3.5-9B at 20%. Four out of five failures were `IndentationError`. The model was writing a correct function body, and my code was gluing it onto the prompt's signature at the wrong indent level. I was benchmarking my own string handling. If your failures are syntax errors and not assertion failures, check your harness before you blame the model. [`eval_quality.py`](https://github.com/shalabhsingh/local-bench-mac/blob/main/eval_quality.py) is still in the repo for reference, but use evalplus.

[evalplus](https://github.com/evalplus/evalplus) is the reference implementation for HumanEval and HumanEval+. HumanEval+ has about 80× more test cases, which catches solutions that pass the original tests by luck. It works with any OpenAI-compatible endpoint, so it covers both engines.

```bash
python -m evalplus.evaluate --model "/path/to/model" --dataset humaneval \
  --backend openai --base-url http://localhost:8000/v1 --greedy
```

<details markdown="1">
<summary>Three evalplus fixes you'll need on macOS (not scripted yet)</summary>

**The dataset download fails on a restricted network.** `huggingface.co` was blocked for me, `datasets-server.huggingface.co` returned 422, and GitHub's release CDN (`objects.githubusercontent.com`) returned 502. Get `HumanEvalPlus.jsonl.gz` some other way and put it in place by hand:

```bash
mkdir -p ~/Library/Caches/evalplus
gunzip -c HumanEvalPlus.jsonl.gz > ~/Library/Caches/evalplus/HumanEvalPlus-v0.1.10.jsonl
```

**The sandbox breaks on macOS.** `reliability_guard` calls `resource.setrlimit(RLIMIT_AS, ...)`, which raises `ValueError: current limit exceeds maximum limit` on Darwin. Wrap those calls in `try/except` in `evalplus/eval/utils.py`. The memory sandbox is only advisory on macOS anyway.

**The default token budget quietly halves your score.** evalplus defaults to `max_new_tokens=768`, which isn't enough for a thinking-mode model. Reasoning tokens eat the budget and completions get cut off mid-function. Patch `evalplus/provider/base.py` to 2048 before running.

</details>

**Qwen3.5-9B, all 164 problems, greedy decoding:**

<div class="tbl" markdown="1">

| Engine | Quant | HumanEval pass@1 | HumanEval+ pass@1 | Δ |
|--------|-------|------------------|-------------------|---|
| Ollama | `Q4_K_M` | **90.9%** (149/164) | **87.2%** (143/164) | −3.7 pp |
| vLLM | MLX 4-bit | 86.6% (142/164) | 82.3% (135/164) | −4.3 pp |

</div>

I didn't expect this one, and it complicates the speed results: **4-bit is not 4-bit.** Same model, same nominal bit width, 4.3 points apart on HumanEval and 4.9 on HumanEval+. That's seven problems one quantization solves and the other doesn't. The difference is the algorithm. `Q4_K_M` uses mixed per-group precision to keep error down across groups, while MLX rounds each group on its own with no error feedback. So the 15-second MLX conversion isn't free after all. It costs you about 4 points of HumanEval.

The good news is in the other column. The HumanEval → HumanEval+ drop is only 3.7–4.3 points for both engines, where 10–15 is more typical. Models that pass the base tests by pattern-matching fall much harder on the extended suite, so these solutions are mostly correct, not lucky.

---

## So which engine should you use?

Ollama wins on latency and vLLM-Metal wins on throughput, so it depends on how you actually use a local model. For me that's one to five sessions doing medium-sized tasks: a few agent turns, a few hundred to a few thousand output tokens each, sometimes two things at once. In that setting throughput is what you feel. A 500-token completion takes ~17 s on vLLM-Metal and ~30 s on Ollama, and the extra 400 ms of TTFT gets lost in that. Ollama's latency advantage only really pays off for short 20–30 token inline suggestions, and that's not where most of my time goes.

So on the numbers, vLLM-Metal is the better engine for this workload. But getting it to a working config took real effort: working out `metal_limit` vs memory fraction vs context length to find a KV budget that fit, finding out AWQ needs 0.90 where MLX is fine at 0.95, copying a missing `chat_template` over from a sibling tokenizer config, and working around a CDN that kept truncating shards. None of it is hard, but all of it assumes you know what a KV cache is and don't mind reading a startup log. With Ollama you run `ollama pull` and it works.

Model coverage is the other cost. Ollama runs pretty much anything that has a GGUF build. vllm-metal has a specific [support matrix](https://github.com/vllm-project/vllm-metal/blob/main/docs/supported_models.md), and features vary within it (Qwen3.5's prefix caching is still experimental). The list is growing fast, but on any given day the model you want might not be on it, or might have the one feature you care about marked 🔵.

So there isn't one winner:

* **If you're comfortable with the setup and your model is on the supported list, use vLLM-Metal.** You get ~1.8× the throughput, a prefix cache built for the way coding agents resend the same system prompt, and room to grow.
* **If you just want a local model that works, use Ollama.** You give up throughput and get back setup time, wider model coverage, much better TTFT and, as it turns out, better 4-bit weights.

What I run day to day: **Qwen3.5-9B at 4-bit on vLLM-Metal**, `--max-model-len 32768`, ~6 GB of weights, with the editor and browser still open. Skip AWQ on Metal, skip BF16 at this memory size, and skip MLX 8-bit unless you have a specific reason. Compared to 4-bit it costs 4 GB more of weights and 7 tok/s, and I don't have a quality measurement showing it buys anything back.

---

## What this doesn't cover

This post stops at the serving layer: one model, one engine, an OpenAI-compatible endpoint. Getting something that feels like Claude Code on top of it (tool calling, file edits, a multi-turn agent loop) is the next layer up, and harnesses like DeepSeek's agent harness and other open tool-calling scaffolds can drive a local endpoint that way. That's worth building on top of these numbers, but it's out of scope here. What I wanted to figure out was which endpoint to put underneath.

---

## Run it on your own model and Mac

Nothing here is specific to Qwen or to a 24 GB M4. This is the order I'd go in.

**1. Check whether your model is supported, and how.** Look it up in [`docs/supported_models.md`](https://github.com/vllm-project/vllm-metal/blob/main/docs/supported_models.md). You want ✅ in both the support column and the *Automatic Prefix Cache* column. A 🔵 in the cache column means your cache numbers are indicative at best, which is the same caveat I have for Qwen3.5-9B.

**2. Do the memory math before you download anything.** Two estimates tell you whether a config can work:

```
weights    ≈ params × bits/8          # 8B at 4-bit ≈ 4.5 GB; at 8-bit ≈ 8.7 GB
kv_budget  ≈ metal_limit × fraction − weights − overhead
```

`metal_limit` is roughly your total RAM minus what macOS and your apps are holding (~5 GB for me with a normal set of apps open). `overhead` was 0.66–1.45 GB across my configs and grows with `--max-model-len`. Then convert the budget into tokens. This part is exact, so it's worth doing yourself:

```
bytes per token = 2 (K and V) × layers × kv_heads × head_dim × 2 bytes
```

For Qwen3-8B that's 2 × 36 × 8 × 128 × 2 = **147,456 bytes ≈ 144 KiB per token**, so a 12.81 GB budget is 86,880 tokens, which matches the serve log exactly. Note that this doesn't depend on weight quantization. The KV cache stays 16-bit however much you squeeze the weights. If the context you need is bigger than your budget, quantize harder or lower `--max-model-len` *before* you spend an hour downloading.

**3. Get the weights.** [`download_model.py`](https://github.com/shalabhsingh/local-bench-mac/blob/main/download_model.py) pulls from ModelScope (useful when `huggingface.co` is blocked) with a browser User-Agent, parallel shards, resume, and retry on disconnect. That CDN drops connections mid-transfer all the time.

<details markdown="1">
<summary>Two model-side traps to know about before you debug them</summary>

**A truncated shard looks like a loader bug.** If you see this, don't debug the loader. Delete that shard and download it again:

```
RuntimeError: [load_safetensors] Tensor '...embed_tokens.biases'
invalid data offsets (5016729984, 5048514944) exceeding the size of the file.
```

`download_model.py` retries and resumes, but it checks whether a file is complete by comparing it against a `HEAD` request. When those `HEAD` requests also get dropped, it falls back to "exists, size unknown, assuming complete" and keeps a truncated file. If a shard fails to load, delete it and rerun.

**A missing `chat_template` gives you an HTTP 400, not a clear error.** Some community MLX uploads leave the field out entirely, and you get:

```
"As of transformers v4.44, default chat template is no longer allowed"
```

Copy it over from a model in the same tokenizer family:

```python
dst['chat_template'] = src['chat_template']  # e.g. from Qwen--Qwen3-8B/tokenizer_config.json
```

</details>

**4. Quantize from one source checkpoint.** If you're comparing algorithms, they all have to start from the same weights, otherwise you're not measuring the algorithm. `python quantize.py --method mlx4|mlx8|awq4`.

**5. Serve, and read the startup log.** The `Paged attention memory breakdown` line tells you whether your math in step 2 was right, and gives you the three numbers to pass to the benchmark:

```bash
VLLM_METAL_MEMORY_FRACTION=0.95 vllm serve ~/models/<your-model> \
  --max-model-len 32768 --enable-prefix-caching
```

**6. Benchmark, then measure quality.** Edit `CODING_QUESTIONS` and `SYSTEM_PROMPT` in `bench.py` so they look like your actual workload. The prefix-cache result in particular only means something if the system prompt is as long as yours really is.

```bash
python bench.py --config "<label>" --runs 5 \
  --model-memory-gb <from log> --kv-budget-gb <from log> --max-tokens-cached <from log>
python compare.py --engine ollama --model <tag> --config "<label>-ollama"
python -m evalplus.evaluate --model "<tag>" --dataset humaneval \
  --backend openai --base-url http://localhost:11434/v1 --greedy
```

Every run writes a JSON to `results/` with the engine version, model path, memory breakdown and every individual timing, not just the median. Given how fast this stack is changing, I expect a vllm-metal release in the next few months to move these numbers, and when it does you'll be able to see exactly which part moved.

Full setup instructions, script reference and raw data: **[github.com/shalabhsingh/local-bench-mac](https://github.com/shalabhsingh/local-bench-mac)**.

---

If you're running models locally, working on inference, or getting different numbers on other Apple Silicon, I'd like to hear about it. Reach me on [X](https://x.com/shalabh__singh) or [LinkedIn](https://www.linkedin.com/in/shalabh-singh/).
