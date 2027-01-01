# Moltra — Environment Flag Reference

Every `getenv()` call in `src/` and `foundry/` is listed here. Flags are
grouped by prefix. All flags are **process-constant** unless noted: they are
read once into a static cache on first call and never re-read.

---

## QWEN35\_\* — Qwen3.5-MoE model flags

### Core KV / context window

| Flag | Values | Default | Parse | Effect | Source |
|------|--------|---------|-------|--------|--------|
| `QWEN35_KV_Q4` | `0` or anything | ON | `env[0]=='0'` disables | KV-cache format: Q4\_0 (~4–7× smaller) vs fp32. Default changed to ON (B1). **Only `=0` disables.** | `qwen35moe_forward.c:51`, `engine.c:430` |
| `QWEN35_MAX_SEQ` | integer | `4096` | `atoi`, clamped `[16, 262144]` | KV-window size per attention layer. Memory scales linearly. Ceiling `PN_QWEN35MOE_MAX_SEQ_CAP=262144`. | `qwen35moe_forward.c:81`, `qwen35moe_forward_cuda.c:621`, `engine.c:454` |
| `QWEN35_KV_Q4_WIN` | integer 0–256 | `128` | `atoi`, clamped `[0, 256]` | fp16 recent-window exemption size inside the Q4 KV cache. `0` disables the window (pure Q4). | `qwen35moe_kv_q4.h:54` |
| `QWEN35_KV_Q4_SINK` | integer 0–8 | `4` | `atoi`, clamped `[0, 8]` | fp16 attention-sink prefix kept exempt from Q4 quantization. | `qwen35moe_kv_q4.h:67` |

### GPU placement / split

| Flag | Values | Default | Parse | Effect | Source |
|------|--------|---------|-------|--------|--------|
| `QWEN35_GPU_SPLIT_LAYER` | integer | `40` (`GPU_DIE_SPLIT_LAYER`) | `atoi`, must be `>0`; ignored when explicit 1-die placement | Layer boundary between die A and die B. Layers `[0, split)` → die A; `[split, n_layer)` → die B. Ignored when explicit single-die placement is authoritative. | `qwen35moe_forward_cuda.c:702` |
| `QWEN35_GPU_DIE_A` | integer (CUDA ordinal) | `0` | `atoi` | Die A CUDA device ordinal. Superseded by explicit `--dies` placement (warning printed). | `qwen35moe_forward_cuda.c:732` |
| `QWEN35_GPU_DIE_B` | integer (CUDA ordinal) | `1` | `atoi` | Die B CUDA device ordinal. Same supersession rule as `QWEN35_GPU_DIE_A`. | `qwen35moe_forward_cuda.c:733` |
| `QWEN35_GPU_MAX_LAYERS` | integer | unset (= all layers) | `atoi`, must be `>0` | Single-die only: upload/validate only the first N global layers. Ignored in 2-die mode. Also disables async scheduling (`QWEN35_ASYNC_SCHED`). | `qwen35moe_forward_cuda.c:1407`, `7164` |
| `QWEN35_GPU_BARSWAP` | any | unset | presence check (`== NULL` → small-BAR) | Legacy barswap (single MMIO slot) vs small-BAR mode (all dies live). Default is small-BAR (no barswap). Set to any non-empty value to restore the old barswap 2-die path. | `qwen35moe_forward_cuda.c:1416` |
| `QWEN35_DROP_WEIGHTS` | `0` or unset | unset (= drop) | `env[0]=='0'` opts out | After GPU upload, call `madvise(MADV_DONTNEED)` on the host weight mmap to free its page cache (~15 GB for a 35B MoE). **On by default** (qwen35 and llama CUDA paths); `=0` keeps the pages for host-fallback debugging. Host-fallback matvec refaults clean pages from disk. | `qwen35moe_forward_cuda.c:1935`, `llama_forward_cuda.c:211` |

### Batched decode (C3 scheduler)

| Flag | Values | Default | Parse | Effect | Source |
|------|--------|---------|-------|--------|--------|
| `QWEN35_BATCH_SLOTS` | `1` or anything | OFF | **`env[0]=='1'`** — only the character `'1'` enables | **Enable** multi-user batched decode. Any other value (including `=8`, `=4`, `=on`) silently keeps batching OFF. | `batch_sched.c:51` |
| `QWEN35_BS_STATS` | `1` or anything | OFF | `env[0]=='1'` | Print per-step driver timing to stderr (M6 instrumentation). | `batch_sched.c:110` |
| `QWEN35_BS_DRIVER_SAMPLE` | `0` or anything | ON | `env[0]=='0'` disables | In-driver sampling (default ON). Set `=0` to restore legacy owner-side lockstep (each request thread samples its own token). | `batch_sched.c:651` |
| `BS_QUEUE_DEPTH` | integer `>0` | `32` | `atoi` | Per-model overflow queue depth (D1). Requests queue here when all slots are busy before getting 429. | `batch_sched.c:725` |
| `QWEN35_BS_PREFILL_BATCH` | `0` or anything | ON | `env[0]=='0'` disables | Enable batched prefill (one GPU pass per chunk, ~2× vs token-by-token). `=0` restores the sequential token loop. | `serve_generation.c:471` |
| `QWEN35_BS_PREFILL_CHUNK` | integer `>=0` | `128` | `atoi`; `<0` → 0 | Prefill chunk size in tokens. `0` = entire prompt in one pass (unbounded scratch). | `serve_generation.c:482` |

### Logits / sampling

| Flag | Values | Default | Parse | Effect | Source |
|------|--------|---------|-------|--------|--------|
| `QWEN35_GPU_FULL_LOGITS` | any | unset | presence check | Force full n\_vocab (248K) D2H logits copy per token. **Serve refuses to start if this is set** — it cripples batched decode throughput (K×992 KB/step over host link). Debug/eval only. | `serve_command.c:279`, `qwen35moe_forward_cuda.c:2747` |
| `QWEN35_GPU_TOPK` | integer 0–256 | `40` | `atoi`, clamped `[0, FC_TOPK_MAX=256]` | On-die top-K reduction before D2H. `0` or forced by `QWEN35_GPU_FULL_LOGITS` → full copy. | `qwen35moe_forward_cuda.c:2751` |

### CUDA-graph / fusion

| Flag | Values | Default | Parse | Effect | Source |
|------|--------|---------|-------|--------|--------|
| `QWEN35_GRAPH` | `0` or anything | ON | `env[0]=='0'` disables | Master gate for CUDA-graph replay of SSM layers. Disabling also disables `QWEN35_GRAPH_FULL` and `QWEN35_GRAPH_SLOTS`. | `qwen35moe_forward_cuda.c:1899` |
| `QWEN35_GRAPH_FULL` | `0` or anything | ON | `env[0]=='0'` disables | Full-step segment graphs (C1): capture every layer of a die segment (SSM+attention interleaved) into one graph, replay with one `cuGraphLaunch`. Requires `QWEN35_GRAPH`. | `qwen35moe_forward_cuda.c:1916` |
| `QWEN35_GRAPH_SLOTS` | `0` or anything | ON | `env[0]=='0'` disables | Per-SSM-layer graphs on the batched-decode (slots) path (L9). Sub-gate of `QWEN35_GRAPH`. Attention layers stay direct. | `qwen35moe_forward_cuda.c:1931` |
| `QWEN35_GRAPH_CAPTURE_FAIL_INJECT` | int N | `0` (off) | `atoi(env)` | **Test only.** Forces the first N capture attempts of EVERY graph slot to be treated as failures, so the bounded-retry path can be exercised on real hardware. `N < 5` exercises recovery, `N >= 5` exercises the permanent give-up. Never set on a serving process. | `gpu_graph_capture_tracker.c:pn_graph_capture_inject_failures` |
| `QWEN35_FUSE` | hex bitmask | `0x3F` (all on) | `strtol(env, NULL, 0)` (hex/decimal) | Fusion-site bitmask: bit0=ssm proj4, bit1=ssm out+res, bit2=attn qkv, bit3=attn norm+rope, bit4=moe pre, bit5=moe post. Set specific bits `=0` to bisect regressions. | `qwen35moe_forward_cuda.c:1887` |

### Flash attention

| Flag | Values | Default | Parse | Effect | Source |
|------|--------|---------|-------|--------|--------|
| `QWEN35_FLASH` | `0` or anything | ON | `env[0]=='0'` disables | Flash attention for batched prefill. NOT bit-exact vs host softmax (~1e-6 relative drift). `=0` restores host-softmax path. | `qwen35moe_forward_cuda.c:3257` |
| `QWEN35_FLASH_DECODE` | `0` or anything | ON | `env[0]=='0'` disables | Flash attention for single-token decode. `=0` restores host-softmax decode path. | `qwen35moe_forward_cuda.c:3406` |
| `QWEN35_FLASH_DECODE_KPS` | integer `>=16` | `128` (`256` when the split cap is `<=32`) | `atoi`, floor 16 | Keys per decode split. Unset, it follows the split cap so `QWEN35_FLASH_DECODE_SPLIT_MAX=32` restores the old pair exactly. | `pn_qwen35_decode_split.h` |
| `QWEN35_FLASH_DECODE_SPLIT_MAX` | integer `1..256` | `64` | `atoi`, clamped | Cap on decode flash splits (single, slots and verify paths). Default 64 runs 64 splits of 128 keys at depth (1 slot at 32k +9.7%, 8k/14k +2-4%, 4 slots flat). The partials merge in a different order than cap 32, so output is not byte-identical to it. `=32` restores the previous behaviour exactly. | `pn_qwen35_decode_split.h` |
| `QWEN35_FLASH_SLOTS` | `0` or anything | ON | `env[0]=='0'` disables | Flash attention on the batched-decode (slots) path (L7). `=0` → host-softmax slots path. | `qwen35moe_forward_cuda.c:4917` |
| `QWEN35_ATTN_WINDOW` | integer `>0` | `0` (full) | `strtol` | StreamingLLM sliding-window attention recent-window size. `0`/unset = full attention. Applies to all 10 global attention layers. | `qwen35moe_forward_cuda.c:3272` |
| `QWEN35_ATTN_SINK` | integer `>=0` | `4` | `strtol` | StreamingLLM attention-sink prefix size (used with `QWEN35_ATTN_WINDOW`). | `qwen35moe_forward_cuda.c:3283` |

### 2-die pipeline / threading

| Flag | Values | Default | Parse | Effect | Source |
|------|--------|---------|-------|--------|--------|
| `QWEN35_ASYNC_SCHED` | `0` or anything | ON | `env[0]=='0'` disables | Non-blocking async dispatch for single-token decode (C2). `=0` restores fully synchronous path. Automatically disabled when `QWEN35_GPU_MAX_LAYERS` is set or LM head needs host fallback. | `qwen35moe_forward_cuda.c:7074` |
| `QWEN35_ASYNC_KVMIRROR` | any non-`0` | OFF | `env[0] && env[0]!='0'` | Defer host-KV-mirror stores in batched decode (L8). Experimental. | `qwen35moe_forward_cuda.c:5017` |
| `QWEN35_TWO_THREAD` | any non-`0` | OFF | `env[0] && env[0]!='0'` | Two-die two-thread decode (small-BAR, 2 dies, nslots≥1). | `qwen35moe_forward_cuda.c:5965` |
| `QWEN35_DIE_PIPELINE` | any non-`0` | OFF | `env[0] && env[0]!='0'` | Software-pipeline two batch groups across the die pair so both dies compute simultaneously (L5). Requires 2 dies + grouped MoE + nslots≥2. | `qwen35moe_forward_cuda.c:5979` |
| `QWEN35_VOCAB_SPLIT` | any non-`0` | OFF | `env[0] && env[0]!='0'` | Split LM head across 2 dies (T3). Only useful in 2-die non-barswap mode with peer access. | `qwen35moe_forward_cuda.c:5991` |
| `QWEN35_TP_HEAD_SPLIT` | `0` to disable | ON | `env[0]!='0'` | Under TP (4 dies), split the LM head's vocab rows across stage 1's two dies: die 2 runs the final norm on its own replica of the rows and the top half, the head die the bottom half, then pulls die 2's half into place. Exact (same dot products, same bytes). Costs die 2 half the head's weights. | `qwen35moe_forward_cuda.c` `tp_head_split_on` |
| `QWEN35_TP_HEAD_SPLIT_MAX_N` | integer `>=1` | `3` | `atoi`, floor 1 | Widest head (rows) the TP head split takes; wider runs the full head on the head die. At 4 rows die 2 hit HW-slowdown bursts on a K80. | `qwen35moe_forward_cuda.c` `tp_head_split_max_n` |

### SSM

| Flag | Values | Default | Parse | Effect | Source |
|------|--------|---------|-------|--------|--------|
| `QWEN35_SSM_2PASS` | any non-`0` | OFF | `env[0] && env[0]!='0'` | Route SSM recurrence to fused-reduction (2-pass) kernel: one LDS sweep, 3×S shared, slightly lossy by reassociation. Default OFF (bit-exact baseline). | `foundry/cuda/fc_cuda.c:3375` |

### Debug / profiling

| Flag | Values | Default | Parse | Effect | Source |
|------|--------|---------|-------|--------|--------|
| `QWEN35_DEBUG` | any | unset | presence check | Enable per-layer activation dumps to stderr. Also forces full-logits D2H (`gpu_topk_k()` returns 0). | `qwen35moe_forward.c:106`, `qwen35moe_forward_cuda.c:991` |
| `QWEN35_PROF` | any | unset | presence check | Per-token wall-clock profiler: accumulates matvec time by quant type and forward phase, printed per token. Adds `fc_sync` around timed ops. | `qwen35moe_forward_cuda.c:794` |
| `QWEN35_SPROF` | any | unset | presence check | Per-step batch-decode profiler: phase breakdown printed per step, cumulative summary every 10 steps. | `qwen35moe_forward_cuda.c:930` |

---

## PN\_\* — Moltra server / memory flags

| Flag | Values | Default | Parse | Effect | Source |
|------|--------|---------|-------|--------|--------|
| `PN_AUDIO_MAX_BYTES` | integer (bytes) | `26214400` (25 MB) | `strtoull`; 0 or unparseable = default | Largest audio file `POST /v1/audio/transcriptions` takes (413 past it). | `openai_audio.c` |
| `PN_AUDIO_SESSION_IDLE_S` | seconds (> 0) | `60` | `atof` per request; 0 or unparseable = default | A live transcription session (`/v1/audio/transcriptions/sessions`) with no request for this long is dropped. | `openai_audio_stream.c` |
| `PN_FRAMES_QUEUE_MAX` | integer 0-256 | `8` | `strtol`; negative or unparseable = default, over 256 = 256 | Requests that may wait per model on `POST /v1/frames/interpolations` beyond the one running (429 past it). | `openai_frames.c` |
| `PN_THREADS` | integer | `0` (auto) | `atoi` | CPU thread-pool size for `USE_THREADS` builds. `0` = auto-detect. | `engine.c:772` |
| `PN_ASR_TRACE` | any value | unset | `getenv` per pass | Qwen3-ASR logs one line per pass (live re-decodes and the finish): audio seconds, audio rows and how many the cache kept, prompt rows, prefill rows and ms, encode ms, tokens decoded and ms per token. | `qwen3_asr.c` |
| `PN_ASR_FINISH` | `live`, `offline` | unset (exact) | `getenv` per pass and at the finish | How a dictation session finishes. Unset (exact): the offline text (of the audio to the last pass when the end is quiet, made during that quiet), the live passes checking their prefix and the finish checking the live text as a draft in batched passes. `live`: the live text (the last pass's when the audio after it is quiet, else one more pass with the next prefix); streaming WER (test-other-500 4.17 % vs 3.62 %). `offline`: the plain offline decode. | `qwen3_asr_stream.c` |
| `PN_ASR_CUDA_GEMM` | `nx` | unset (cuBLAS SGEMM) | read when the CUDA encoder op table is made | Qwen3-ASR encoder linear layers on a CUDA die: by default f32 weight copies and cuBLAS SGEMM; `nx` runs the weight type's batched matvec (no f32 copies, bit-exact per row). | `qwen3_asr_ops_cuda.c` |
| `PN_LLAMA_CUDA_PREFILL_GEMM` | integer ≥ 0 | `8` | `atoi` per prefill; negative = default | Single-die CUDA dense prefill: a chunk of at least this many rows runs its F32 / BF16 projections through cuBLAS SGEMM (a BF16 weight widened to f32 into one scratch the size of the largest projection); `0` keeps the batched matvec (bit-exact per row) everywhere. | `llama_cuda_prefill.c` |
| `PN_ASYNC_POLL_US` | integer 50–20000 | `500` | `atol`, clamped `[50, 20000]` | Async step poll interval in microseconds (exponential backoff up to this cap). | `serve_generation.c:422` |
| `PN_HOST_RESERVE_BYTES` | integer (bytes) | `max(1 GiB, 15% × MemTotal)` | `strtoull` | Override host RAM reserve held off-limits for admission. Values ≤0 or unparseable fall back to the formula. | `pn_memwatch.c:62` |
| `PN_DIE_RESERVE_BYTES` | integer (bytes) | `1073741824` (1 GiB) | `strtoull` | Override per-die VRAM reserve subtracted from each die's reported total before scheduling. | `pn_memwatch.c:72` |
| `PN_PSI_FULL_REJECT` | float (percent) | `15.0` | `strtod`; values ≤0 ignored | PSI-full avg10 threshold (% wall time) at/above which admission rejects new requests as CRITICAL. | `pn_memwatch.c:78` |
| `PN_LADDER_DISABLE` | any non-`0` | unset (enabled) | `env[0] && env[0]!='0'` | Disable the reactive degradation ladder entirely. The plan mirrors the config at all pressure levels. | `pn_ladder.c:21` |
| `PN_LOAD_SPIKE_BYTES` | integer (bytes) | `2516582400` (~2.4 GB) | `strtoull`; ≤0 falls back to default | Host anon RSS budget for GPU-upload transient (measured on a Tesla K80 host: ~2.4 GB for ~55 s). Admission checks this before starting a load. | `pn_admission.c:280` |
| `PN_VLM_DEBUG` | any | unset | presence check | Print top-3 logits + sampled token for the first 6 steps. Diagnoses empty VLM output. | `engine.c:1686` |
| `PN_STREAM_INCLUDE_USAGE` | `1` | unset (off) | `env[0]=='1'`, read per request | Same as `serve --stream-include-usage`: a streaming request that did not set `stream_options.include_usage` still ends with the usage chunk. An explicit `include_usage:false` in the request wins. | `openai_chat.c:oai_stream_include_usage_default` |
| `PN_GPU_PREFILL` | any | unset | presence check | (llama/Metal) Upload Q4\_K decoder weights + run prefill GEMMs on the GPU. Off by default (measured net loss for bulk OCR vs CPU+GPU overlap). | `llama.c:2068` |
| `PN_BATCH_GPU` | any | unset | presence check | (llama/Metal, batch≤32) Upload Q4\_K decoder weights for GPU-based batched GEMM decode. Experimental. | `llama.c:2398` |
| `PN_TT_AVOID_DRAM_BANKS` | bank list, e.g. `1` or `1,5` | unset (every bank used) | comma-separated bank numbers; a list naming every bank is ignored | (Tenstorrent) Hold the named card DRAM banks' free space at device open so activation staging and weight placement skip them; prints the MiB held. For a card whose DRAM bank returns wrong data to core traffic while host reads and writes look clean. Costs that bank's capacity. | `pn_tt_device.c:485` |
| `PN_TT_BF16_RESIDENT` | `1` | unset (off) | `atoi == 1` | (Tenstorrent) Place BF16 dense weights as resident `rtriad_bf16` matvecs instead of keeping them on the host. | `pn_tt_mixw_arm.c` |
| `PN_IK_CARD` | `moe`, `dense`, `0` | unset (CPU) | string compare | (Tenstorrent, Inkling 2) `moe`: every visit's router and experts on the card; `dense`: the dense matmuls too (with `PN_TT_BF16_RESIDENT=1`, resident). Weights from the FTTW at `PN_FTTW_ORACLE`; the load fails if the card backend does not open. | `inkling2_engine.c` |
| `PN_IK_TT_ATTN`, `PN_IK_TT_PROJ`, `PN_IK_TT_PRE` | `0` | on with `PN_IK_CARD=dense` | `0` = off | (Tenstorrent, Inkling 2) every visit's attention (`ikattn`, hi / lo), its controllers, norms and projections, and its pre-ops (convs, clips, norms, K / V cache in the reader) on the card. `PN_IK_TT_ATTN=0` keeps the attention side on the host; `PN_IK_TT_PRE=0` or `PN_IK_TT_PROJ=0` keeps the pre-ops there (the PRE program needs the projections on the card). | `inkling2_engine.c` |
| `PN_TT_MOE_PULL`, `PN_TT_GROUP_PULL`, `PN_IK_TT_MOE_BRIDGE` | `0` | on for Inkling 2 (`1`, `2`, on) | `0` = off | (Tenstorrent, Inkling 2) the MoE's completion pull (member 0 posts once every member is done), the pull on every eltwise / reduce split, and the MoE bridge (gate/up -> scale -> down handed off on the card, one await a visit). Bit-exact; set by the model at open unless the operator set them. Other models: `PN_TT_MOE_PULL` off, `PN_TT_GROUP_PULL` decode / verify splits only. | `inkling2_tt.c` |

---

## MOLTRA\_\* — product flags (formerly PANTHEON\_\*)

Read through `pn_env()` (`src/core/pn_env.h`): `MOLTRA_<name>` first; when it is not set, the old
`PANTHEON_<name>` still works and prints one note on stderr.

| Flag | Values | Default | Effect | Source |
|------|--------|---------|--------|--------|
| `MOLTRA_HEAP_TUNE` | `0` | on | `0` turns off the glibc heap tuning. | `pn_host_heap.c` |
| `MOLTRA_MAX_BODY_MB` | MiB, 1–65536 | `512` | `strtoull`; invalid = default (noted on stderr) | Largest request body, Content-Length or chunked; 413 past it. `serve --max-body-mb` wins. | `http_body.c` |
| `MOLTRA_READ_TIMEOUT_MS` | ms, 0–86400000 | `60000` | `strtol`; invalid = default | A client that sends nothing this long while its request is read gets 408 and is dropped (0 = wait forever). | `http_body.c` |
| `MOLTRA_NO_THINK` | `1` | off | A hybrid reasoning model gets a closed empty think block unless the request asks otherwise. Read once. | `serve_prompt_tokens.c` |
| `MOLTRA_REGISTRY_URL` | URL | unset (off) | Dispatch registry the serve process registers its models with. | `registry_client.c` |
| `MOLTRA_NODE_ID` | string | `node0` | Node id sent to the registry. | `serve_registry.c` |
| `MOLTRA_REGISTRY_TRANSPORT` | string | local | Transport sent to the registry. | `serve_registry.c` |
| `MOLTRA_REPETITION_STOP` | `0` | on | `0` turns off the repetition-cycle stop. Read once. | `repetition_loop_detector.c` |
| `MOLTRA_REPETITION_MIN_PERIOD` / `_MAX_PERIOD` / `_MIN_REPEATS` | integer | 48 / 512 / 12 | Repetition-cycle stop bars. | `repetition_loop_detector.c` |
| `MOLTRA_TOOL_GRAMMAR` | `0` / `1` | `tool_choice: required` only | `1` constrains every tool call to the grammar, `0` never. | `serve_generation.c` |
| `MOLTRA_TOOL_GRAMMAR_DEBUG` | `1` | off | Per-step grammar trace. | `serve_generation.c` |
| `MOLTRA_TEST_MODEL` | path | `models/qwen3-0.6b-Q8_0.gguf` | Model for the serve tests that load one. | `tests/` |

---

## FC\_\* — foundry/cuda MoE kernel tuning

| Flag | Values | Default | Parse | Effect | Source |
|------|--------|---------|-------|--------|--------|
| `FC_MOE_DOWN_WPP` | `1`, `2`, `4`, or `8` | `2` (`FC_MOE_DOWN_WPP_DEFAULT`) | `atoi`; only exact power-of-2 values accepted | Warps-per-pair for the cooperative MoE down-projection CUDA kernel. Values outside {1,2,4,8} are silently ignored. | `foundry/cuda/fc_cuda.c:2645` |
| `FC_MOE_DOWN_THREADS` | `64`, `128`, `256`, or `512` | `128` (`FC_MOE_DOWN_THREADS_DEFAULT`) | `atoi`; must be multiple of 32×wpp | Thread count for the MoE down kernel. Only exact values {64,128,256,512} that are a multiple of `32×wpp` accepted; others silently ignored. | `foundry/cuda/fc_cuda.c:2652` |

---

## Distributed training (foundry/distributed)

| Flag | Values | Default | Parse | Effect | Source |
|------|--------|---------|-------|--------|--------|
| `WORLD_SIZE` | integer | `1` | `atoi` | Distributed training world size. Used by `fd_init_from_env()` in the foundry trainer — not the inference server. | `foundry/distributed/distributed.c:31` |
| `RANK` | integer | `0` | `atoi` | This process's rank. Same scope as `WORLD_SIZE`. | `foundry/distributed/distributed.c:32` |

---

## Key parsing gotchas

1. **`QWEN35_BATCH_SLOTS` is an enable flag, not a slot count.** Only `env[0]=='1'`
   enables batching. `QWEN35_BATCH_SLOTS=8` leaves batching OFF.
   (`batch_sched.c:51`)

2. **`QWEN35_KV_Q4` default is now ON.** Only `=0` disables. The old opt-in
   value `=1` still works but is redundant. Any other value (e.g. `=true`)
   also keeps it ON. (`qwen35moe_forward.c:51`)

3. **`QWEN35_GPU_FULL_LOGITS` is blocked at serve startup.** The server refuses
   to start with this set — it is not silently ignored. (`serve_command.c:279`)

4. **`QWEN35_GPU_SPLIT_LAYER` is ignored when 1-die placement is active.**
   `gpu_split_layer()` returns `n_layer` (single-die path) when `n_placed==1`
   regardless of the env. (`qwen35moe_forward_cuda.c:703`)

5. **`QWEN35_GPU_DIE_A/B` are superseded by `--dies` / `pn_load_on` placement.**
   A warning is printed but they are not honoured. (`qwen35moe_forward_cuda.c:724`)

6. **`FC_MOE_DOWN_WPP` and `FC_MOE_DOWN_THREADS` silently reject invalid values**
   and keep the compiled default. No warning is emitted. (`foundry/cuda/fc_cuda.c:2645–2659`)

7. **`QWEN35_FUSE` parses via `strtol(env, NULL, 0)`** — it accepts hex (`0x3f`)
   and decimal. (`qwen35moe_forward_cuda.c:1888`)

8. **`PN_LOAD_SPIKE_BYTES=0` falls back to the 2.4 GB default**, not zero — a
   zero budget would silently disarm the host-RAM gate. (`pn_admission.c:284`)
