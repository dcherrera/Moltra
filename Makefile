# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
# Pantheon Makefile
#
# Builds Pantheon sources + Foundry sources into a single binary.
#
# Foundry location, in precedence order:
#   1. FOUNDRY=/path/to/foundry   explicit override
#   2. ./foundry                  the git submodule in the public repository (git
#                                 clone --recursive, or git submodule update
#                                 --init), or a symlink in a development checkout
#   3. ../foundry                 sibling checkout

CC ?= clang
# CPU target. Default -march=native: fastest, but the binary only runs on a CPU
# with the build machine's instruction set, so build on the machine that runs it.
# PORTABLE=1 builds a binary you can copy between machines: -march=x86-64-v2 on
# x86-64 (SSE4.2, no AVX; runs on any x86-64 CPU since ~2009), the compiler's
# generic default elsewhere.
ifeq ($(PORTABLE),1)
  ifneq ($(filter x86_64 amd64,$(shell uname -m)),)
    ARCH_FLAGS = -march=x86-64-v2
  else
    ARCH_FLAGS =
  endif
else
  ARCH_FLAGS = -march=native
endif
CFLAGS = -Wall -Wextra -std=c11 -O3 $(ARCH_FLAGS) -ffast-math
# -I$(INGOT_ROOT) before -I$(FOUNDRY): "ingot/..." is the Ingot submodule, never Foundry's frozen ingot/.
CFLAGS += -I$(INGOT_ROOT) -I$(FOUNDRY) -I.
ifneq ($(shell uname -s),Darwin)
  CFLAGS += -D_GNU_SOURCE
endif

# The serve layer (pantheon serve) is thread-per-connection, so pthreads are
# linked unconditionally. This is independent of the opt-in USE_THREADS compute
# thread pool below.
CFLAGS += -pthread
LDFLAGS += -pthread

FOUNDRY ?= $(if $(wildcard ./foundry/tensor/tensor.h),./foundry,../foundry)

ifeq ($(wildcard $(FOUNDRY)/tensor/tensor.h),)
  $(error Foundry not found at '$(FOUNDRY)'. Run 'git submodule update --init', \
symlink a checkout to ./foundry, clone it as ../foundry, or pass FOUNDRY=/path/to/foundry)
endif

# Ingot (github.com/dcherrera/Ingot): the submodule third_party/ingot, pinned to the commit
# Foundry's own third_party/ingot pins (tools/ingot_pin_check.sh). Foundry's ingot/ is frozen.
INGOT_ROOT ?= third_party/ingot
INGOT_DIR   = $(INGOT_ROOT)/ingot
ifeq ($(wildcard $(INGOT_DIR)/core/ingot_version.h),)
  $(error third_party/ingot is empty: run git submodule update --init)
endif

# Debug build
ifdef DEBUG
CFLAGS = -Wall -Wextra -std=c11 -O0 -g -DDEBUG
CFLAGS += -I$(INGOT_ROOT) -I$(FOUNDRY) -I.
endif

# ============================================================
# Build provenance: the commit this binary came from.
#
# Stamped into src/accel/backend_identity.c so the process can print it next to
# its backend at startup and through `pantheon --backend`.  A tree with no git
# (a tarball, a copied checkout) reports "unknown" rather than failing the
# build — the point is that the binary never has to be reverse-engineered with
# `strings`, and "unknown" is itself an answer.
#
# Deliberately appended AFTER the DEBUG block, which REASSIGNS CFLAGS: put it
# above and a DEBUG=1 build silently loses the stamp.
# ============================================================
PN_BUILD_COMMIT := $(shell git rev-parse --short=12 HEAD 2>/dev/null || echo unknown)
PN_BUILD_DIRTY  := $(shell git diff --quiet HEAD 2>/dev/null || echo -dirty)
CFLAGS += -DPN_BUILD_COMMIT='"$(PN_BUILD_COMMIT)$(PN_BUILD_DIRTY)"'
# The tree still includes include/pantheon.h (the old name of moltra.h); this keeps its
# "now moltra.h" note for programs built outside the tree.
CFLAGS += -DMOLTRA_IN_TREE

# pthread thread pool (opt-in: make USE_THREADS=1)
ifdef USE_THREADS
  CFLAGS += -DUSE_THREADS -pthread
  LDFLAGS += -pthread
  THREADPOOL_SRC = $(FOUNDRY)/threadpool/threadpool.c
else
  THREADPOOL_SRC =
endif

# BLAS acceleration (opt-in: make USE_BLAS=1)
ifdef USE_BLAS
  CFLAGS += -DUSE_BLAS
  ifeq ($(shell uname -s),Darwin)
    CFLAGS += -DACCELERATE_NEW_LAPACK
    LDFLAGS_BLAS = -framework Accelerate
  else
    CFLAGS += -DUSE_OPENBLAS
    LDFLAGS_BLAS = -lopenblas
  endif
else
  LDFLAGS_BLAS =
endif

# Metal GPU backend (opt-in: make USE_METAL=1, macOS only)
ifdef USE_METAL
  CFLAGS += -DUSE_METAL
  LDFLAGS_METAL = -framework Metal -framework MetalPerformanceShaders -framework Foundation
  # fm_metal is a device/queue/pipeline core plus one unit per kernel family
  # (foundry cfa6727).  Globbed, never hand-listed: the family units are
  # added one per kernel, and a hand-listed link line fails as
  # an undefined symbol at the END of a 40-source compile.
  METAL_SRC = $(FOUNDRY)/metal/fm_metal.m $(wildcard $(FOUNDRY)/metal/kernels/*.m)
  OBJCFLAGS = -Wall -Wextra -O3 -ffast-math -fobjc-arc -DUSE_METAL -I$(FOUNDRY) -I.
  ifdef DEBUG
    OBJCFLAGS = -Wall -Wextra -O0 -g -DDEBUG -fobjc-arc -DUSE_METAL -I$(FOUNDRY) -I.
  endif
else
  LDFLAGS_METAL =
  METAL_SRC =
endif

# CUDA GPU backend (opt-in: make USE_CUDA=1, Linux only)
ifdef USE_CUDA
  CFLAGS += -DUSE_CUDA
  LDFLAGS_CUDA = -ldl
  # barswap.c is pulled in too: the 2-die layer-split forward in
  # qwen35moe_forward_cuda.c time-multiplexes the K80 dies through the single
  # MMIO slot via bs_acquire/bs_release. On a single-die host it is harmless
  # (only the 2-die path calls it, gated by a configured split layer).
  CUDA_SRC = $(FOUNDRY)/cuda/fc_cuda.c $(FOUNDRY)/barswap/barswap.c
  # Foundry's checked-in cuda/fc_cuda_ptx.h can lag its kernels. Qwen4: a header without the
  # Q8_0 HC entry points widens the HC mixers to F32 (474 MiB more per trunk die), so
  # 4 x 256k Q8W no longer fits. A CUDA build therefore regenerates the header from
  # $(FOUNDRY)/cuda_kernels with nvcc into build/ptx (the foundry checkout is not touched)
  # and compiles against that copy: -iquote is searched before -I$(FOUNDRY). PN_PTX_REGEN=0
  # builds against foundry's checked-in header (red arms; a host without nvcc).
  PN_PTX_REGEN ?= 1
  ifeq ($(PN_PTX_REGEN),1)
    PN_PTX_DIR    := build/ptx
    PN_PTX_HEADER := $(PN_PTX_DIR)/cuda/fc_cuda_ptx.h
    CFLAGS += -iquote $(PN_PTX_DIR)
    # Entry points the regenerated header and libmoltra.a must carry.
    PN_PTX_KERNELS ?= fc_hc_down_q80 fc_hc_down_nx_q80 fc_hc_up_mix_q80 fc_moe_gateup_q80 ingot_cuda_q8 \
                      ingot_cuda_match_walk ingot_cuda_gather_rows
  endif
else
  LDFLAGS_CUDA =
  CUDA_SRC =
endif

# Tenstorrent Blackhole backend (opt-in: make USE_TT=1, Linux only)
#
# FT_TT_PHASE1B_NOC_ENABLED comes with it and is deliberately not a second knob.
# The fence exists so a DEFAULT foundry build cannot issue a NoC transaction
# during bring-up; a Pantheon serve that opens the card is past that by
# definition, and without it ft_tt_mem_info() cannot read a bank count, so
# pn_dm_init_tt() refuses every device. Coupling the two is what stops a build
# that links the backend and then silently declines to see the card.
#
# Device kernels are NOT built here: SFPI is needed only to bake them, and the kernel ELFs
# are pre-baked into tt/ft_tt_kernels.h — the same trick cuda/ uses for PTX.
#
# ft_tt_program_blob.c + ft_tt_program_resolve.c are what make that true of whole
# PROGRAMS as well, and they are named here rather than dragged in by a foundry
# header on purpose: ft_tt_program_resolve.c is the only file that pulls the
# 2.8 MB tt/ft_tt_programs.h into a link, so a build that has not adopted
# name-based program resolution links exactly what it linked before. Pantheon
# HAS adopted it (pn_tt_device.c, pn_tt_oncard.c), which is why the binary now
# carries its own Tensix programs instead of reading them out of a home
# directory at start-up.
#
# The ft_tt_udrv_* files are foundry's OWN USERSPACE DRIVER, linked in so that
# FT_TT_DRIVER=udrv can reach the card on a machine with no vendor module.
# Linking them is not using them: the default transport is still tt-kmd and
# ft_tt_runtime_open() is the only thing that ever chooses. What linking buys is
# that ONE binary runs on a board with tt-kmd and on the board that will not
# have it, which is the whole point — the alternative is a second
# build configuration nobody tests until the card has already moved.
ifdef USE_TT
  # tt/convert/ sources include tt/ headers by bare name (ft_tt_op_l1_layout.h), which
  # resolves in the convert tools' own build via -I../.. and resolves nowhere here.
  CFLAGS += -DUSE_TT -DFT_TT_PHASE1B_NOC_ENABLED -I$(FOUNDRY)/tt
  TT_SRC = $(FOUNDRY)/tt/ft_tt_kmd.c \
	$(FOUNDRY)/tt/ft_tt_arch.c \
	$(FOUNDRY)/tt/ft_tt_arch_blackhole.c \
	$(FOUNDRY)/tt/ft_tt_device.c \
	$(FOUNDRY)/tt/ft_tt_tlb.c \
	$(FOUNDRY)/tt/ft_tt_arc_telemetry.c \
	$(FOUNDRY)/tt/ft_tt_coord.c \
	$(FOUNDRY)/tt/ft_tt_noc.c \
	$(FOUNDRY)/tt/ft_tt_buffer.c \
	$(FOUNDRY)/tt/ft_tt_elf.c \
	$(FOUNDRY)/tt/ft_tt_kernel_blob.c \
	$(FOUNDRY)/tt/ft_tt_program_blob.c \
	$(FOUNDRY)/tt/ft_tt_program_resolve.c \
	$(FOUNDRY)/tt/ft_tt_launch.c \
	$(FOUNDRY)/tt/ft_tt_core_status.c \
	$(FOUNDRY)/tt/ft_tt_core_readiness.c \
	$(FOUNDRY)/tt/ft_tt_multicast.c \
	$(FOUNDRY)/tt/ft_tt_group_shared_operand.c \
	$(FOUNDRY)/tt/ft_tt_dram_stripe.c \
	$(FOUNDRY)/tt/ft_tt_dram_nearest.c \
	$(FOUNDRY)/tt/ft_tt_op_matmul_cooperative.c \
	$(FOUNDRY)/tt/ft_tt_group_broadcast_partition.c \
	$(FOUNDRY)/tt/ft_tt_op_matmul_resident_multicast.c \
	$(FOUNDRY)/tt/ft_tt_op_matmul_grid_amc.c \
	$(FOUNDRY)/tt/ft_tt_tilize.c \
	$(FOUNDRY)/tt/ft_tt_tile_row0.c \
	$(FOUNDRY)/tt/ft_tt_watchdog.c \
	$(FOUNDRY)/tt/ft_tt_queue.c \
	$(FOUNDRY)/tt/ft_tt_group.c \
	$(FOUNDRY)/tt/ft_tt_runtime.c \
	$(FOUNDRY)/tt/ft_tt_runtime_udrv.c \
	$(FOUNDRY)/tt/ft_tt_udrv_pci_sysfs.c \
	$(FOUNDRY)/tt/ft_tt_udrv_tlb_encode.c \
	$(FOUNDRY)/tt/ft_tt_udrv_claim.c \
	$(FOUNDRY)/tt/ft_tt_udrv_noc.c \
	$(FOUNDRY)/tt/ft_tt_udrv_noc_bank.c \
	$(FOUNDRY)/tt/ft_tt_udrv_arc_msg.c \
	$(FOUNDRY)/tt/ft_tt_udrv_arc_probe.c \
	$(FOUNDRY)/tt/ft_tt_udrv_reset.c \
	$(FOUNDRY)/tt/ft_tt_fttw.c \
	$(FOUNDRY)/tt/ft_tt_op_dispatch.c \
	$(FOUNDRY)/tt/ft_tt_op_matmul.c \
	$(FOUNDRY)/tt/ft_tt_op_memory.c \
	$(FOUNDRY)/tt/ft_tt_op_rms_norm.c \
	$(FOUNDRY)/tt/ft_tt_op_rope.c \
	$(FOUNDRY)/tt/ft_tt_op_sample.c \
	$(FOUNDRY)/tt/ft_tt_op_vector.c \
	$(FOUNDRY)/tt/ft_tt_op_norm_role.c \
	$(FOUNDRY)/tt/ft_tt_op_attention.c \
	$(FOUNDRY)/tt/ft_tt_op_ikattn.c \
	$(FOUNDRY)/tt/ft_tt_op_ikres.c \
	$(FOUNDRY)/tt/ft_tt_op_gdn.c \
	$(FOUNDRY)/tt/ft_tt_op_gdnc.c \
	$(FOUNDRY)/tt/ft_tt_op_replicas.c \
	$(FOUNDRY)/tt/convert/ft_float_convert.c \
	$(FOUNDRY)/tt/convert/ft_tt_precision_ledger.c \
	$(FOUNDRY)/tt/convert/ft_gguf_map.c \
	$(FOUNDRY)/tt/convert/ft_gguf_dequant.c \
	$(FOUNDRY)/tt/convert/ft_tt_weight_convert.c \
	$(FOUNDRY)/tt/convert/ft_tt_capacity_plan.c \
	$(FOUNDRY)/tt/convert/ft_tt_artifact_provenance.c \
	$(FOUNDRY)/tt/convert/ft_tt_artifact_cache.c \
	$(FOUNDRY)/tt/convert/ft_tt_ingottt.c \
	$(FOUNDRY)/tt/convert/ft_tt_ingottt_file.c
else
  TT_SRC =
endif

# ============================================================
# Foundry sources we depend on
# ============================================================

FOUNDRY_SRC = \
	$(FOUNDRY)/tensor/tensor.c \
	$(FOUNDRY)/safetensors/safetensors.c \
	$(FOUNDRY)/tokenizer/tokenizer.c \
	$(FOUNDRY)/quantization/quantization.c \
	$(FOUNDRY)/pth/pth.c \
	$(FOUNDRY)/tt/convert/ft_bfp.c \
	$(THREADPOOL_SRC) \
	$(METAL_SRC) \
	$(CUDA_SRC) \
	$(TT_SRC)

# ============================================================
# Pantheon sources
# ============================================================

# Host-RAM admission, for tests that link a routed source without PN_SRC.
HOST_ADMIT_SRC = src/core/mem/pn_host_admission.c src/core/mem/pn_host_signals.c

# FTTW tile decoding (the card-format oracle, gguf_tiled.h): every target that links
# gguf_dequant.c links these too. foundry's ft_bfp.c is the one block-float codec.
TILED_SRC = src/formats/gguf_tiled.c $(FOUNDRY)/tt/convert/ft_bfp.c

# Qwen3-ASR shared core (CPU reference + the BLAS fast path; the CUDA op table is QWEN3_ASR_CUDA_SRC).
QWEN3_ASR_SRC = src/models/qwen3_asr_ops_cpu.c src/models/qwen3_asr_ops_blas.c src/models/qwen3_asr_encoder.c \
	src/models/qwen3_asr_load.c src/models/qwen3_asr.c src/models/qwen3_asr_decoder.c src/models/qwen3_asr_parse.c \
	src/models/qwen3_asr_split.c src/models/qwen3_asr_stream.c src/models/qwen3_asr_cache.c \
	src/models/llama_q8_load.c
# The CUDA op table (Lane K; compiled in every build, empty without USE_CUDA).
QWEN3_ASR_CUDA_SRC = src/models/qwen3_asr_ops_cuda.c
# The Metal op table (Lane G; compiled in every build, a stub without USE_METAL).
QWEN3_ASR_METAL_SRC = src/models/qwen3_asr_ops_metal.c src/models/llama_forward_metal.c
# engine.c calls pn_qwen3_asr_cuda_attach only when the CUDA op table is in the build.
CFLAGS += -DPN_HAVE_ASR_CUDA

PN_SRC = \
	src/core/engine.c \
	src/core/rope_type.c \
	$(QWEN3_ASR_SRC) \
	$(QWEN3_ASR_CUDA_SRC) \
	$(QWEN3_ASR_METAL_SRC) \
	src/core/lib_api.c \
	src/core/model_stats.c \
	src/core/pn_log.c \
	src/core/embed.c \
	src/core/load_guard.c \
	src/core/load_progress.c \
	src/core/mem/pn_host_signals.c \
	src/core/mem/pn_memwatch.c \
	src/core/mem/pn_admission.c \
	src/core/mem/pn_host_admission.c \
	src/core/mem/pn_session_host_fit.c \
	src/core/mem/pn_kv_geometry.c \
	src/core/mem/pn_ladder.c \
	src/core/mem/pn_lazy_zero.c \
	src/core/mem/pn_host_heap.c \
	src/core/bench.c \
	src/core/sample_profiler.c \
	src/core/qweight.c \
	src/core/qweight_tiled.c \
	src/core/sampling_modifiers.c \
	src/core/host_stage_timer.c \
	src/core/sampler_margin_draw.c \
	src/core/grammar_mask_shortlist.c \
	src/core/sampler_topn_tail.c \
	src/core/sampler_topn_surgery.c \
	src/core/chat.c \
	src/core/bpe_pretokenize.c \
	src/core/bpe_specials.c \
	src/core/ngram_draft.c \
	src/core/spec_sampling_rule.c \
	src/core/spec_sampling_chooser.c \
	src/core/spec_draft_aim.c \
	src/core/spec_depth.c \
	src/core/spec_mtp.c \
	src/core/spec_mtp_step.c \
	src/core/spec_mtp_couple.c \
	src/core/prefix_cache.c \
	src/core/session_snapshot.c \
	src/memory/arena.c \
	src/accel/simd.c \
	src/accel/die_manager.c \
	src/accel/die_layer_split.c \
	src/accel/backend_identity.c \
	src/accel/tt/pn_tt_device.c \
	src/accel/tt/pn_tt_matmul_group.c \
	src/accel/tt/pn_tt_core_list.c \
	src/accel/tt/pn_tt_matmul_pull.c \
	src/accel/tt/pn_tt_mixw_arm.c \
	src/accel/tt/pn_tt_unmirrored_probe.c \
	src/accel/tt/pn_tt_weight_banks.c \
	src/accel/tt/pn_tt_residency.c \
	src/accel/tt/pn_tt_group_pull.c \
	src/accel/tt/pn_tt_moe.c \
	src/accel/tt/pn_tt_issue.c \
	src/accel/tt/pn_tt_core_boot_guard.c \
	src/accel/tt/pn_tt_oncard.c \
	src/accel/tt/pn_tt_eltwise_group.c \
	src/accel/tt/pn_tt_eltwise_split.c \
	src/accel/tt/pn_tt_norm_schedule.c \
	src/accel/tt/pn_tt_norm_role.c \
	src/accel/tt/pn_tt_norm_role_plan.c \
	src/accel/tt/pn_tt_role_table.c \
	src/accel/tt/pn_tt_reader.c \
	src/accel/tt/pn_tt_attention.c \
	src/accel/tt/pn_tt_ikattn.c \
	src/accel/tt/pn_tt_ikres.c \
	src/accel/tt/pn_tt_attention_lanes.c \
	src/accel/tt/pn_tt_attention_splitk.c \
	src/accel/tt/pn_tt_attention_grid.c \
	src/accel/tt/pn_tt_attn_deep.c \
	src/accel/tt/pn_tt_lend_ledger.c \
	src/accel/tt/pn_tt_prefill_lend.c \
	src/accel/tt/pn_tt_attn_splitk.c \
	src/accel/tt/pn_tt_attn_fast.c \
	src/accel/tt/pn_tt_grid_probe.c \
	src/accel/tt/pn_tt_grid_msplit.c \
	src/accel/tt/pn_tt_grid_amc.c \
	src/accel/tt/pn_tt_grid_amc_policy.c \
	src/accel/tt/pn_tt_grid_marks.c \
	src/accel/tt/pn_tt_grid_idle.c \
	src/accel/tt/pn_tt_kv_banks.c \
	src/accel/tt/pn_tt_kv_append_split.c \
	src/accel/tt/pn_tt_kv_rows.c \
	src/accel/tt/pn_tt_kv_format.c \
	src/accel/tt/pn_tt_kv_rotate.c \
	src/accel/tt/pn_tt_gdn.c \
	src/accel/tt/pn_tt_gdn_checkpoint.c \
	src/accel/tt/pn_tt_gdn_verify_slots.c \
	src/accel/tt/pn_tt_gdn_conv_share.c \
	src/accel/tt/pn_tt_gdn_conv_split.c \
	src/accel/tt/pn_tt_gdn_state_slices.c \
	src/accel/tt/pn_tt_gdn_state_home.c \
	src/accel/tt/pn_tt_gdn_round.c \
	src/accel/tt/pn_tt_matmul_rows.c \
	src/accel/tt/pn_tt_gdnc.c \
	src/accel/tt/pn_tt_gdngate.c \
	src/accel/tt/pn_tt_stage_pipeline.c \
	src/accel/tt/pn_tt_head_norm.c \
	src/accel/tt/pn_tt_render.c \
	src/accel/tt/pn_tt_gate.c \
	src/accel/tt/pn_tt_fp32_strip.c \
	src/accel/tt/pn_tt_column_runs.c \
	src/accel/tt/pn_tt_weight_view.c \
	src/accel/tt/pn_tt_weight_split.c \
	src/accel/tt/pn_tt_strip_placement.c \
	src/accel/tt/pn_tt_mixw_fit.c \
	src/accel/tt/pn_tt_prefill_reserve.c \
	src/accel/tt/pn_tt_descriptor_census.c \
	src/accel/tt/pn_tt_name_list.c \
	src/accel/tt/pn_tt_gdn_layout.c \
	src/accel/tt/pn_tt_gdn_core_scaling.c \
	src/accel/tt/pn_tt_replica_map.c \
	src/accel/tt/pn_tt_late_mirrors.c \
	src/accel/tt/pn_tt_swiglu_fuse.c \
	src/accel/tt/pn_tt_resadd_fuse.c \
	src/accel/tt/pn_tt_dispatch.c \
	src/accel/tt/pn_tt_dispatch_hoist.c \
	src/accel/tt/pn_tt_precondition.c \
	src/accel/tt/pn_tt_precondition_verify.c \
	src/accel/tt/pn_tt_precondition_dump.c \
	src/accel/tt/pn_tt_host_gap.c \
	src/accel/tt/pn_tt_issue_census.c \
	src/accel/tt/pn_tt_idle_window.c \
	src/accel/tt/pn_tt_timeline.c \
	src/accel/tt/pn_tt_timeline_join.c \
	src/accel/tt/pn_tt_timeline_report.c \
	src/accel/tt/pn_tt_topk_tail.c \
	src/accel/tt/pn_tt_topk_rows.c \
	src/formats/gguf.c \
	src/formats/gguf_ingot.c \
	src/formats/gguf_dequant.c \
	src/formats/gguf_tiled.c \
	src/formats/gguf_fttw_overlay.c \
	src/formats/gguf_fttw_repack.c \
	src/formats/gguf_layer_bytes.c \
	src/formats/gguf_kv_write.c \
	src/formats/gguf_encode.c \
	src/models/llama.c \
	src/models/llama_view.c \
	src/models/llama_kv_lazy.c \
	src/models/llama_state_snapshot.c \
	src/models/llama_attention_trace.c \
	src/models/llama_residual_trace.c \
	src/models/llama_forward_cuda.c \
	src/models/llama_cuda_weights.c \
	src/models/llama_cuda_attn.c \
	src/models/llama_cuda_prefill.c \
	src/models/llama_cuda_pair.c \
	src/models/llama_cuda_multi.c \
	src/models/llama_cuda_prof.c \
	src/models/llama_forward_tt.c \
	src/models/pixtral_vision.c \
	src/models/phi3.c \
	src/models/rwkvx.c \
	src/models/gpu_attn_path_tracker.c \
	src/models/gpu_graph_capture_tracker.c \
	src/models/qwen35moe_mtp_ring.c \
	src/models/qwen35moe.c \
	src/models/inkling2_load.c \
	src/models/inkling2_ops.c \
	src/models/inkling2_forward.c \
	src/models/inkling2_sumorder.c \
	src/models/inkling2_attnprobe.c \
	src/models/inkling2_ctlform.c \
	src/models/inkling2_ctlattn.c \
	src/models/inkling2_engine.c \
	src/models/inkling2_tt.c \
	src/models/qwen4exp_load.c \
	src/models/qwen4exp_ple.c \
	src/models/qwen4exp_hc.c \
	src/models/qwen4exp_gdn.c \
	src/models/qwen4exp_qsa.c \
	src/models/qwen4exp_replay.c \
	src/models/qwen4exp_forward.c \
	src/models/qwen4exp_moe.c \
	src/models/qwen4exp_mtp.c \
	src/models/qwen4exp_cuda_weights.c \
	src/models/qwen4exp_cuda_blocks.c \
	src/models/qwen4exp_cuda_layer_weights.c \
	src/models/qwen4exp_cuda_tp.c \
	src/models/qwen4exp_cuda_side.c \
	src/models/qwen4exp_cuda_ledger.c \
	src/models/qwen4exp_cuda_steplog.c \
	src/models/qwen4exp_cuda_graph.c \
	src/models/qwen4exp_cuda_megak.c \
	src/models/qwen4exp_cuda_devxfer.c \
	src/models/qwen4exp_forward_cuda.c \
	src/models/qwen4exp_cuda_slots.c \
	src/models/qwen4exp_cuda_verify.c \
	src/models/qwen4exp_cuda_mtp.c \
	src/models/qwen4exp_cuda_snapshot.c \
	src/models/qwen4exp_snapshot.c \
	src/models/qwen4exp_serve.c \
	src/models/qwen35moe_die_projection.c \
	src/models/qwen35moe_attn.c \
	src/models/qwen35moe_ssm.c \
	src/models/qwen35moe_gate_tables.c \
	src/models/qwen35moe_moe.c \
	src/models/qwen35moe_pcie_stage.c \
	src/models/qwen35moe_step_ledger.c \
	src/models/qwen35moe_forward.c \
	src/models/qwen35moe_cuda_megak.c \
	src/models/qwen35moe_cuda_devxfer.c \
	src/models/qwen35moe_forward_cuda.c \
	src/models/qwen35moe_forward_tt.c \
	src/models/qwen35moe_resident_tt.c \
	src/models/qwen35moe_moe_tt.c \
	src/models/qwen35moe_gdn_tt.c \
	src/models/qwen35moe_gdn_strip_tt.c \
	src/models/qwen35moe_attn_tt.c \
	src/models/qwen35moe_prefill_tt.c \
	src/models/qwen35moe_prefill_checkpoint_tt.c \
	src/models/qwen35moe_fit_tt.c \
	src/models/qwen35moe_tt_fit_plan.c \
	src/models/qwen35moe_tt_decode_defaults.c \
	src/models/qwen35moe_tt_mixw_census.c \
	src/models/qwen35moe_mtp_prompt_defer_tt.c \
	src/models/qwen35moe_outproj_mirrors_tt.c \
	src/models/qwen35moe_checkpoint_band.c \
	src/models/qwen35moe_prefill_prefetch_tt.c \
	src/models/qwen35moe_prefill_overlap_tt.c \
	src/models/qwen35moe_prefill_ov_plan.c \
	src/models/qwen35moe_prefill_embed.c \
	src/models/qwen35moe_prefill_tt_wall.c \
	src/models/qwen35moe_gdn_parity_tt.c \
	src/models/qwen35moe_gdn_normcheck_tt.c \
	src/models/qwen35moe_forward_metal.c \
	src/models/qwen35moe_metal_kernel_registry.c \
	src/models/qwen35moe_metal_coverage.c \
	src/models/qwen35moe_state_snapshot.c \
	src/models/bonsai_forward.c

# Audio + text core shared by the speech and music models: FFT / STFT / mel, WAV / FLAC / MP3 out,
# post-processing, text normalisation and sentence splitting, the 1-D vocoder op table (CPU).
AUDIO_SRC = src/audio/fft.c src/audio/stft.c src/audio/mel_fb.c src/audio/md5.c \
	src/audio/wav.c src/audio/resample.c src/audio/log_mel.c \
	src/audio/wav_write.c src/audio/flac_enc.c src/audio/mp3_enc.c src/audio/mp3_huff.c \
	src/audio/mp3_tables.c src/audio/audio_encode.c src/audio/audio_post.c
TEXT_SRC = src/text/text_num.c src/text/text_norm.c src/text/text_norm_words.c src/text/sentences.c
# English G2P (reads its lexicons from a kokoro GGUF, so it links the GGUF reader).
G2P_SRC = src/text/g2p_en.c src/text/g2p_lex.c src/text/g2p_fallback.c src/text/g2p_nrl.c \
	src/text/g2p_nrl_rules.c
TTS_SRC = $(AUDIO_SRC) $(TEXT_SRC) src/models/vocoder_ops_cpu.c src/models/vocoder_ops_cpu_dsp.c src/models/vocoder_ops_cpu_seq.c \
	src/models/tts.c src/models/tts_turns.c
KOKORO_SRC = src/models/kokoro_load.c src/models/kokoro_blocks.c src/models/kokoro_text.c \
	src/models/kokoro_decoder.c src/models/tts_kokoro.c src/models/tts_open.c \
	src/models/speak_command.c src/models/tts_model.c src/models/tts_qwen3tts.c
QWEN3TTS_SRC = src/models/qwen3tts_codec.c src/models/qwen3tts_voice.c src/models/qwen3tts_sample.c
QWEN3TTS_TEST_SRC = $(QWEN3TTS_SRC) src/core/sampling_modifiers.c
# The Qwen3-TTS attachment (GGUF -> weights); part of libmoltra only.
QWEN3TTS_MODEL_SRC = src/models/qwen3tts_load.c src/models/qwen3tts_talker.c src/models/qwen3tts_cuda.c
TTS_HDR = $(wildcard src/audio/*.h src/text/*.h) src/models/vocoder_ops.h tests/audio_check.h
# The vocoder table on a CUDA die (stubs without USE_CUDA); links fc_cuda through FOUNDRY_SRC.
VOC_CUDA_SRC = src/models/vocoder_ops_cuda.c src/models/vocoder_ops_cuda_dsp.c src/models/vocoder_ops_cuda_conv.c
PN_SRC += $(TTS_SRC) $(KOKORO_SRC) $(QWEN3TTS_SRC) $(QWEN3TTS_MODEL_SRC) $(G2P_SRC)
PN_SRC += $(VOC_CUDA_SRC)

# Oracle numerics (src/oracle/, the qwen4exp oracle blocks): llama.cpp's CPU rounding, bit for
# bit. An archive with its own flags — never -ffast-math, no FP contraction (a fused multiply-add
# or a reassociated sum changes the bits) — listed last in PN_SRC so every link resolves it.
# Switching build configs needs `rm -rf build`, as for libmoltra.a.
ORACLE_OBJDIR = build/oracle
ORACLE_LIB    = $(ORACLE_OBJDIR)/libpn_oracle.a
ORACLE_SRC    = $(wildcard src/oracle/*.c) $(wildcard src/models/qwen4exp_oracle*.c)
ORACLE_OBJS   = $(addprefix $(ORACLE_OBJDIR)/,$(notdir $(ORACLE_SRC:.c=.o)))
ORACLE_CFLAGS = -std=c11 -O2 -Wall -Wextra -fno-fast-math -ffp-contract=off -I$(FOUNDRY) -I.
PN_SRC += $(ORACLE_LIB)
# The shared diffusion core (src/diffusion/: noise, schedules, samplers, the CPU DiT ops) and the
# image codecs (src/image/: PNG, pixel conversions): one result on every machine and bit-comparable
# with the device kernels' C references, so the same strict FP flags as the oracle, in its own
# archive listed last in PN_SRC.
DIFFUSION_OBJDIR = build/diffusion
DIFFUSION_LIB    = $(DIFFUSION_OBJDIR)/libpn_diffusion.a
DIFFUSION_SRC    = $(filter-out %_cuda.c,$(wildcard src/diffusion/*.c)) $(wildcard src/image/*.c)
DIFFUSION_OBJS   = $(addprefix $(DIFFUSION_OBJDIR)/,$(notdir $(DIFFUSION_SRC:.c=.o)))
DIFFUSION_CFLAGS = $(ORACLE_CFLAGS) $(ARCH_FLAGS) $(filter -DUSE_BLAS -DACCELERATE_NEW_LAPACK -DUSE_OPENBLAS,$(CFLAGS))
# Z-Image (src/models/zimage*.c, CPU parts): the image model's orchestration and CPU VAE ops, with the
# diffusion core's strict FP flags (results comparable with the reference and the kernels' C
# references) and the build's feature flags (struct layouts match the engine's). Ahead of
# DIFFUSION_LIB, whose symbols it uses.
ZIMAGE_OBJDIR = build/zimage
ZIMAGE_LIB    = $(ZIMAGE_OBJDIR)/libpn_zimage.a
ZIMAGE_SRC    = $(filter-out %_cuda.c %_metal.c %zimage_api.c,$(wildcard src/models/zimage*.c))
ZIMAGE_OBJS   = $(addprefix $(ZIMAGE_OBJDIR)/,$(notdir $(ZIMAGE_SRC:.c=.o)))
ZIMAGE_CFLAGS = $(filter-out -ffast-math -Ofast -O3,$(CFLAGS)) -O2 -fno-fast-math -ffp-contract=off
# ACE-Step 1.5 (src/models/acestep*.c): the song model's CPU oracle, planner and CLI, with the same strict FP flags.
ACESTEP_OBJDIR  = build/acestep
ACESTEP_LIB     = $(ACESTEP_OBJDIR)/libpn_acestep.a
ACESTEP_LIB_SRC = $(filter-out %_cuda.c %_metal.c src/models/acestep_backend.c,$(wildcard src/models/acestep*.c))
ACESTEP_OBJS    = $(addprefix $(ACESTEP_OBJDIR)/,$(notdir $(ACESTEP_LIB_SRC:.c=.o)))
# The serve's music backend is a plain object ahead of the archive: serve_command.c (linked after PN_SRC) calls
# it, and GNU ld reads an archive once, in order.
# ACE-Step on a CUDA die (pn_ace_backend_cuda; a stub without USE_CUDA): Lane K's sources.
ACESTEP_CUDA_SRC = src/models/acestep_cuda.c
PN_SRC += src/models/acestep_backend.c $(ACESTEP_CUDA_SRC) $(ACESTEP_LIB)
# The DiT op table and Z-Image's VAE ops on a CUDA die (stubs without USE_CUDA); fc_cuda through FOUNDRY_SRC.
ZIMAGE_CUDA_SRC = src/diffusion/pn_dit_ops_cuda.c src/models/zimage_ops_cuda.c
PN_SRC += $(ZIMAGE_CUDA_SRC)
# pn_image_generate (the public API) is an engine object, not in the strict-FP archive: serve objects call it, and a
# Linux link scans that archive before them.
PN_SRC += src/models/zimage_api.c
PN_SRC += $(ZIMAGE_LIB)
# RIFE (src/models/rife*.c; rife_ops_cuda.c in a CUDA build): frame interpolation, with the strict FP
# flags of its C reference (RIFE_CFLAGS below: products rounded before their adds) and the build's feature
# flags (rife_model.c reads the engine's pn_model). Ahead of DIFFUSION_LIB, whose PNG codec the CLI uses.
RIFE_OBJDIR = build/rife
RIFE_LIB    = $(RIFE_OBJDIR)/libpn_rife.a
RIFE_SRC    = $(filter-out $(if $(USE_CUDA),,%_cuda.c) %_metal.c,$(wildcard src/models/rife*.c))
RIFE_OBJS   = $(addprefix $(RIFE_OBJDIR)/,$(notdir $(RIFE_SRC:.c=.o)))
PN_SRC += $(RIFE_LIB)
PN_SRC += $(DIFFUSION_LIB)
# The qwen4exp engram may be an .ingot (row access rows decoded at use): the Ingot archive
# (INGOT_LIB, below) last in PN_SRC too; safetensors.c comes from FOUNDRY_SRC.
PN_SRC += $(INGOT_LIB)
# Binaries that run the oracle are linked without -ffast-math: gcc then links crtfastmath.o,
# which sets FTZ / DAZ at startup on x86, and the oracle refuses such a process.
ORACLE_LINK_CFLAGS = $(filter-out -ffast-math -Ofast,$(CFLAGS))

# OpenAI-compatible HTTP serving layer (pantheon serve). Pure C + POSIX
# sockets; no extra link deps. Compiled into the CLI and the static library.
SERVE_SRC = \
	src/serve/json_reader.c \
	src/serve/json_writer.c \
	src/serve/attn_residency_json.c \
	src/serve/graph_residency_json.c \
	src/serve/http_server.c src/serve/http_body.c \
	src/serve/json_value_grammar.c \
	src/serve/tool_calling.c src/serve/request_id.c \
	src/serve/tool_grammar.c \
	src/serve/tool_grammar_json.c \
	src/serve/grammar_spec_chooser.c \
	src/serve/tool_param_empty_value_rule.c \
	src/serve/field_pattern.c \
	src/serve/field_patterns_request.c \
	src/serve/response_format_grammar.c \
	src/serve/serve_emitter.c \
	src/serve/json_canonical_stream.c \
	src/serve/tool_call_stream.c \
	src/serve/repetition_loop_detector.c \
	src/serve/serve_prompt_tokens.c \
	src/serve/serve_spec_lookup.c \
	src/serve/serve_spec_census.c \
	src/serve/serve_spec_mtp_cuda.c \
	src/serve/serve_generation.c \
	src/serve/context_over_budget.c \
	src/serve/model_registry.c \
	src/serve/model_replica_route.c \
	src/serve/replica_affinity.c \
	src/serve/replica_pin.c \
	src/serve/model_session.c \
	src/serve/batch_sched.c \
	src/serve/batch_sched_slots.c \
	src/serve/batch_sched_turn_checkpoint.c \
	src/serve/batch_sched_admission.c src/serve/batch_sched_watchdog.c \
	src/serve/batch_sched_spec.c \
	src/serve/base64.c \
	src/serve/model_admin.c src/serve/load_env_scope.c \
	src/serve/openai_chat.c \
	src/serve/openai_embeddings.c \
	src/serve/embeddings_request.c \
	src/serve/gateway_auth.c \
	src/serve/gateway_mode.c \
	src/serve/gateway_request_gate.c \
	src/serve/serve_gateway_setup.c \
	src/serve/usage_record.c \
	src/serve/usage_timings.c \
	src/serve/sampling_defaults.c \
	src/serve/request_profile.c \
	src/serve/request_timing_line.c \
	src/serve/signal_handlers.c \
	src/serve/serve_shutdown.c \
	src/serve/serve_backend_guard.c \
	src/serve/serve_command.c \
	src/serve/session_watch.c \
	src/serve/serve_registry.c \
	src/serve/registry.c \
	src/serve/session_affinity.c \
	src/serve/registry_client.c \
	src/serve/http_client.c \
	src/serve/router.c \
	src/serve/router_command.c

# The Ingot codec (the submodule, INGOT_DIR): Pantheon Local decodes catalog .ingot downloads
# (src/local/ingot_fetch.c). An archive compiled with the codec's own flags — never
# -ffast-math — and listed last in SERVE_SRC so every link of the serve resolves against it.
# Ingot's safetensors and SHA-256 copies are ingot_fs_* / ingot_sha256_*, so they sit in the
# archive without clashing with FOUNDRY_SRC's safetensors.c (fs_*) or ft_sha256.c.
# Switching build configs needs `rm -rf build`, as for libmoltra.a.
INGOT_OBJDIR = build/ingot
INGOT_LIB    = $(INGOT_OBJDIR)/libpn_ingot.a
# Every codec source Ingot has (a new Ingot file links without a Makefile change).
INGOT_SRC = $(wildcard $(INGOT_DIR)/core/*.c $(INGOT_DIR)/codec/*.c $(INGOT_DIR)/container/*.c)
# CUDA: a coded Qwen4 trunk decodes on the dies at load (ingot_fc_decode through fc_cuda; the
# kernels are embedded in the regenerated PTX header). The fc_cuda adapter is Foundry's.
ifdef USE_CUDA
  INGOT_SRC += $(INGOT_DIR)/cuda/ingot_cuda_image.c $(INGOT_DIR)/cuda/ingot_cuda_walk_host.c \
	$(FOUNDRY)/cuda/ingot_cuda_fc.c
endif
INGOT_OBJS = $(addprefix $(INGOT_OBJDIR)/,$(notdir $(INGOT_SRC:.c=.o)))
INGOT_HDR  = $(wildcard $(INGOT_DIR)/*/*.h) $(FOUNDRY)/cuda/ingot_cuda_fc.h
INGOT_CFLAGS = -std=c11 -O2 $(ARCH_FLAGS) -Wall -Wextra -pedantic -pthread -I$(INGOT_ROOT) -I$(FOUNDRY) \
	-D_DARWIN_C_SOURCE -D_DEFAULT_SOURCE

# Pantheon Local (appliance mode, `pantheon local`). Its own folder; linked into
# the CLI with the serve (docs/local/README.md).
LOCAL_SRC = $(wildcard src/local/*.c)
# Monocypher 4.0.3 (lib/monocypher/README.md): Ed25519 + BLAKE2b for the catalog
# signature. Vendored, CC0-1.0 OR BSD-2-Clause.
MONOCYPHER_SRC = lib/monocypher/monocypher.c lib/monocypher/monocypher-ed25519.c
# POST /v1/audio/transcriptions: multipart parser, request / response bodies, the route.
QWEN3_ASR_SERVE_SRC = src/serve/multipart.c src/serve/transcription_request.c src/serve/openai_audio.c \
                      src/serve/openai_audio_stream.c src/serve/asr_backend.c src/serve/asr_gang.c
SERVE_SRC += $(QWEN3_ASR_SERVE_SRC)
# POST /v1/audio/generations (songs): request / response bodies, the route.
ACESTEP_SERVE_SRC = src/serve/music_backend.c src/serve/music_request.c src/serve/openai_music.c
# Narration: POST /v1/audio/speech, GET /v1/audio/voices, POST /v1/audio/voices/encode (the engine
# backend calls pn_tts_*).
TTS_SERVE_SRC = src/serve/speech_backend.c src/serve/speech_engine.c src/serve/speech_request.c src/serve/openai_speech.c \
                src/serve/openai_voice_encode.c
SERVE_SRC += $(TTS_SERVE_SRC)
# POST /v1/frames/interpolations (in-betweens of two keyframes): request / reply pieces, the route.
# FRAMES_*_SRC: a mutated copy in their place (tests/frames_route_mutants.sh, the red proof).
FRAMES_REQUEST_SRC ?= src/serve/frames_request.c
FRAMES_ROUTE_SRC ?= src/serve/openai_frames.c
FRAMES_ENGINE_SRC ?= src/serve/frames_engine.c
VIDEO_SERVE_SRC = src/serve/frames_backend.c $(FRAMES_ENGINE_SRC) $(FRAMES_REQUEST_SRC) $(FRAMES_ROUTE_SRC)
SERVE_SRC += $(VIDEO_SERVE_SRC)
# POST /v1/images/generations and /v1/images/edits (Z-Image): request / reply pieces, the route, the engine's backend.
IMAGES_SERVE_SRC = src/serve/images_backend.c src/serve/images_engine.c src/serve/images_request.c src/serve/openai_images.c \
	src/serve/zimage_stage.c
SERVE_SRC += $(IMAGES_SERVE_SRC)
SERVE_SRC += $(ACESTEP_SERVE_SRC)
SERVE_SRC += $(LOCAL_SRC) $(MONOCYPHER_SRC) $(INGOT_LIB)
# The frames route calls pn_png_* (src/image/, in DIFFUSION_LIB): listed again after the serve sources for GNU ld.
SERVE_SRC += $(DIFFUSION_LIB)
# make LOCAL_TEST_CATALOG_KEY=1: also trust tests/local/fixtures/test_catalog.pub.
# TEST ONLY — for the on-hardware e2e scripts; never for a shipped build.
ifdef LOCAL_TEST_CATALOG_KEY
  CFLAGS += -DPN_LOCAL_TEST_CATALOG_KEY
endif
# make LOCAL_TEST_LOAD_HOLD=1: a load waits while <state>/load_hold exists, so a test can stop it midway.
# TEST ONLY, like the key above.
ifdef LOCAL_TEST_LOAD_HOLD
  CFLAGS += -DPN_LOCAL_TEST_LOAD_HOLD
endif

# ============================================================
# Header dependencies — DISCOVERED, never hand-listed
#
# Every harness/test binary below is a one-shot whole-program compile whose
# prerequisites are .c files ONLY.  A changed HEADER therefore left make saying
# "is up to date" and handing back the PREVIOUS binary.
#
# For $(FOUNDRY)/cuda/fc_cuda_ptx.h — the GENERATED header carrying the
# embedded PTX for every CUDA kernel (regenerated on a CUDA host by
# cuda_kernels/Makefile) — that fails in the worst possible direction: the A/B
# reads 1.000x and the bit-exactness gate passes vacuously.  Both look like an
# honest "no change" rather than a broken build.
#
# The list is produced by find, NOT written by hand, so it cannot go stale the
# way this file's link lines already have once (Pantheon 8616f92, five targets
# with stale hand-maintained link lines).  It is deliberately over-approximate:
# these targets recompile every .c on every build anyway, so per-target
# precision would buy nothing.  The one place objects ARE compiled separately
# (libmoltra.a) uses real -MMD -MP depfiles instead.
#
# `pantheon` and `pantheon-convert` are .PHONY and so always rebuild — that is
# deliberate and is what keeps a flag change (USE_CUDA=1 etc., which make
# cannot see) from silently reusing a binary built with different flags.
# ============================================================
PN_HDR      := $(shell find -L src include cli tests -name '*.h' 2>/dev/null)
# Foundry's frozen ingot/ and its own third_party/ (an Ingot checkout Moltra does not build) are pruned.
FOUNDRY_HDR := $(shell find -L $(FOUNDRY) \( -name '.git' -o -path '$(FOUNDRY)/ingot' -o -path '$(FOUNDRY)/third_party' \) \
	-prune -o -name '*.h' -print 2>/dev/null)
INGOT_ALL_HDR := $(shell find -L $(INGOT_DIR) -name '*.h' -print 2>/dev/null)
ALL_HDR     := $(PN_HDR) $(FOUNDRY_HDR) $(INGOT_ALL_HDR) $(PN_PTX_HEADER)

# The regenerated PTX header (USE_CUDA=1, PN_PTX_REGEN on; see the CUDA block). A copy of
# foundry's cuda_kernels is built with foundry's own Makefile, which writes ../cuda/fc_cuda_ptx.h,
# i.e. $(PN_PTX_HEADER). Ingot's kernels are copied to the path ingot_decode.cu and ple_engram.cu
# include them from (../third_party/ingot/ingot/cuda). Fails the build when nvcc is missing or the Qwen4 kernels are absent.
ifneq ($(PN_PTX_HEADER),)
$(PN_PTX_HEADER): $(wildcard $(FOUNDRY)/cuda_kernels/*.cu $(FOUNDRY)/cuda_kernels/*.cuh) \
		$(wildcard $(INGOT_DIR)/cuda/*.cu $(INGOT_DIR)/cuda/*.cuh $(INGOT_DIR)/cuda/*.h) \
		$(FOUNDRY)/cuda_kernels/Makefile
	rm -rf $(PN_PTX_DIR)
	mkdir -p $(PN_PTX_DIR)/cuda $(PN_PTX_DIR)/third_party/ingot/ingot
	cp -R $(FOUNDRY)/cuda_kernels $(PN_PTX_DIR)/cuda_kernels
	cp -R $(INGOT_DIR)/cuda $(PN_PTX_DIR)/third_party/ingot/ingot/cuda
	rm -f $(PN_PTX_DIR)/cuda_kernels/*.ptx
	$(MAKE) -C $(PN_PTX_DIR)/cuda_kernels > $(PN_PTX_DIR)/regen.log 2>&1 || \
		{ tail -20 $(PN_PTX_DIR)/regen.log; rm -f $@; exit 1; }
	@for k in $(PN_PTX_KERNELS); do \
		grep -q "entry $$k" $@ || { echo "regenerated PTX lacks $$k" >&2; rm -f $@; exit 1; }; \
	done
	@echo "regenerated $@ from $(FOUNDRY)/cuda_kernels"
endif

# ============================================================
# PER-BACKEND OUTPUT NAMES — the three builds are three programs
#
# `make`, `make USE_CUDA=1` and `make USE_TT=1` produce binaries that cannot run
# each other's work, and until this block they all wrote ONE file, `pantheon`.
# Last build won, silently.  That is how a CPU-only binary came to sit at the
# path a deploy config named as its binary and serve a 35B
# MoE off a 2-core no-AVX Pentium with all 8 K80 dies idle at 0 MiB, for an
# unknown period, with measurements taken against it: a Tenstorrent session ran
# `rm -f pantheon && make USE_TT=1 pantheon` in that checkout, and a later bare
# `make` left a CPU build behind.
#
# So each backend gets its OWN name.  A TT build is now physically incapable of
# overwriting the deployed CUDA binary — it writes a different file.
#
# `pantheon` survives as a SYMLINK to whichever backend was built last, because
# deploy scripts, tests/serve_*.sh and the docs all name it.  The symlink keeps every
# existing invocation working AND fixes the damage case: a stray TT build now
# only re-points a link, so `ln -sfn pantheon-cuda pantheon` restores a CUDA
# deployment in one command instead of a ~10-minute CUDA rebuild.  The link is not the
# safety net, though — `pantheon --backend` is (check it in a deploy preflight),
# and the serve refuses to start when --dies names dies it cannot use.
#
# Combination builds get a combination name so no two configurations can ever
# collide on one path.
# ============================================================
PN_BACKEND_SUFFIX :=
ifdef USE_CUDA
  PN_BACKEND_SUFFIX := $(PN_BACKEND_SUFFIX)-cuda
endif
ifdef USE_TT
  PN_BACKEND_SUFFIX := $(PN_BACKEND_SUFFIX)-tt
endif
ifdef USE_METAL
  PN_BACKEND_SUFFIX := $(PN_BACKEND_SUFFIX)-metal
endif
ifeq ($(PN_BACKEND_SUFFIX),)
  PN_BACKEND_SUFFIX := -cpu
endif

# The engine is Moltra (formerly Pantheon). The binary is moltra-<backend>; every old
# name (pantheon-<backend>, ./pantheon, pantheon-convert) is a symlink to the new one,
# so deploy scripts, units and installs that call the old names keep working.
PN_BIN            := moltra$(PN_BACKEND_SUFFIX)
PN_OLD_BIN        := pantheon$(PN_BACKEND_SUFFIX)
PN_COMPAT_BIN     := moltra
PN_OLD_COMPAT_BIN := pantheon

# Every per-backend name this build system can emit — `clean` has to remove all
# of them, not just the one the current flags select, or a stale binary from
# another configuration outlives the clean that was supposed to remove it.
PN_BACKENDS := cpu cuda tt metal cuda-tt cuda-metal tt-metal cuda-tt-metal
PN_ALL_BINS := $(foreach b,$(PN_BACKENDS),moltra-$(b) pantheon-$(b))

# ============================================================
# Targets
# ============================================================

.PHONY: all clean test moltra pantheon moltra-convert pantheon-convert $(PN_BIN) $(PN_OLD_BIN) \
	ingot-pin-check ingot-shadow-check

all: moltra

# Moltra's third_party/ingot and Foundry's must pin one Ingot commit (tools/ingot_pin_check.sh).
# Order-only before every Ingot object, the binary, libmoltra.a and test; its own CI step too.
ingot-pin-check:
	@FOUNDRY=$(FOUNDRY) sh tools/ingot_pin_check.sh

# Every TU that includes an Ingot header reads it from $(INGOT_ROOT), never Foundry's frozen
# $(FOUNDRY)/ingot/ (an -I order slip would compile the frozen copy silently). Part of `make test`.
INGOT_SHADOW_TU := $(shell grep -l -E '^[[:space:]]*\#[[:space:]]*include "(ingot/|cuda/ingot_cuda_fc\.h)' \
	src/*.c src/*/*.c src/*/*/*.c tests/*.c 2>/dev/null)
INGOT_SHADOW_FROZEN := $(patsubst ./%,%,$(FOUNDRY))/ingot/
ingot-shadow-check:
	@mkdir -p build
	@d=build/ingot_shadow.deps; : > $$d; \
	for f in $(INGOT_SHADOW_TU); do \
	    $(CC) $(CFLAGS) -MM -MG $$f >> $$d || { echo "ingot-shadow-check: -MM failed: $$f" >&2; exit 1; }; \
	done; \
	for f in $(INGOT_SRC); do \
	    $(CC) $(INGOT_CFLAGS) -MM -MG $$f >> $$d || { echo "ingot-shadow-check: -MM failed: $$f" >&2; exit 1; }; \
	done; \
	bad=$$(tr ' \\' '\n\n' < $$d | sed 's|^\./||' | grep -F '$(INGOT_SHADOW_FROZEN)' | sort -u); \
	if [ -n "$$bad" ]; then \
	    echo "ingot-shadow-check: FAIL, these resolve to Foundry's frozen ingot/ (put -I$(INGOT_ROOT) before -I$(FOUNDRY)):" >&2; \
	    echo "$$bad" >&2; exit 1; \
	fi; \
	echo "ingot-shadow-check: ok ($(words $(INGOT_SHADOW_TU) $(INGOT_SRC)) TUs, every Ingot header from $(INGOT_ROOT))"

# CLI binary, named for its backend.  PHONY (as `pantheon` always was): make
# cannot see a flag change, so a rebuild is the only thing that keeps
# USE_CUDA=1 from silently reusing a CPU object graph.
$(PN_BIN): cli/main.c cli/transcribe.c $(PN_SRC) $(SERVE_SRC) $(FOUNDRY_SRC) $(PN_PTX_HEADER) | ingot-pin-check
	$(CC) $(CFLAGS) -o $@ cli/main.c cli/transcribe.c $(PN_SRC) $(SERVE_SRC) $(FOUNDRY_SRC) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)
	@echo "built $@ (backend $(PN_BACKEND_SUFFIX:-%=%), commit $(PN_BUILD_COMMIT)$(PN_BUILD_DIRTY))"

# `make moltra` leaves something runnable at ./moltra — a symlink, so the OTHER
# backends' binaries survive it. It also points the old names at the new binary:
# ./pantheon-<backend> and ./pantheon. rm-then-ln rather than `ln -sfn`: a deployed
# ./pantheon or ./pantheon-cuda is a regular FILE until the first build after the
# rename, and rm-then-ln replaces both a file and a link identically on GNU and BSD.
# `make pantheon` and `make pantheon-<backend>` still work and do the same.
moltra: $(PN_BIN)
	@rm -f $(PN_COMPAT_BIN) $(PN_OLD_BIN) $(PN_OLD_COMPAT_BIN)
	@ln -s $(PN_BIN) $(PN_COMPAT_BIN)
	@ln -s $(PN_BIN) $(PN_OLD_BIN)
	@ln -s $(PN_BIN) $(PN_OLD_COMPAT_BIN)
	@echo "./$(PN_COMPAT_BIN), ./$(PN_OLD_BIN), ./$(PN_OLD_COMPAT_BIN) -> $(PN_BIN)  (verify with: ./$(PN_COMPAT_BIN) --backend)"

pantheon $(PN_OLD_BIN): moltra

# `make pantheon-cuda` WITHOUT USE_CUDA=1 must not quietly produce a CPU binary
# wearing a CUDA name — that is precisely the confusion the rename exists to
# remove, and it would be worse than the original bug because the file name
# would now be an active lie. Every backend name that is not the one these flags
# select refuses and prints the flag it wanted.
PN_WRONG_FLAG_BINS := $(filter-out $(PN_BIN) $(PN_OLD_BIN),$(PN_ALL_BINS))
.PHONY: $(PN_WRONG_FLAG_BINS)
$(PN_WRONG_FLAG_BINS):
	@echo "make: '$@' needs its backend flag — these flags build $(PN_BIN)." >&2
	@echo "  cuda:  make USE_CUDA=1        tt:  make USE_TT=1" >&2
	@echo "  metal: make USE_METAL=1       cpu: make" >&2
	@false

# ============================================================
# Static library for embedding in another program — same objects as the CLI
# minus cli/main.c. Build with the SAME flags you intend to link against, e.g.:
#   make USE_BLAS=1 USE_THREADS=1 libmoltra.a
# then link: -lmoltra <Accelerate/Metal/openblas as used> -lm
# libpantheon.a (-lpantheon) is a symlink to it, and include/pantheon.h includes moltra.h.
# ============================================================
LIB_OBJDIR = build/lib
LIB_C_ONLY = $(filter %.c,$(PN_SRC) $(SERVE_SRC) $(FOUNDRY_SRC))
LIB_OBJS   = $(patsubst %,$(LIB_OBJDIR)/%.o,$(LIB_C_ONLY))
ifdef USE_METAL
LIB_OBJS  += $(patsubst %,$(LIB_OBJDIR)/%.o,$(METAL_SRC))
endif
# The Ingot objects (safetensors comes from FOUNDRY_SRC), and the oracle objects.
LIB_OBJS  += $(INGOT_OBJS) $(ORACLE_OBJS) $(DIFFUSION_OBJS) $(ZIMAGE_OBJS) $(ACESTEP_OBJS) $(RIFE_OBJS)
LIB_DEPS   = $(LIB_OBJS:.o=.d)

# Host tests link these objects (the same ones libmoltra.a is made of) instead of recompiling the
# engine's sources in every test: the .c files become build/lib objects, anything else (the
# strict-FP archives, Metal units) is passed through unchanged, in the same order as before.
#
# A red build (a -D<NAME>_RED or _MUT define in CC or CFLAGS: make CC="cc -DPN_X_RED=1" tests/t) must reach the
# units that read the macro, so those units, and only those, are compiled from source into their own object
# dir, build/lib-red-<hash of the defines>/. Every other unit stays the shared object. Without such a define
# RED_DEFS is empty and nothing here costs anything. tests/red_guard.sh proves every red macro lands.
red_empty :=
red_space := $(red_empty) $(red_empty)
red_def_name = $(firstword $(subst =, ,$(patsubst -D%,%,$(1))))
RED_DEFS := $(sort $(foreach d,$(filter -D%,$(CC) $(CFLAGS)),$(if $(or $(filter %_RED %_MUT,$(call red_def_name,$(d))),$(findstring _RED_,$(call red_def_name,$(d))),$(findstring _MUT_,$(call red_def_name,$(d)))),$(d))))
RED_PAT = $(subst $(red_space),|,$(strip $(foreach d,$(RED_DEFS),$(call red_def_name,$(d)))))
RED_UNITS := $(if $(RED_DEFS),$(shell FOUNDRY='$(FOUNDRY)' sh tests/red_units.sh '$(RED_PAT)' $(LIB_C_ONLY)))
RED_OBJDIR := $(if $(RED_DEFS),build/lib-red-$(word 1,$(shell echo '$(RED_DEFS)' | cksum)))
lib_obj = $(foreach s,$(1),$(if $(filter %.c,$(s)),$(if $(filter $(s),$(RED_UNITS)),$(RED_OBJDIR),$(LIB_OBJDIR))/$(s).o,$(s)))
PN_OBJ      = $(call lib_obj,$(PN_SRC))
SERVE_OBJ   = $(call lib_obj,$(SERVE_SRC))
FOUNDRY_OBJ = $(call lib_obj,$(FOUNDRY_SRC))

# Real depfiles: these are the only separately-compiled objects in the build,
# so the precise mechanism applies.  -MMD writes
# build/lib/<path>.c.d beside the object; -MP adds phony targets so a DELETED
# header does not wedge the build.
$(LIB_OBJDIR)/%.c.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -MMD -MP -c $< -o $@
.PHONY: red-info lib-c-only
red-info:
	@echo $(RED_OBJDIR) $(RED_UNITS)
lib-c-only:
	@echo $(LIB_C_ONLY)
ifneq ($(RED_UNITS),)
$(RED_OBJDIR)/%.c.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -MMD -MP -c $< -o $@
-include $(patsubst %,$(RED_OBJDIR)/%.d,$(RED_UNITS))
endif

# Same mechanism for the Objective-C Metal units.  A pattern rule, not one rule
# per file, so a new kernel family unit needs no Makefile edit.
$(LIB_OBJDIR)/%.m.o: %.m
	@mkdir -p $(dir $@)
	$(CC) $(OBJCFLAGS) -MMD -MP -c $< -o $@

-include $(LIB_DEPS)

# The regenerated PTX header exists before any object compiles: fc_cuda.c includes it through
# -iquote, and without it there the include falls back to foundry's checked-in copy (which can
# lack kernels). The depfiles then rebuild what includes it when it is regenerated.
ifneq ($(PN_PTX_HEADER),)
$(LIB_OBJS): | $(PN_PTX_HEADER)
endif

libmoltra.a: $(LIB_OBJS) | ingot-pin-check
	ar rcs $@ $(LIB_OBJS)
ifneq ($(PN_PTX_HEADER),)
	@for k in $(PN_PTX_KERNELS); do \
		grep -q "entry $$k" $@ || { echo "$@ lacks $$k: built against a stale PTX header" >&2; rm -f $@; exit 1; }; \
	done
endif
	@rm -f libpantheon.a
	@ln -s libmoltra.a libpantheon.a
	@echo "built $@ (public header: include/moltra.h)"

# A program embedding libmoltra.a (moltra.h only, plus the GGUF writer to make its tiny model).
tests/test_lib_embed: tests/test_lib_embed.c libmoltra.a $(FOUNDRY)/tt/convert/ft_gguf_write.c
	$(CC) $(CFLAGS) -o $@ tests/test_lib_embed.c $(FOUNDRY)/tt/convert/ft_gguf_write.c libmoltra.a \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)
	@echo "link with: -lmoltra $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA) -lm"

libpantheon.a: libmoltra.a
	@rm -f $@
	@ln -s libmoltra.a $@

# The Ingot archive (INGOT_SRC above), with the codec's own flags.
define INGOT_OBJ_RULE
$(INGOT_OBJDIR)/$(notdir $(1:.c=.o)): $(1) $(INGOT_HDR) | ingot-pin-check
	@mkdir -p $(INGOT_OBJDIR)
	$$(CC) $$(INGOT_CFLAGS) -c $(1) -o $$@
endef
$(foreach s,$(INGOT_SRC),$(eval $(call INGOT_OBJ_RULE,$(s))))

$(INGOT_LIB): $(INGOT_OBJS)
	@rm -f $@
	ar rcs $@ $(INGOT_OBJS)

# The oracle archive (ORACLE_SRC above), with its strict FP flags.
define ORACLE_OBJ_RULE
$(ORACLE_OBJDIR)/$(notdir $(1:.c=.o)): $(1) $(ALL_HDR)
	@mkdir -p $(ORACLE_OBJDIR)
	$$(CC) $$(ORACLE_CFLAGS) -c $(1) -o $$@
endef
$(foreach s,$(ORACLE_SRC),$(eval $(call ORACLE_OBJ_RULE,$(s))))

$(ORACLE_LIB): $(ORACLE_OBJS)
	@rm -f $@
	ar rcs $@ $(ORACLE_OBJS)

# The diffusion archive (DIFFUSION_SRC above), with the oracle's strict FP flags.
define DIFFUSION_OBJ_RULE
$(DIFFUSION_OBJDIR)/$(notdir $(1:.c=.o)): $(1) $(ALL_HDR)
	@mkdir -p $(DIFFUSION_OBJDIR)
	$$(CC) $$(DIFFUSION_CFLAGS) -c $(1) -o $$@
endef
$(foreach s,$(DIFFUSION_SRC),$(eval $(call DIFFUSION_OBJ_RULE,$(s))))

$(DIFFUSION_LIB): $(DIFFUSION_OBJS)
	@rm -f $@
	ar rcs $@ $(DIFFUSION_OBJS)

# The Z-Image archive (ZIMAGE_SRC above).
define ZIMAGE_OBJ_RULE
$(ZIMAGE_OBJDIR)/$(notdir $(1:.c=.o)): $(1) $(ALL_HDR)
	@mkdir -p $(ZIMAGE_OBJDIR)
	$$(CC) $$(ZIMAGE_CFLAGS) -c $(1) -o $$@
endef
$(foreach s,$(ZIMAGE_SRC),$(eval $(call ZIMAGE_OBJ_RULE,$(s))))

$(ZIMAGE_LIB): $(ZIMAGE_OBJS)
	@mkdir -p $(ZIMAGE_OBJDIR)
	@rm -f $@
	ar rcs $@ $(ZIMAGE_OBJS)

# The ACE-Step archive (ACESTEP_LIB_SRC above).
define ACESTEP_OBJ_RULE
$(ACESTEP_OBJDIR)/$(notdir $(1:.c=.o)): $(1) $(ALL_HDR)
	@mkdir -p $(ACESTEP_OBJDIR)
	$$(CC) $$(ZIMAGE_CFLAGS) -c $(1) -o $$@
endef
$(foreach s,$(ACESTEP_LIB_SRC),$(eval $(call ACESTEP_OBJ_RULE,$(s))))

$(ACESTEP_LIB): $(ACESTEP_OBJS)
	@mkdir -p $(ACESTEP_OBJDIR)
	@rm -f $@
	ar rcs $@ $(ACESTEP_OBJS)

# The RIFE archive (RIFE_SRC above).
define RIFE_OBJ_RULE
$(RIFE_OBJDIR)/$(notdir $(1:.c=.o)): $(1) $(ALL_HDR)
	@mkdir -p $(RIFE_OBJDIR)
	$$(CC) $$(RIFE_CFLAGS) -c $(1) -o $$@
endef
$(foreach s,$(RIFE_SRC),$(eval $(call RIFE_OBJ_RULE,$(s))))

$(RIFE_LIB): $(RIFE_OBJS)
	@mkdir -p $(RIFE_OBJDIR)
	@rm -f $@
	ar rcs $@ $(RIFE_OBJS)

# Pantheon Local tests that link the whole serve (their link rule is below); the suite finds them by
# pattern like every other test.
LOCAL_TESTS_FULL = tests/test_local_empty_start tests/test_local_hw_report tests/test_local_keys \
	tests/test_local_flow tests/test_local_reload_placement tests/test_local_replicas \
	tests/test_local_load_progress tests/test_load_guard tests/test_local_unit_types \
	tests/test_load_budget_release tests/test_local_replica_pin tests/test_replica_pin_serve \
	tests/test_local_pairing_devices tests/test_local_people_routes tests/test_local_hook_adopt \
	tests/test_local_host_routes tests/test_local_session_routes tests/test_local_relay_routes \
	tests/test_local_state_root
# P2P downloads + seeding, two boxes over the LAN (real tswarm).
LOCAL_TESTS_FULL += tests/test_local_p2p
# Box identity key + signed challenge.
LOCAL_TESTS_FULL += tests/test_local_box_identity
# People registry P5: loads, keys and seats by person.
LOCAL_TESTS_FULL += tests/test_local_loads_by_person tests/test_local_serve_principal \
	tests/test_local_seats
# Desktop mode: the mac-cpu budget, the fit refusal, load cancel.
LOCAL_TESTS_FULL += tests/test_local_desktop_fit
# Desktop mode: a mac-metal-* profile asks the engine for Metal.
LOCAL_TESTS_FULL += tests/test_local_metal_profile
LOCAL_KEYED_TESTS = tests/test_local_flow tests/test_local_unit_types tests/test_local_p2p tests/test_local_desktop_load
LOCAL_KEYED_SRC   = src/local/local_load.c src/local/catalog.c src/local/catalog_manifest.c

# Build + run tests. Every tests/test_*.c is a host test that `make test` builds and runs, except
# TESTS_NOT_IN_SUITE (run by hand: GPU, TT card, model file or long runs) and TESTS_BUILD_ONLY. A new
# test needs only its build rule. A test run with flags or env (selftests, red runs) lists its
# commands in TEST_RUNS_<name>, in order, joined with &&.
TESTS_NOT_IN_SUITE = \
	test_qwen3_asr_ops_cuda \
	test_rife_ops_cuda \
	test_llama_cuda_dense \
	test_2die_swap \
	test_batch_decode_correct \
	test_batch_decoder \
	test_batch_verify_exact \
	test_chat_parity_gate \
	test_cuda_dense_slots \
	test_cuda_spec_step \
	test_fttw_oracle \
	test_gdn_layout \
	test_gdnc_compact \
	test_gen_bench \
	test_gen_threads \
	test_grammar_arm_window \
	test_graph_capture_concurrency \
	test_kernel_parity \
	test_memwatch \
	test_pd_overlap_engine_qwen35 \
	test_prefill \
	test_prefill_abort_resume_qwen35 \
	test_prefix_cache_qwen35 \
	test_q6k_parity \
	test_qmv_threads \
	test_qwen35_slots_fused \
	test_qwen4exp_forward_cuda \
	test_qwen4exp_forward_cuda_wide \
	test_qwen4exp_hc_cuda \
	test_qwen4exp_mtp_cuda \
	test_qwen4exp_mtp_cuda_wide \
	test_qwen4exp_ple_cuda \
	test_qwen4exp_prefill_cuda \
	test_qwen4exp_prefill_cuda_wide \
	test_qwen4exp_slots_cuda \
	test_qwen4exp_slots_cuda_wide \
	test_sampler_parity \
	test_sampler_row_hint \
	test_serve_sched_prefix_cache \
	test_serve_sched_qwen35 \
	test_serve_sched_session_switch \
	test_slot_free_bind_qwen35 \
	test_sparse_sampler_identity \
	test_spec_batch \
	test_spec_decode \
	test_spec_generate \
	test_spec_qwen35 \
	test_topn_row_exact \
	test_topn_tail_sampler \
	test_tt_boot_guard_leftover \
	test_tt_bridge_gate \
	test_tt_eltwise_join \
	test_tt_family_guard \
	test_tt_gdn_verify_slots \
	test_tt_group_pull \
	test_tt_ikattn_split \
	test_tt_inkling_defaults \
	test_tt_issue_census \
	test_tt_inkling_moe \
	test_tt_kv_append_split \
	test_tt_kv_rotate \
	test_tt_mixw_arm \
	test_tt_moe_split \
	test_tt_oncard_dispatch \
	test_tt_prefill_parity \
	test_tt_q38_conv_share \
	test_tt_q38_fit \
	test_tt_q38_l2 \
	test_tt_q38_reserve \
	test_tt_swiglu_fuse \
	test_turn_checkpoint_qwen35 \
	test_two_pass_parity_gate \
	test_users_qwen35 \
	test_verify_batch
# Built, not run.
TESTS_BUILD_ONLY = test_serve_spec_lookup test_tt_name_list test_tt_stage_pipeline
HOST_TESTS_ALL = $(filter-out $(addprefix tests/,$(TESTS_NOT_IN_SUITE)),$(patsubst %.c,%,$(sort $(wildcard tests/test_*.c)))) \
	tests/test_qwen35moe_metal_coverage_fake
# CI splits the suite across runners: TEST_SHARDS=N TEST_SHARD=i (0..N-1) builds and runs every Nth test
# of the list, starting at i. Every test lands in exactly one shard; unset runs them all. The slowest
# tests (seconds on a 2-vCPU runner, 180 / 128 / 63 / 37 / 31 / 25) come first, so six shards get one each.
TESTS_HEAVY = tests/test_sampler_short_row tests/test_grammar_dense_shortlist tests/test_sampler_margin_draw \
	tests/test_dequant_props tests/test_grammar_exact_bound tests/test_openai_speech
TEST_SHARDS ?= 1
TEST_SHARD  ?= 0
ifeq ($(TEST_SHARDS),1)
HOST_TESTS = $(HOST_TESTS_ALL)
else
# test_tts_qwen3tts reads the checkpoint test_qwen3tts_model writes: it always runs in the same shard, after it.
HOST_TESTS_ORDERED = $(filter $(HOST_TESTS_ALL),$(TESTS_HEAVY)) $(filter-out $(TESTS_HEAVY) tests/test_tts_qwen3tts,$(HOST_TESTS_ALL))
HOST_TESTS_PICKED = $(shell echo '$(HOST_TESTS_ORDERED)' | tr ' ' '\n' | awk -v i=$(TEST_SHARD) -v n=$(TEST_SHARDS) '(NR-1)%n==i')
HOST_TESTS = $(HOST_TESTS_PICKED) $(if $(filter tests/test_qwen3tts_model,$(HOST_TESTS_PICKED)),tests/test_tts_qwen3tts)
endif
HOST_TEST_RUNS = $(filter-out $(addprefix tests/,$(TESTS_BUILD_ONLY)),$(HOST_TESTS))

TEST_RUNS_test_tiled_fast_decode = ./tests/test_tiled_fast_decode && PN_TILED_RED=1 ./tests/test_tiled_fast_decode
TEST_RUNS_test_grammar_topn_sampler = ./tests/test_grammar_topn_sampler && ./tests/test_grammar_topn_sampler --selftest
TEST_RUNS_test_topn_surgery = ./tests/test_topn_surgery && ./tests/test_topn_surgery --selftest
TEST_RUNS_test_grammar_exact_bound = ./tests/test_grammar_exact_bound && ./tests/test_grammar_exact_bound --red && ./tests/test_grammar_exact_bound --selftest
TEST_RUNS_test_grammar_dense_shortlist = ./tests/test_grammar_dense_shortlist && ./tests/test_grammar_dense_shortlist --red && ./tests/test_grammar_dense_shortlist --selftest && ./tests/test_grammar_dense_shortlist --red-hint
TEST_RUNS_test_grammar_select_shortlist = ./tests/test_grammar_select_shortlist && ./tests/test_grammar_select_shortlist --selftest
TEST_RUNS_test_sampler_margin_draw = ./tests/test_sampler_margin_draw && ./tests/test_sampler_margin_draw --selftest && ./tests/test_sampler_margin_draw --red-wrong
TEST_RUNS_test_sampler_short_row = ./tests/test_sampler_short_row && ./tests/test_sampler_short_row --selftest && ./tests/test_sampler_short_row --red-margin && ./tests/test_sampler_short_row --red-greedy
TEST_RUNS_test_spec_draft_aim = ./tests/test_spec_draft_aim && ! PN_TT_RED=aim_wrong_pair ./tests/test_spec_draft_aim > /dev/null
TEST_RUNS_test_spec_sampling_rule = ./tests/test_spec_sampling_rule && ./tests/test_spec_sampling_rule --selftest
TEST_RUNS_test_spec_rule_grammar = ./tests/test_spec_rule_grammar && ! PN_TT_RED=spec_q_unmasked ./tests/test_spec_rule_grammar > /dev/null && ! PN_TT_RED=gspec_draft_unstepped ./tests/test_spec_rule_grammar > /dev/null
TEST_RUNS_test_spec_mtp_couple = ./tests/test_spec_mtp_couple && ./tests/test_spec_mtp_couple --selftest
TEST_RUNS_test_spec_grammar_draw = ./tests/test_spec_grammar_draw && ./tests/test_spec_grammar_draw --selftest
TEST_RUNS_test_spec_grammar_draw_short = ./tests/test_spec_grammar_draw_short && ./tests/test_spec_grammar_draw_short --selftest
TEST_RUNS_test_bs_prefill_rr = QWEN35_BS_TURN_SHORTEST=0 ./tests/test_bs_prefill_rr && QWEN35_BS_TURN_SHORTEST=0 QWEN35_BS_PREFILL_RR_MS=50 ./tests/test_bs_prefill_rr && ./tests/test_bs_prefill_rr && QWEN35_BS_PREFILL_RR_MS=50 ./tests/test_bs_prefill_rr
TEST_RUNS_test_think_flip_backlog = ./tests/test_think_flip_backlog && ./tests/test_think_flip_backlog --red
TEST_RUNS_test_tt_timeline_e2e = ./tests/test_tt_timeline_e2e off && ./tests/test_tt_timeline_e2e on && ./tests/test_tt_timeline_e2e red && ./tests/test_tt_timeline_e2e full
TEST_RUNS_test_kld_math = ./tests/test_kld_math && ! ./tests/test_kld_math.red > /dev/null
TEST_RUNS_test_graph_capture_retry = ./tests/test_graph_capture_retry && ./tests/test_graph_capture_retry --latch
TEST_RUNS_test_attn_ring_retry = ./tests/test_attn_ring_retry && ./tests/test_attn_ring_retry --latch
TEST_RUNS_test_mtp_ring_clear = ./tests/test_mtp_ring_clear && ./tests/test_mtp_ring_clear --no-clear
TEST_RUNS_test_zimage_stage = ./tests/test_zimage_stage && ./tests/test_zimage_stage --red-drop 2>&1 | grep -q 'FAIL: C: DiT + HTTP stage' && ./tests/test_zimage_stage --red-stuck 2>&1 | grep -q 'FAIL: C: the stage server stops'

test_runs = $(or $(TEST_RUNS_$(notdir $(1))),./$(1))
define newline


endef

test: ingot-pin-check ingot-shadow-check $(HOST_TESTS)
	@echo "host tests: $(words $(HOST_TEST_RUNS)) run, $(words $(HOST_TESTS)) built (shard $(TEST_SHARD) of $(TEST_SHARDS))"
	$(foreach t,$(HOST_TEST_RUNS),$(call test_runs,$(t))$(newline))

tests/test_build: tests/test_build.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_build.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/test_pn_diff_rng: tests/test_pn_diff_rng.c $(DIFFUSION_LIB) $(FOUNDRY)/tt/convert/ft_sha256.c $(ALL_HDR)
	$(CC) $(DIFFUSION_CFLAGS) -o $@ tests/test_pn_diff_rng.c $(DIFFUSION_LIB) $(FOUNDRY)/tt/convert/ft_sha256.c -lm

tests/test_pn_diff_sched: tests/test_pn_diff_sched.c $(DIFFUSION_LIB) $(ALL_HDR)
	$(CC) $(DIFFUSION_CFLAGS) -o $@ tests/test_pn_diff_sched.c $(DIFFUSION_LIB) -lm

tests/test_pn_dit_ops: tests/test_pn_dit_ops.c $(DIFFUSION_LIB) $(ALL_HDR)
	$(CC) $(DIFFUSION_CFLAGS) -o $@ tests/test_pn_dit_ops.c $(DIFFUSION_LIB) -lm $(LDFLAGS) $(LDFLAGS_BLAS)

tests/test_pn_image: tests/test_pn_image.c $(DIFFUSION_LIB) $(ALL_HDR)
	$(CC) $(DIFFUSION_CFLAGS) -o $@ tests/test_pn_image.c $(DIFFUSION_LIB) -lm

# Strict FP (no contraction): the test re-runs the sampler's Euler loop by hand and compares bytes.
tests/test_zimage_model: tests/test_zimage_model.c tests/zimage_tiny.h $(PN_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	$(CC) $(ORACLE_LINK_CFLAGS) -fno-fast-math -ffp-contract=off -o $@ tests/test_zimage_model.c $(PN_SRC) $(FOUNDRY_SRC) $(FOUNDRY)/tt/convert/ft_gguf_write.c \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/test_zimage_sample: tests/test_zimage_sample.c tests/zimage_tiny.h $(PN_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	$(CC) $(ORACLE_LINK_CFLAGS) -fno-fast-math -ffp-contract=off -o $@ tests/test_zimage_sample.c $(PN_SRC) $(FOUNDRY_SRC) $(FOUNDRY)/tt/convert/ft_gguf_write.c \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/test_llama_view_lazy: tests/test_llama_view_lazy.c tests/zimage_tiny.h $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_llama_view_lazy.c $(PN_OBJ) $(FOUNDRY_OBJ) $(FOUNDRY)/tt/convert/ft_gguf_write.c \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/test_llama_hidden_rows: tests/test_llama_hidden_rows.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_llama_hidden_rows.c $(PN_OBJ) $(FOUNDRY_OBJ) $(FOUNDRY)/tt/convert/ft_gguf_write.c \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/test_zimage_convert: tests/test_zimage_convert.c $(ZIMAGE_CONVERT_SRC) $(FOUNDRY)/safetensors/safetensors.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_zimage_convert.c $(ZIMAGE_CONVERT_SRC) $(FOUNDRY)/safetensors/safetensors.c -lm

tests/test_gguf: tests/test_gguf.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_gguf.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/test_gguf_layer_bytes: tests/test_gguf_layer_bytes.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_gguf_layer_bytes.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/test_admission_reserve: tests/test_admission_reserve.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_admission_reserve.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The memory watcher reads fixed host numbers (tests/host_signals_fixed_stub.c), not this machine's.
CONTEXT_BUDGET_OBJ = $(filter-out $(call lib_obj,src/core/mem/pn_host_signals.c),$(PN_OBJ))
tests/test_context_budget: tests/test_context_budget.c src/serve/context_over_budget.c tests/host_signals_fixed_stub.c $(CONTEXT_BUDGET_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_context_budget.c src/serve/context_over_budget.c tests/host_signals_fixed_stub.c \
		$(CONTEXT_BUDGET_OBJ) $(FOUNDRY_OBJ) -lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The per-turn reasoning plan (answer reserve + line-end close); header-only.
tests/test_reasoning_budget: tests/test_reasoning_budget.c src/serve/reasoning_budget.h
	$(CC) $(CFLAGS) -o $@ tests/test_reasoning_budget.c

tests/test_host_admission: tests/test_host_admission.c src/core/mem/pn_host_admission.c src/core/mem/pn_host_signals.c src/core/mem/pn_host_admission.h
	$(CC) $(CFLAGS) -o $@ tests/test_host_admission.c src/core/mem/pn_host_admission.c \
		src/core/mem/pn_host_signals.c -lpthread

tests/test_die_layer_split: tests/test_die_layer_split.c src/accel/die_layer_split.c src/accel/die_layer_split.h
	$(CC) $(CFLAGS) -o $@ tests/test_die_layer_split.c src/accel/die_layer_split.c -lm

tests/test_tp_head_split_flags: tests/test_tp_head_split_flags.c src/accel/tp_head_split_flags.h
	$(CC) $(CFLAGS) -o $@ tests/test_tp_head_split_flags.c

tests/test_qwen35_die_projection: tests/test_qwen35_die_projection.c src/models/qwen35moe_die_projection.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen35_die_projection.c src/models/qwen35moe_die_projection.c -lm

tests/test_die_scratch_ctx: tests/test_die_scratch_ctx.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_die_scratch_ctx.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/test_arena: tests/test_arena.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_arena.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/test_qmv: tests/test_qmv.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qmv.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/test_simd: tests/test_simd.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_simd.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Clean-room property tests for the CPU vector kernels (spec-derived, flag-independent).
tests/test_simd_props: tests/test_simd_props.c src/accel/simd.c src/accel/simd.h \
		src/formats/gguf_dequant.c src/formats/gguf.c src/core/pn_log.c src/formats/gguf_dequant.h src/formats/gguf.h
	$(CC) $(CFLAGS) -o $@ tests/test_simd_props.c src/accel/simd.c \
		src/formats/gguf_dequant.c src/formats/gguf.c src/core/pn_log.c $(TILED_SRC) $(HOST_ADMIT_SRC) -lm

tests/test_chat: tests/test_chat.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_chat.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# FRAME CAPTURE: a forced-close turn whose compelled XML frame swallowed the
# call the model was still writing. Synthetic fixtures in the observed failure
# shapes (tests/frame_capture_fixtures.h). Same deps as the parser
# suite below — pure C, no engine/model/CUDA.
tests/test_frame_capture: tests/test_frame_capture.c tests/frame_capture_fixtures.h src/serve/tool_calling.c src/serve/request_id.c src/serve/json_value_grammar.c src/serve/json_reader.c src/serve/json_writer.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_frame_capture.c src/serve/tool_calling.c src/serve/request_id.c src/serve/json_value_grammar.c src/serve/json_reader.c src/serve/json_writer.c \
		-lm $(LDFLAGS)

# tc_parse_tool_calls (+ render) is pure C string parsing over the JSON DOM;
# links only the three serve string modules, no engine/model/CUDA deps.
tests/test_tool_calling: tests/test_tool_calling.c tests/abandoned_call_fixture.h src/serve/tool_calling.c src/serve/request_id.c src/serve/json_value_grammar.c src/serve/json_reader.c src/serve/json_writer.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_tool_calling.c src/serve/tool_calling.c src/serve/request_id.c src/serve/json_value_grammar.c src/serve/json_reader.c src/serve/json_writer.c \
		-lm $(LDFLAGS)

# Structurally-wrong tool-call shapes (leaked dialect tail / reasoning leak /
# missing + unknown name) and the truncated-JSON argument repair — the two
# serve-side items from the Qwen harness audit. Same deps as the parser suite
# above: pure C, no engine/model/CUDA.
tests/test_tool_call_defects: tests/test_tool_call_defects.c src/serve/tool_calling.c src/serve/request_id.c src/serve/json_value_grammar.c src/serve/json_reader.c src/serve/json_writer.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_tool_call_defects.c src/serve/tool_calling.c src/serve/request_id.c src/serve/json_value_grammar.c src/serve/json_reader.c src/serve/json_writer.c \
		-lm $(LDFLAGS)

# Truncated tool calls: the grammar and the parser must agree about where a value
# ended, and a call the grammar never closed must not be handed back as a call.
# The only test that links BOTH halves — the defect lives in the gap between
# them. Still pure C: no engine/model/CUDA.
tests/test_tool_call_truncation: tests/test_tool_call_truncation.c src/serve/tool_calling.c src/serve/request_id.c src/serve/json_value_grammar.c src/serve/tool_grammar.c src/serve/tool_param_empty_value_rule.c src/serve/field_pattern.c src/serve/json_reader.c src/serve/json_writer.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_tool_call_truncation.c src/serve/tool_calling.c src/serve/request_id.c src/serve/json_value_grammar.c src/serve/tool_grammar.c src/serve/tool_param_empty_value_rule.c src/serve/field_pattern.c src/serve/json_reader.c src/serve/json_writer.c \
		-lm $(LDFLAGS)

# EMPTY IS NOT ABSENT: a parameter the model CLOSED around an empty value is
# emitted as "" rather than dropped, so the client can tell "the model meant
# empty" (edit's new_string:"" is a deletion) from "the argument never arrived"
# (a truncated call, which the client charges against a task-ending budget).
# Pure C string parsing over the JSON DOM — no engine/model/CUDA.
tests/test_empty_argument: tests/test_empty_argument.c src/serve/tool_calling.c src/serve/request_id.c src/serve/json_value_grammar.c src/serve/json_reader.c src/serve/json_writer.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_empty_argument.c src/serve/tool_calling.c src/serve/request_id.c src/serve/json_value_grammar.c src/serve/json_reader.c src/serve/json_writer.c \
		-lm $(LDFLAGS)

# Incremental JSON-value well-formedness walk — the shared core that makes a
# container-typed tool argument unfailable (grammar side) and its raw splice
# safe (parser side).  Pure C, libc-only: no engine/model/CUDA, fully local.
tests/test_json_value_grammar: tests/test_json_value_grammar.c src/serve/json_value_grammar.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_json_value_grammar.c src/serve/json_value_grammar.c \
		-lm $(LDFLAGS)

# Grammar-constrained tool decoding FSM. Pure C string/DOM parsing
# over the tools schema; links only the grammar module + the JSON reader — no
# engine/model/CUDA deps, fully local.
tests/test_tool_grammar: tests/test_tool_grammar.c src/serve/tool_grammar.c src/serve/tool_calling.c src/serve/request_id.c src/serve/json_value_grammar.c src/serve/tool_param_empty_value_rule.c src/serve/field_pattern.c src/serve/json_reader.c src/serve/json_writer.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_tool_grammar.c src/serve/tool_grammar.c src/serve/tool_calling.c src/serve/request_id.c src/serve/json_value_grammar.c src/serve/tool_param_empty_value_rule.c src/serve/field_pattern.c src/serve/json_reader.c src/serve/json_writer.c \
		-lm $(LDFLAGS)

tests/test_tool_grammar_reasoned: tests/test_tool_grammar_reasoned.c src/serve/tool_grammar.c src/serve/json_value_grammar.c src/serve/tool_param_empty_value_rule.c src/serve/field_pattern.c src/serve/json_reader.c src/serve/json_writer.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_tool_grammar_reasoned.c src/serve/tool_grammar.c src/serve/json_value_grammar.c src/serve/tool_param_empty_value_rule.c src/serve/field_pattern.c src/serve/json_reader.c src/serve/json_writer.c \
		-lm $(LDFLAGS)

tests/test_tool_grammar_json_reasoned: tests/test_tool_grammar_json_reasoned.c src/serve/tool_grammar_json.c src/serve/tool_param_empty_value_rule.c src/serve/field_pattern.c src/serve/json_reader.c src/serve/json_writer.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_tool_grammar_json_reasoned.c src/serve/tool_grammar_json.c src/serve/tool_param_empty_value_rule.c src/serve/field_pattern.c src/serve/json_reader.c src/serve/json_writer.c \
		-lm $(LDFLAGS)

# `field_patterns`: the regex (field_pattern.c) and its use in both tool-call
# grammars.  Pure C, no engine deps.
tests/test_field_pattern: tests/test_field_pattern.c src/serve/field_pattern.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_field_pattern.c src/serve/field_pattern.c -lm $(LDFLAGS)

tests/test_tool_grammar_field_patterns: tests/test_tool_grammar_field_patterns.c src/serve/tool_grammar.c src/serve/json_value_grammar.c src/serve/tool_param_empty_value_rule.c src/serve/field_pattern.c src/serve/json_reader.c src/serve/json_writer.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_tool_grammar_field_patterns.c src/serve/tool_grammar.c src/serve/json_value_grammar.c src/serve/tool_param_empty_value_rule.c src/serve/field_pattern.c src/serve/json_reader.c src/serve/json_writer.c \
		-lm $(LDFLAGS)

tests/test_tool_grammar_json_field_patterns: tests/test_tool_grammar_json_field_patterns.c src/serve/tool_grammar_json.c src/serve/tool_param_empty_value_rule.c src/serve/field_pattern.c src/serve/json_reader.c src/serve/json_writer.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_tool_grammar_json_field_patterns.c src/serve/tool_grammar_json.c src/serve/tool_param_empty_value_rule.c src/serve/field_pattern.c src/serve/json_reader.c src/serve/json_writer.c \
		-lm $(LDFLAGS)

# Each parameter key at most once per call, both dialects, and the head+tail raw
# excerpt on the dropped-call log line.  Pure C, no engine deps.
tests/test_tool_grammar_no_repeat_keys: tests/test_tool_grammar_no_repeat_keys.c src/serve/tool_grammar.c src/serve/tool_grammar_json.c src/serve/json_value_grammar.c src/serve/tool_param_empty_value_rule.c src/serve/field_pattern.c src/serve/json_reader.c src/serve/json_writer.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_tool_grammar_no_repeat_keys.c src/serve/tool_grammar.c src/serve/tool_grammar_json.c src/serve/json_value_grammar.c src/serve/tool_param_empty_value_rule.c src/serve/field_pattern.c src/serve/json_reader.c src/serve/json_writer.c \
		-lm $(LDFLAGS)

# Mask cost per step with and without a field pattern (not part of `make test`).
tests/bench_field_pattern_mask: tests/bench_field_pattern_mask.c src/serve/tool_grammar.c src/serve/tool_grammar_json.c src/serve/json_value_grammar.c src/serve/tool_param_empty_value_rule.c src/serve/field_pattern.c src/serve/json_reader.c src/serve/json_writer.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/bench_field_pattern_mask.c src/serve/tool_grammar.c src/serve/tool_grammar_json.c src/serve/json_value_grammar.c src/serve/tool_param_empty_value_rule.c src/serve/field_pattern.c src/serve/json_reader.c src/serve/json_writer.c \
		-lm $(LDFLAGS)

tests/test_tool_grammar_json: tests/test_tool_grammar_json.c src/serve/tool_grammar_json.c src/serve/tool_param_empty_value_rule.c src/serve/field_pattern.c src/serve/json_reader.c src/serve/json_writer.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_tool_grammar_json.c src/serve/tool_grammar_json.c src/serve/tool_param_empty_value_rule.c src/serve/field_pattern.c src/serve/json_reader.c src/serve/json_writer.c \
		-lm $(LDFLAGS)

# Speculative decoding under the tool-call grammar: drafts verified through the
# grammar-aware chooser must reproduce plain constrained decoding token for
# token (self-falsifying simulation).  Links the real JSON grammar and the
# parser; no engine/model/device.
tests/test_grammar_spec_chooser: tests/test_grammar_spec_chooser.c src/serve/grammar_spec_chooser.c src/core/grammar_mask_shortlist.c src/core/sampler_topn_tail.c src/serve/tool_grammar_json.c src/serve/tool_calling.c src/serve/request_id.c src/serve/json_value_grammar.c src/serve/tool_param_empty_value_rule.c src/serve/field_pattern.c src/serve/json_reader.c src/serve/json_writer.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_grammar_spec_chooser.c src/serve/grammar_spec_chooser.c src/core/grammar_mask_shortlist.c src/core/sampler_topn_tail.c src/serve/tool_grammar_json.c src/serve/tool_calling.c src/serve/request_id.c src/serve/json_value_grammar.c src/serve/tool_param_empty_value_rule.c src/serve/field_pattern.c src/serve/json_reader.c src/serve/json_writer.c \
		-lm $(LDFLAGS)

# The grammar mask decided from a shortlist of the highest logits must leave the
# same greedy pick / top-K set as the full-vocabulary mask.  libc-only.
tests/test_grammar_mask_shortlist: tests/test_grammar_mask_shortlist.c src/core/grammar_mask_shortlist.c src/core/sampler_topn_tail.c src/core/sampling_modifiers.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_grammar_mask_shortlist.c src/core/grammar_mask_shortlist.c src/core/sampler_topn_tail.c src/core/sampling_modifiers.c \
		-lm $(LDFLAGS)

# The shortlist select's SSE prefilter returns the scalar select's ids and bound to the bit.
tests/test_grammar_select_shortlist: tests/test_grammar_select_shortlist.c src/core/grammar_mask_shortlist.c src/core/sampler_topn_tail.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_grammar_select_shortlist.c src/core/grammar_mask_shortlist.c src/core/sampler_topn_tail.c \
		-lm $(LDFLAGS)

# Full-logits ARMING WINDOW (PN_GRAMMAR_ARM_WINDOW): is the row a masked step
# reads armed one token EARLY enough?  Models the decode loop's ordering over
# the three real grammar walks; self-falsifying — exits 2 VACUOUS if the
# deliberately-stale policy fails to break.  No engine/model/CUDA deps.
tests/test_grammar_arm_window: tests/test_grammar_arm_window.c src/serve/tool_grammar.c src/serve/json_value_grammar.c src/serve/tool_grammar_json.c src/serve/response_format_grammar.c src/serve/tool_param_empty_value_rule.c src/serve/field_pattern.c src/serve/json_reader.c src/serve/json_writer.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_grammar_arm_window.c src/serve/tool_grammar.c src/serve/json_value_grammar.c src/serve/tool_grammar_json.c src/serve/response_format_grammar.c src/serve/tool_param_empty_value_rule.c src/serve/field_pattern.c src/serve/json_reader.c src/serve/json_writer.c \
		-lm $(LDFLAGS)

# response_format (json_object) constrained-decoding FSM.  Pure C char walk with
# no schema/DOM input at all — links only the grammar module.  No engine/model/
# CUDA deps, fully local.
tests/test_response_format_grammar: tests/test_response_format_grammar.c src/serve/response_format_grammar.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_response_format_grammar.c src/serve/response_format_grammar.c \
		-lm $(LDFLAGS)

# OpenAI logits-row sampling controls (logit_bias / presence+frequency penalties /
# seeded RNG / logprobs).  Pure float-array math — links only the modifier module.
tests/test_sampling_modifiers: tests/test_sampling_modifiers.c src/core/sampling_modifiers.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_sampling_modifiers.c src/core/sampling_modifiers.c \
		-lm $(LDFLAGS)

# parse_chat_request tool_choice handling + forced_name lifetime.
# #includes openai_chat.c directly to reach its static parse fn; the request-parse
# path only touches the JSON reader + tool_calling renderer (linked), and tiny
# link stubs in the test satisfy the engine-side handlers it never calls. No
# engine/model/CUDA deps, fully local. serve_shutdown.c is linked because the
# parse's DEFAULT abort predicate is the shutdown check — every turn has to be
# stoppable by a SIGTERM — and that module is libc + pthread only.
# src/accel/backend_identity.c joins the link line because oai_handle_models now
# names the compiled backend on /v1/models. The module is a handful of string
# literals with no dependencies of its own, so it costs this harness nothing.
tests/test_chat_request: tests/test_chat_request.c src/serve/tool_calling.c src/serve/request_id.c src/serve/gateway_mode.c src/serve/gateway_auth.c src/serve/usage_record.c src/serve/usage_timings.c src/serve/json_value_grammar.c src/serve/json_reader.c src/serve/json_writer.c src/serve/serve_shutdown.c src/serve/openai_chat.c src/serve/tool_call_stream.c src/serve/json_canonical_stream.c src/serve/serve_emitter.c src/serve/sampling_defaults.c src/serve/field_pattern.c src/serve/field_patterns_request.c src/accel/backend_identity.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_chat_request.c src/serve/sampling_defaults.c src/serve/tool_calling.c src/serve/request_id.c src/serve/gateway_mode.c src/serve/gateway_auth.c src/serve/usage_record.c src/serve/usage_timings.c src/serve/json_value_grammar.c src/serve/json_reader.c src/serve/json_writer.c src/serve/request_profile.c src/serve/serve_shutdown.c src/serve/tool_call_stream.c src/serve/json_canonical_stream.c src/serve/serve_emitter.c src/serve/field_pattern.c src/serve/field_patterns_request.c src/accel/backend_identity.c \
		-lm $(LDFLAGS)

# Stream tool-call detection (serve_generation.c emitter). The emitter
# lives in serve_emitter.c and depends only on libc, so this links just that one
# module — no engine/model/CUDA deps.
# Where the multi-turn prefill checkpoint sits (a band boundary, at or below the history the
# next turn resends). Pure arithmetic, host-only — no card.
tests/test_qwen35_ckpt_band: tests/test_qwen35_ckpt_band.c src/models/qwen35moe_checkpoint_band.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen35_ckpt_band.c src/models/qwen35moe_checkpoint_band.c \
		-lm $(LDFLAGS)

tests/test_serve_emitter: tests/test_serve_emitter.c src/serve/serve_emitter.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_serve_emitter.c src/serve/serve_emitter.c \
		-lm $(LDFLAGS)

# Inkling 2 output: the emitter's token-mode split and the call parser over fixture streams.
INKLING2_OUTPUT_SRC = src/serve/serve_emitter.c src/serve/tool_calling.c src/serve/request_id.c \
	src/serve/json_value_grammar.c src/serve/json_reader.c src/serve/json_writer.c
tests/test_inkling2_output: tests/test_inkling2_output.c $(INKLING2_OUTPUT_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_inkling2_output.c $(INKLING2_OUTPUT_SRC) -lm $(LDFLAGS)

# Valid UTF-8 in every JSON string the serve writes: byte-fallback tokens that
# split a character across stream chunks, never complete it, or encode it
# ill-formed (overlong/surrogate).  libc-only — emitter, writer, reader, parser.
tests/test_serve_utf8_json: tests/test_serve_utf8_json.c src/serve/serve_emitter.c src/serve/json_canonical_stream.c src/serve/json_reader.c src/serve/json_writer.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_serve_utf8_json.c src/serve/serve_emitter.c src/serve/json_canonical_stream.c src/serve/json_reader.c src/serve/json_writer.c \
		-lm $(LDFLAGS)

# Incremental tool-call streaming (tool_call_stream.c + json_canonical_stream.c):
# the streamed argument fragments must concatenate to exactly the arguments the
# end-of-turn parse returns.  libc-only — the emitter, the streamer and the
# parser, no engine.
tests/test_tool_call_stream: tests/test_tool_call_stream.c src/serve/tool_call_stream.c src/serve/json_canonical_stream.c src/serve/serve_emitter.c src/serve/tool_calling.c src/serve/request_id.c src/serve/json_value_grammar.c src/serve/json_reader.c src/serve/json_writer.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_tool_call_stream.c src/serve/tool_call_stream.c src/serve/json_canonical_stream.c src/serve/serve_emitter.c src/serve/tool_calling.c src/serve/request_id.c src/serve/json_value_grammar.c src/serve/json_reader.c src/serve/json_writer.c \
		-lm $(LDFLAGS)

# Decode-time repetition-cycle detector (the saber-orch Q3_K_M collapse: one
# paragraph re-emitted 31 times, reported as a normal finish). The detector
# depends only on libc, so this links just that one module — no engine/model/
# CUDA. The NEGATIVE tests (legitimate code, JSON, tables, log excerpts that
# must NOT trip it) are the ones that matter; run the red proof by relaxing
# RLD_DEFAULT_MIN_PERIOD to 1 and watching them go red.
tests/test_serve_spec_lookup: tests/test_serve_spec_lookup.c src/serve/serve_spec_lookup.c src/core/ngram_draft.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_serve_spec_lookup.c src/serve/serve_spec_lookup.c \
		src/core/ngram_draft.c -lm $(LDFLAGS)

tests/test_repetition_loop_detector: tests/test_repetition_loop_detector.c src/serve/repetition_loop_detector.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_repetition_loop_detector.c \
		src/serve/repetition_loop_detector.c -lm $(LDFLAGS)

# MOLTRA_* env names with the PANTHEON_* fallback (src/core/pn_env.h, header only).
tests/test_pn_env: tests/test_pn_env.c src/core/pn_env.h
	$(CC) $(CFLAGS) -o $@ tests/test_pn_env.c $(LDFLAGS)

# Dispatch-layer registry unit test (Phase G1). Links only the registry + the
# two JSON modules — no engine/model/CUDA. Host-side, deterministic (injected
# clock for the TTL test).
tests/test_registry: tests/test_registry.c src/serve/registry.c src/serve/json_reader.c src/serve/json_writer.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_registry.c src/serve/registry.c \
		src/serve/json_reader.c src/serve/json_writer.c \
		-lm $(LDFLAGS)

# System-prefix cache unit test (SYS1). Links the prefix cache + the state
# snapshot module only; the test stubs pn_state_new/reset/free over hand-built
# qwen35moe dual states — no engine/model/CUDA, builds and runs on the Mac.
# Gateway mode's pure pieces (route allow-list, key, tenant session keys, ids,
# the [usage] line). libc only.
GATEWAY_TEST_SRC = src/serve/gateway_mode.c src/serve/gateway_auth.c src/serve/request_id.c \
	src/serve/gateway_request_gate.c src/serve/http_server.c src/serve/http_body.c \
	src/serve/usage_record.c src/serve/usage_timings.c src/serve/tool_calling.c src/serve/json_value_grammar.c \
	src/serve/json_reader.c src/serve/json_writer.c
tests/test_gateway_mode: tests/test_gateway_mode.c $(GATEWAY_TEST_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_gateway_mode.c $(GATEWAY_TEST_SRC) -lm $(LDFLAGS)

tests/test_embeddings_request: tests/test_embeddings_request.c src/serve/embeddings_request.c \
		src/serve/json_reader.c src/serve/json_writer.c src/serve/base64.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_embeddings_request.c src/serve/embeddings_request.c \
		src/serve/json_reader.c src/serve/json_writer.c src/serve/base64.c -lm $(LDFLAGS)

tests/test_multipart: tests/test_multipart.c src/serve/multipart.c src/serve/transcription_request.c \
		src/serve/json_writer.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_multipart.c src/serve/multipart.c src/serve/transcription_request.c \
		src/serve/json_writer.c -lm $(LDFLAGS)
tests/test_music_request: tests/test_music_request.c src/serve/music_request.c \
		src/serve/json_reader.c src/serve/json_writer.c src/serve/base64.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_music_request.c src/serve/music_request.c \
		src/serve/json_reader.c src/serve/json_writer.c src/serve/base64.c -lm $(LDFLAGS)

tests/test_frames_request: tests/test_frames_request.c tests/frames_test_form.h $(FRAMES_REQUEST_SRC) \
		src/serve/multipart.c src/serve/json_reader.c src/serve/json_writer.c src/serve/base64.c $(DIFFUSION_LIB) $(ALL_HDR)
	$(CC) $(CFLAGS) -iquote src/serve -o $@ tests/test_frames_request.c $(FRAMES_REQUEST_SRC) src/serve/multipart.c \
		src/serve/json_reader.c src/serve/json_writer.c src/serve/base64.c $(DIFFUSION_LIB) -lm $(LDFLAGS)

tests/test_base64: tests/test_base64.c src/serve/base64.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_base64.c src/serve/base64.c \
		-lm $(LDFLAGS)

# Retry policy + three-state residency gauge for the CUDA-graph capture tracker
# (tasks #41/#42). Pure host state machine, no GPU, runs anywhere. Run the red
# arm too — `tests/test_graph_capture_retry --latch` replays the OLD one-shot
# latch and must fail its expectations, which is what proves the gate is not
# vacuous.
tests/test_graph_capture_retry: tests/test_graph_capture_retry.c \
		src/models/gpu_graph_capture_tracker.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_graph_capture_retry.c \
		src/models/gpu_graph_capture_tracker.c -lm $(LDFLAGS)

# Deferred-shutdown mechanism for `pantheon serve` (SIGTERM/SIGINT retiring the
# card residencies). Links serve_shutdown.c alone — no engine, no serve, no
# card — and raises REAL signals through a real sigaction to prove the handler
# path. The retirement it gates is device-side and is proved on silicon.
tests/test_serve_shutdown: tests/test_serve_shutdown.c \
		src/serve/serve_shutdown.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_serve_shutdown.c \
		src/serve/serve_shutdown.c -lm $(LDFLAGS)

# Bounded retry after a failed per-slot KV-ring allocation + the ondie/host
# attention residency gauge. Pure host state machine, no GPU, runs anywhere.
# Run the red arm too — `tests/test_attn_ring_retry --latch` replays the OLD
# sticky latch (one attempt per geometry, then never again) and must fail its
# expectations, which is what proves the gate is not vacuous.
tests/test_attn_ring_retry: tests/test_attn_ring_retry.c \
		src/models/gpu_attn_path_tracker.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_attn_ring_retry.c \
		src/models/gpu_attn_path_tracker.c -lm $(LDFLAGS)

# The MTP head's KV ring is zeroed at allocation, so a draft that attends rows nothing
# wrote (a long resumed session after a backlog reset) reads K = V = 0, not recycled
# VRAM that decodes as NaN. Host buffers in the device layout, no GPU. The red arm
# `--no-clear` replays the uncleared ring and must fail its expectations.
# -fno-fast-math: the reference attention must propagate NaN/inf the way the device does,
# or isfinite() folds to 1 and the gate is vacuous.
tests/test_mtp_ring_clear: tests/test_mtp_ring_clear.c src/models/qwen35moe_mtp_ring.c \
		src/formats/gguf_dequant.c src/formats/gguf.c src/core/pn_log.c $(ALL_HDR)
	$(CC) $(CFLAGS) -fno-fast-math -o $@ tests/test_mtp_ring_clear.c \
		src/models/qwen35moe_mtp_ring.c src/formats/gguf_dequant.c src/formats/gguf.c src/core/pn_log.c \
		$(TILED_SRC) $(HOST_ADMIT_SRC) -lm $(LDFLAGS)

# Llama-family session snapshot (the primitive session export/restore rides on
# for every arch whose per-session state is a plain causal KV cache — the family
# the Tenstorrent backend serves). Pure host memory, no engine, no accelerator:
# the test hand-builds the tm_tensors so it links only the snapshot unit and the
# arch dispatcher. Byte comparison throughout; PCC would be blind to every
# failure this format can have.
tests/test_llama_state_snapshot: tests/test_llama_state_snapshot.c src/models/llama_state_snapshot.c src/models/qwen35moe_state_snapshot.c src/core/session_snapshot.c src/models/qwen4exp_snapshot.c tests/qwen4exp_snapshot_link_stubs.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_llama_state_snapshot.c \
		src/models/llama_state_snapshot.c src/models/qwen35moe_state_snapshot.c \
		src/core/session_snapshot.c src/models/qwen4exp_snapshot.c tests/qwen4exp_snapshot_link_stubs.c \
		$(HOST_ADMIT_SRC) -lm $(LDFLAGS)

tests/test_prefix_cache_sys: tests/test_prefix_cache_sys.c tests/tt_prefix_cache_link_stubs.c src/models/qwen4exp_snapshot.c tests/qwen4exp_snapshot_link_stubs.c src/core/prefix_cache.c src/core/session_snapshot.c src/models/qwen35moe_state_snapshot.c src/models/llama_state_snapshot.c src/serve/batch_sched.c src/serve/batch_sched_turn_checkpoint.c src/serve/batch_sched_admission.c src/serve/batch_sched_watchdog.c src/serve/request_profile.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_prefix_cache_sys.c tests/tt_prefix_cache_link_stubs.c src/models/qwen4exp_snapshot.c tests/qwen4exp_snapshot_link_stubs.c \
		src/core/prefix_cache.c src/core/session_snapshot.c \
		src/models/qwen35moe_state_snapshot.c src/models/llama_state_snapshot.c \
		src/serve/batch_sched.c src/serve/batch_sched_turn_checkpoint.c src/serve/batch_sched_admission.c src/serve/batch_sched_watchdog.c src/serve/request_profile.c \
		$(HOST_ADMIT_SRC) -lm $(LDFLAGS)

# think_history as_sent / drop_last on the batched ladder and the single-user cache: same
# hand-built-state harness as test_prefix_cache_sys (tests/think_history_ladder_harness.h).
THINK_HISTORY_LADDER_SRC = tests/tt_prefix_cache_link_stubs.c src/models/qwen4exp_snapshot.c tests/qwen4exp_snapshot_link_stubs.c src/core/prefix_cache.c \
	src/core/session_snapshot.c src/models/qwen35moe_state_snapshot.c \
	src/models/llama_state_snapshot.c src/serve/batch_sched.c \
	src/serve/batch_sched_turn_checkpoint.c src/serve/batch_sched_admission.c \
	src/serve/batch_sched_watchdog.c src/serve/request_profile.c \
	src/models/qwen35moe_checkpoint_band.c
tests/test_think_history_as_sent: tests/test_think_history_as_sent.c \
		tests/think_history_ladder_harness.h $(THINK_HISTORY_LADDER_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_think_history_as_sent.c $(THINK_HISTORY_LADDER_SRC) \
		$(HOST_ADMIT_SRC) -lm $(LDFLAGS)
tests/test_think_history_drop_last: tests/test_think_history_drop_last.c \
		tests/think_history_ladder_harness.h $(THINK_HISTORY_LADDER_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_think_history_drop_last.c $(THINK_HISTORY_LADDER_SRC) \
		$(HOST_ADMIT_SRC) -lm $(LDFLAGS)

# Liveness-based session release. Links the watch manager + prefix cache
# + snapshot machinery + http_server (hs_client_alive); mr_acquire/mr_release +
# pn_state_* are test stubs. Host-side, deterministic (manual manager + sweep
# hooks), no engine/model/CUDA.
tests/test_session_watch: tests/test_session_watch.c tests/tt_prefix_cache_link_stubs.c src/models/qwen4exp_snapshot.c tests/qwen4exp_snapshot_link_stubs.c src/serve/session_watch.c src/core/prefix_cache.c src/core/session_snapshot.c src/models/qwen35moe_state_snapshot.c src/models/llama_state_snapshot.c src/serve/http_server.c src/serve/http_body.c src/serve/model_session.c src/serve/replica_affinity.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_session_watch.c tests/tt_prefix_cache_link_stubs.c src/models/qwen4exp_snapshot.c tests/qwen4exp_snapshot_link_stubs.c src/serve/replica_affinity.c \
		src/serve/session_watch.c src/core/prefix_cache.c src/core/session_snapshot.c \
		src/models/qwen35moe_state_snapshot.c src/models/llama_state_snapshot.c \
		src/serve/http_server.c src/serve/http_body.c \
		src/serve/model_session.c src/serve/batch_sched.c src/serve/batch_sched_turn_checkpoint.c src/serve/batch_sched_admission.c src/serve/batch_sched_watchdog.c src/serve/request_profile.c \
		$(HOST_ADMIT_SRC) -lm $(LDFLAGS)

# Session-affinity unit test (PC0.2). Links the affinity map + registry + the two
# JSON modules — no engine/model/CUDA. Host-side, deterministic.
tests/test_session_affinity: tests/test_session_affinity.c src/serve/session_affinity.c src/serve/registry.c src/serve/json_reader.c src/serve/json_writer.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_session_affinity.c \
		src/serve/session_affinity.c src/serve/registry.c \
		src/serve/json_reader.c src/serve/json_writer.c \
		-lm $(LDFLAGS)

# Dispatch-layer end-to-end test (Phase G1+G2): boots the real `pantheon router`
# + Python stub upstreams and asserts dedup / least-busy / failover / SSE
# pass-through / TTL eviction. Mac-only (host networking; no GPU/CUDA).
# Requires the built `pantheon` binary + python3 + curl. Runs ~20s (TTL wait).
.PHONY: test-dispatch-e2e
test-dispatch-e2e: pantheon
	bash tests/dispatch/e2e.sh

# Shared by every parity harness: the paired PPL/KL/gap scorer, the accelerator-arm
# selection that refuses a vacuous CPU-vs-CPU run, and the reproducible Gaussian
# perturbations. One copy so a gate and a debug sweep can never disagree about what a
# perplexity ratio means.
PARITY_LIB_SRC = tests/parity_score.c tests/parity_accel_arm.c tests/parity_noise.c \
                 tests/parity_gate_criteria.c tests/parity_logit_dump.c
PARITY_LIB_HDR = tests/parity_score.h tests/parity_accel_arm.h tests/parity_noise.h \
                 tests/parity_gate_criteria.h tests/parity_logit_dump.h

# The chat-templated, real-vocab, per-position accelerator parity GATE. Pass/fail on the
# perplexity a chat-framed prompt actually costs, not on one next-token argmax.
tests/test_chat_parity_gate: tests/test_chat_parity_gate.c tests/chat_corpus.c $(PARITY_LIB_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR) $(PARITY_LIB_HDR) tests/chat_corpus.h
	$(CC) $(CFLAGS) -o $@ tests/test_chat_parity_gate.c tests/chat_corpus.c $(PARITY_LIB_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# THE SAME GATE AS TWO SEPARATE PASSES, paired offline. The interleaved gate above puts a
# ~26 s CPU-oracle forward between two consecutive card forwards, which retires the resident
# triads: 802 / 2406 / 442 descriptor refusals against 0 on single-arm runs. This one dumps
# each arm's per-position logit rows on its own and scores them afterwards, which also makes
# the oracle pass CACHEABLE across arms (~3 h once, not per arm). The pairing step loads no
# model and opens no card, so it builds and runs with no accelerator flag at all.
tests/test_two_pass_parity_gate: tests/test_two_pass_parity_gate.c tests/chat_corpus.c $(PARITY_LIB_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR) $(PARITY_LIB_HDR) tests/chat_corpus.h
	$(CC) $(CFLAGS) -o $@ tests/test_two_pass_parity_gate.c tests/chat_corpus.c $(PARITY_LIB_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# L11b: the gdnc reader's on-card decay tile + gate runs vs the hardware multiply (FTZ+DAZ) and
# the host builders, bit for bit. Run it on an x86 host (where the builders run).
tests/test_gdnc_compact: tests/test_gdnc_compact.c $(FOUNDRY)/tt/kernels/ftgc_compact.h $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_gdnc_compact.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# PHASE B's CHEAP GATE: the prompt-lookup drafting ACCEPTANCE rate, two passes. --generate
# decodes a corpus greedily on the shipped arm and records the token ids (needs a card);
# --score replays those ids as speculative rounds (no model, no card, seconds); --selftest is
# a known-answer arm at both ends of the scale. Greedy verification accepts exactly the
# drafts that match the plain stream, so NO verify kernel is needed to measure this.
tests/bench_ngram_accept: tests/bench_ngram_accept.c tests/ngram_accept_stream.c tests/chat_corpus.c $(PARITY_LIB_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR) $(PARITY_LIB_HDR) tests/chat_corpus.h tests/ngram_accept_stream.h
	$(CC) $(CFLAGS) -o $@ tests/bench_ngram_accept.c tests/ngram_accept_stream.c tests/chat_corpus.c $(PARITY_LIB_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The GDN host STAGER's address arithmetic, against the layout accessors the two dataflow
# kernels compute their own offsets with. Needs USE_TT=1 for the foundry tile code, but NOT a
# card: it opens no device, so it runs on the Mac where the stager is written.
tests/test_gdn_layout: tests/test_gdn_layout.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_gdn_layout.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# BYTE-EXACTNESS of the batched TT prefill against the one-at-a-time path. Byte comparison
# and not PCC: what makes a 32-row pass safe is row INDEPENDENCE, and a correlation cannot
# see independence. Needs USE_TT=1 and a card; without one it refuses rather than passing.
# THE BOOT GUARD AGAINST A REAL LEFTOVER. Two invocations, one card, NO MODEL —
# --leak strands a spinning compute thread and exits without closing the device,
# --read reports what the card says about that core writing nothing, and --arm is
# the process that used to wedge it. Needs USE_TT=1 and a card. It is a CARD ARM
# and belongs behind the flock runner (tt/tests/run_gdn_writer_capacity_arms.sh's
# pattern), but it is not a model load and must never become one.
tests/test_tt_boot_guard_leftover: tests/test_tt_boot_guard_leftover.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_tt_boot_guard_leftover.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The hand-off gate (pn_tt_residency_gate_next) against a fake card that honours the S2
# sidecar; its RED child (PN_TT_RED=bridge_gate_stale) must fail. Needs USE_TT=1, not a card.
tests/test_tt_bridge_gate: tests/test_tt_bridge_gate.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_tt_bridge_gate.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The MoE bridge's K-producer join (pn_tt_eltwise_group_gate_next) on a fake card: every member
# of a pulled eltwise split gated, nothing gated otherwise. Needs USE_TT=1, not a card.
tests/test_tt_eltwise_join: tests/test_tt_eltwise_join.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_tt_eltwise_join.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The MoE expert stacks split over DRAM banks (PN_TT_MOE_EXPERT_BANKS): every tile where the readers look, on a
# host device. Needs USE_TT=1, not a card.
tests/test_tt_moe_split: tests/test_tt_moe_split.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_tt_moe_split.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Inkling 2's split attention member plan (PN_IK_TT_ATTN_SPLIT). Needs USE_TT=1, not a card.
tests/test_tt_ikattn_split: tests/test_tt_ikattn_split.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_tt_ikattn_split.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Inkling 2's card defaults (the MoE pull, the pull on every split, the MoE bridge) and the operator's
# override. Needs USE_TT=1, not a card.
tests/test_tt_inkling_defaults: tests/test_tt_inkling_defaults.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_tt_inkling_defaults.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The issue census (PN_TT_ISSUE_CENSUS) over fake accessors. Needs USE_TT=1, not a card.
tests/test_tt_issue_census: tests/test_tt_issue_census.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_tt_issue_census.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The qwen35 TT accessors against a NON-qwen35 model: none may read its weights as a
# pn_qwen35moe_model (the 1,891-token Argus CHAT crash). Needs USE_TT=1, NOT a card.
tests/test_tt_family_guard: tests/test_tt_family_guard.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_tt_family_guard.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The prefill KV append split: its per-head descriptors decode (memory kernel protocol) to the
# banked pair's placement, and spread over the cores. Needs USE_TT=1, NOT a card.
tests/test_tt_kv_append_split: tests/test_tt_kv_append_split.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_tt_kv_append_split.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Qwen3.8-27B on one p150 at 32k: the attn_q halves, mirror-first tall placement and no tall
# attn_qg, against the tt-full-load census. Needs USE_TT=1, NOT a card.
# Also checks the shipped catalog's Qwen3.8 p150 profiles load as the shapes it fits.
TT_Q38_FIT_LOCAL_SRC = src/local/catalog_manifest.c src/local/load_options.c \
	src/local/unit_place.c src/local/catalog_match.c src/local/local_file_io.c \
	src/serve/json_reader.c src/serve/json_writer.c src/serve/sampling_defaults.c \
	src/serve/load_env_scope.c
tests/test_tt_q38_fit: tests/test_tt_q38_fit.c $(PN_OBJ) $(FOUNDRY_OBJ) $(TT_Q38_FIT_LOCAL_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_tt_q38_fit.c $(PN_OBJ) $(FOUNDRY_OBJ) $(TT_Q38_FIT_LOCAL_SRC) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The resident matmul program decision (rtriad_bfp8 / rtriad_mixw), the extra artifact's part in
# it, token_embd Bfp4, word 13's weight-format bit and the pre-send check, against real FTTW
# directories and the embedded blob. USE_TT=1, no card. Red: tests/run_tt_mixw_arm_red.sh.
tests/test_tt_mixw_arm: tests/test_tt_mixw_arm.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_tt_mixw_arm.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Inkling p150: pn_tt_moe in NVFP4 + sigmoid mode on 1 / 8 / 48 / 64 expert members (route ==
# the host's bit for bit, member split byte-identical, fp64 sanity, reds); then an MXFP8 layer on the
# same members. Needs USE_TT=1 and a card; tests/run_tt_inkling_moe.sh builds the programs and runs it. No
# model: one random NVFP4 + one MXFP8 layer (~1.7 GB host).
tests/test_tt_inkling_moe: tests/test_tt_inkling_moe.c $(PN_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	$(CC) $(filter-out -ffast-math -Ofast,$(CFLAGS)) -fno-fast-math -Wno-attributes -o $@ tests/test_tt_inkling_moe.c \
		$(PN_SRC) $(FOUNDRY_SRC) \
		$(FOUNDRY)/tt/convert/ft_nvfp4.c $(FOUNDRY)/tt/convert/ft_mxfp8.c -lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# K4H (pn_tt_kv_rotate.h): H exact in every weight tile format, the matmul view emulated
# against a per-head rotation, q.k invariance, the state-file round trip, knob + catalog.
# Needs USE_TT=1, NOT a card.
tests/test_tt_kv_rotate: tests/test_tt_kv_rotate.c $(PN_OBJ) $(FOUNDRY_OBJ) $(TT_Q38_FIT_LOCAL_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_tt_kv_rotate.c $(PN_OBJ) $(FOUNDRY_OBJ) $(TT_Q38_FIT_LOCAL_SRC) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The verify's GDN snapshot-slot map (legacy and compact) against a model of the foundry GDN
# kernels' read/write order, and the Qwen3.8 MTP contexts it buys. Pure: no card, no USE_TT.
tests/test_tt_gdn_verify_slots: tests/test_tt_gdn_verify_slots.c src/accel/tt/pn_tt_gdn_verify_slots.c src/accel/tt/pn_tt_gdn_verify_slots.h
	$(CC) $(CFLAGS) -o $@ tests/test_tt_gdn_verify_slots.c src/accel/tt/pn_tt_gdn_verify_slots.c

# L2: the M2 pull only at a chain's end, late reserve-respecting mirrors, and the decode
# out-projection inputs' range records (with the RED arm as a child). USE_TT=1, no card.
tests/test_tt_q38_l2: tests/test_tt_q38_l2.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_tt_q38_l2.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# S1: group completion by pull for the split vector families — the table, the a3/a4/a5 words
# and ONE await per split, against a fake card (with the RED arm as a child). USE_TT=1, no card.
tests/test_tt_group_pull: tests/test_tt_group_pull.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_tt_group_pull.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# S2 on-card completion through the real dispatch recorder + replay builder against a fake
# card: knob 0 byte-identical to the base code's program (tests/tt_oncard_golden.sh), knob 1
# sidecar entries, the precondition_early red aimed short. USE_TT=1, no card.
tests/test_tt_oncard_dispatch: tests/test_tt_oncard_dispatch.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_tt_oncard_dispatch.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# S3b: fused SwiGLU in the gate/up members — knob off moves nothing, the members' replica table,
# the fused descriptor words and every refusal (knob-on half as a child). USE_TT=1, no card.
tests/test_tt_swiglu_fuse: tests/test_tt_swiglu_fuse.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_tt_swiglu_fuse.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Qwen3.8-27B on one p150: the contexts the load accepts once every post-load prefill buffer
# is counted, where the prefix checkpoint fits, and the abort invalidation. USE_TT=1, no card.
tests/test_tt_q38_reserve: tests/test_tt_q38_reserve.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_tt_q38_reserve.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The GDN PHASE CONV split (4 / 8 / 16 members, narrow and wide column encodings) against the
# whole descriptor on a host model of the kernels' column walk, all 48 Qwen3.8 layers, with
# the slice reds. Pure: the production slicer, foundry's encoder and the kernels' decode.
# The verify KV append row batch's knob and descriptor plan (foundry's split). Pure.
tests/test_tt_kv_rows: tests/test_tt_kv_rows.c src/accel/tt/pn_tt_kv_rows.c src/accel/tt/pn_tt_kv_rows.h \
	$(FOUNDRY)/tt/ft_tt_op_memory.c $(FOUNDRY)/tt/ft_tt_op_memory.h
	$(CC) $(CFLAGS) -I$(FOUNDRY)/tt -o $@ tests/test_tt_kv_rows.c src/accel/tt/pn_tt_kv_rows.c \
	  $(FOUNDRY)/tt/ft_tt_op_memory.c -lm

tests/test_tt_gdn_conv_split: tests/test_tt_gdn_conv_split.c src/accel/tt/pn_tt_gdn_conv_split.c \
	src/accel/tt/pn_tt_gdn_conv_split.h $(FOUNDRY)/tt/ft_tt_op_gdn.c $(FOUNDRY)/tt/ft_tt_op_gdn.h \
	$(FOUNDRY)/tt/kernels/resident_gdn_protocol.h
	$(CC) $(CFLAGS) -I$(FOUNDRY)/tt -o $@ tests/test_tt_gdn_conv_split.c \
	  src/accel/tt/pn_tt_gdn_conv_split.c $(FOUNDRY)/tt/ft_tt_op_gdn.c -lm

# The decode matmul's A-reuse ring per model and the Qwen3.8 classes it covers. Pure.
tests/test_tt_matmul_rows: tests/test_tt_matmul_rows.c src/accel/tt/pn_tt_matmul_rows.c \
	src/accel/tt/pn_tt_matmul_rows.h
	$(CC) $(CFLAGS) -o $@ tests/test_tt_matmul_rows.c src/accel/tt/pn_tt_matmul_rows.c

# Option D: one conv weight for both GDN families — the production placement on a host
# allocator (decode weights aliased, 30 MiB a bank freed) and the row-0 identity. USE_TT=1, no card.
tests/test_tt_q38_conv_share: tests/test_tt_q38_conv_share.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_tt_q38_conv_share.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/test_tt_prefill_parity: tests/test_tt_prefill_parity.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_tt_prefill_parity.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# THE THREE MEASUREMENTS THE ON-CARD GATHER WORK IS GATED ON, on Ornith's own strips: what a whole-tile
# transfer costs against the row-0 one (there is no on-card row gather, so a batched pass
# reaches row r through the link or not at all), whether the 32-row tile quantum survives 32
# LIVE rows rather than 31 zeros, and what the two mixers cost alone — they are the terms a
# batched pass cannot batch. Needs USE_TT=1 and a card.
tests/bench_tt_prefill_quantum: tests/bench_tt_prefill_quantum.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/bench_tt_prefill_quantum.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Speculative greedy decode gate + bench (n-gram drafts + batched verify):
# the speculative token stream must be identical to plain greedy. Build with
# USE_CUDA=1 on a CUDA host; run under QWEN35_FUSE=0x37 for the strict gate.
tests/test_spec_qwen35: tests/test_spec_qwen35.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_spec_qwen35.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Multi-user decode gate + bench (pn_qwen35moe_decode_slots): K users, one
# token each per forward pass — each user's batched stream must be identical
# to that user decoding alone. Build with USE_CUDA=1 on a CUDA host; run under
# QWEN35_FUSE=0x37 for the strict gate.
tests/test_users_qwen35: tests/test_users_qwen35.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_users_qwen35.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# What temperature costs the HOST per token: times the real sampler
# (pn_sample_next_token) at temp 0 vs temp 0.7 over the sparse device-top-k
# logits buffer the serve actually hands it. The delta bounds every "move the
# sampling off the host" lever. CPU-only — no GPU, no model, runs anywhere.
tests/bench_sampler_temp_delta: tests/bench_sampler_temp_delta.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/bench_sampler_temp_delta.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Ship gate for the sparse-survivor sampler: the fast path must return the
# SAME token as the full-vocab path for the same row, params and RNG state.
# `--selftest` proves the gate can go red (and that the fast path actually
# ran) — a green run from a gate that cannot fail means nothing.
tests/test_sparse_sampler_identity: tests/test_sparse_sampler_identity.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_sparse_sampler_identity.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The sampler's survivor hint (pn_sampler_row_hint) must draw the token the row scan draws.
# `--selftest`: a hint missing the best survivor must go red.
tests/test_sampler_row_hint: tests/test_sampler_row_hint.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_sampler_row_hint.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The grammar mask on a backend's top-N row (shortlist / dense chunks / whole-row
# refill) must draw the token the full mask draws on the dense row.
# `--selftest`: a subject that skips the mask must be caught.
tests/test_grammar_topn_sampler: tests/test_grammar_topn_sampler.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_grammar_topn_sampler.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Repetition penalty stands down while the tool grammar's mask is live.
TEST_GRP_SRC = src/serve/tool_grammar.c src/serve/tool_grammar_json.c src/serve/json_value_grammar.c src/serve/tool_param_empty_value_rule.c src/serve/field_pattern.c src/serve/json_reader.c src/serve/json_writer.c
tests/test_grammar_repeat_penalty: tests/test_grammar_repeat_penalty.c $(TEST_GRP_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_grammar_repeat_penalty.c $(TEST_GRP_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# field_patterns steer: a refused close on a patterned value becomes the pattern's
# forced continuation (tg_steer / tgj_steer via pn_tool_grammar_hook.steer).
tests/test_field_pattern_steer: tests/test_field_pattern_steer.c $(TEST_GRP_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_field_pattern_steer.c $(TEST_GRP_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# tool_choice "required": only the call opener after the thinking close (forced or
# the model's own); no landing window, bounded whitespace before the opener.
tests/test_tool_grammar_forced_close_call: tests/test_tool_grammar_forced_close_call.c $(TEST_GRP_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_tool_grammar_forced_close_call.c $(TEST_GRP_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Gate for the top-N exactness check the sampler uses before sampling a top-N row
# (`--selftest`: a check blind to the penalties must be caught).
tests/test_topn_row_exact: tests/test_topn_row_exact.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_topn_row_exact.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Gate for the top-N verdict under client logit surgery (logit bias, presence/frequency):
# greedy and sampled draws it calls exact are the dense row's (`--selftest`: a verdict blind to
# the bias must be caught).
tests/test_topn_surgery: tests/test_topn_surgery.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_topn_surgery.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Gate for the grammar shortlist's outside bound: a masked top-64 row it decides draws the plain
# path's token (dense row, full mask) for every seed, at verify row 0 and past it (`--red`: a
# bound blind to the outside must mismatch; `--selftest`: the comparison can fail).
tests/test_grammar_exact_bound: tests/test_grammar_exact_bound.c tests/grammar_exact/grammar_row_compare.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_grammar_exact_bound.c tests/grammar_exact/grammar_row_compare.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Gate for the grammar shortlist on a dense row (the batched CUDA wiring): the draw with dense_row set
# (no-op refill) is the full-scan draw for every seed (--red: a bound blind to the outside, --selftest: a subject without the grammar, must mismatch).
tests/test_grammar_dense_shortlist: tests/test_grammar_dense_shortlist.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_grammar_dense_shortlist.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Gate for the top-N tail planner: a sampled draw with top-k off or past the N, taken from a
# top-64 row (plain and as a deferring verify row), is distributed as the dense draw
# (`--selftest`: the reds tail_nobound / tail_nocarry must fail).
tests/test_topn_tail_sampler: tests/test_topn_tail_sampler.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_topn_tail_sampler.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# True speculative sampling: the rule's emitted distribution is p (analytic TVD + chi-square
# over many draws, against p and against the plain sampler's draws) on random rows at the
# shipped settings, and who takes the rule (default on at T > 0); `--selftest`: the reds
# accept-always / residual = p must fail.
tests/test_spec_sampling_rule: tests/test_spec_sampling_rule.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_spec_sampling_rule.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# True speculative sampling under a grammar mask: a speculative decoder over a stateful toy
# grammar emits the plain constrained joint (q and p masked, the walk stepped through the drafts).
# Reds (PN_TT_RED) spec_q_unmasked / gspec_draft_unstepped must fail.
tests/test_spec_rule_grammar: tests/test_spec_rule_grammar.c $(PN_OBJ) src/serve/grammar_spec_chooser.c $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_spec_rule_grammar.c $(PN_OBJ) src/serve/grammar_spec_chooser.c $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# forget_state under QWEN35_TP drops both rank halves' host bindings (CUDA build; no GPU
# touched). Red: CFLAGS+=-DQW_FORGET_RED must fail.
# QWEN35_PCIE_* staging: flag parsing (host); with USE_CUDA and QW_PCIE_TEST_GPU=1 on two
# dies of one board, every lever set moves the exact bytes in order (red: -DPN_PCIE_RED).
tests/test_qwen35_pcie_stage: tests/test_qwen35_pcie_stage.c src/models/qwen35moe_pcie_stage.c \
		src/models/qwen35moe_pcie_stage.h
	$(CC) $(CFLAGS) -o $@ tests/test_qwen35_pcie_stage.c src/models/qwen35moe_pcie_stage.c \
		$(if $(USE_CUDA),$(FOUNDRY)/cuda/fc_cuda.c) -lm $(LDFLAGS_CUDA)

tests/test_qwen35_tp_forget: tests/test_qwen35_tp_forget.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen35_tp_forget.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# A TP host restore then a resume at pos0 > 0 syncs both rank halves' KV rings (CUDA build,
# one die; skips without one). Red: CFLAGS+=-DQW_TP_SYNC_RED must fail.
tests/test_qwen35_tp_restore_sync: tests/test_qwen35_tp_restore_sync.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen35_tp_restore_sync.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Coupled MTP drafts (spec_mtp_couple.h): emitted stream byte-identical to plain draws
# (seeded and unseeded), q = p accepts every draft, coupled > argmax acceptance;
# `--selftest`: the red couple_consume must fail.
tests/test_spec_mtp_couple: tests/test_spec_mtp_couple.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_spec_mtp_couple.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# MTP grammar draw (spec_mtp.h): verify rows drawn over a scratch walk = plain grammar
# decoding's stream (tokens, RNG, walk), greedy and seeded; `--selftest`: both reds must fail.
tests/test_spec_grammar_draw: tests/test_spec_grammar_draw.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_spec_grammar_draw.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/test_mtp_tool_defaults: tests/test_mtp_tool_defaults.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_mtp_tool_defaults.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/test_spec_grammar_draw_short: tests/test_spec_grammar_draw_short.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_spec_grammar_draw_short.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Context-DEPTH decode bench: per-user steady-state DECODE tok/s as the seeded
# context deepens (isolates the 10 O(context) attention layers). Cold-prefills a
# large seed per user (untimed), then times only the batched decode. Build with
# USE_CUDA=1 on a CUDA host; run under QWEN35_FUSE=0x37.
tests/bench_depth_qwen35: tests/bench_depth_qwen35.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/bench_depth_qwen35.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Session-lifetime regression gate: bind a decode slot immediately after a
# session free. Asserts no decode slot still holds a back-pointer into the
# freed state (address compare only), then performs the real bind-after-free —
# the sequence the serve runs on every session release and idle reap. Build
# with DEBUG=1 USE_CUDA=1 on a CUDA host so the ASAN arm runs too.
tests/test_slot_free_bind_qwen35: tests/test_slot_free_bind_qwen35.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_slot_free_bind_qwen35.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# One-slot fused launches on the decode-slots path: all built, and bit-identical
# to the unfused slots sequence (tests/run_slots_fused_k80.sh runs both arms).
# Needs the model + a CUDA GPU; build with USE_CUDA=1 on a CUDA host.
tests/test_qwen35_slots_fused: tests/test_qwen35_slots_fused.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen35_slots_fused.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Turn-start checkpoint exactness gate (rung 1c): restore == never decoded,
# bytewise logits. CUDA host + model; falsifier TCKPT_SKIP_RESTORE=1 must fail.
tests/test_turn_checkpoint_qwen35: tests/test_turn_checkpoint_qwen35.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_turn_checkpoint_qwen35.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Aborted-prefill exactness gate: an aborted pipelined prefill, kept and
# resumed == one uninterrupted prefill, bytewise logits. CUDA host + model;
# falsifier PABORT_POS_LAG=1 must fail.
tests/test_prefill_abort_resume_qwen35: tests/test_prefill_abort_resume_qwen35.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_prefill_abort_resume_qwen35.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Prefill/decode overlap engine gate: K decoders + a cursor prefill (overlap
# cycles, quiesce, finish) == the sequential run, per-step logits and the
# prefill's. CUDA host + model, 4 dies TP2; reds PN_PDO_RED_SHARED_SCRATCH and
# PN_PDO_RED_NO_HOP_FENCE must fail.
tests/test_pd_overlap_engine_qwen35: tests/test_pd_overlap_engine_qwen35.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_pd_overlap_engine_qwen35.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Speculative-decoding GATE bench: cost of a D-row batched verify vs
# D sequential single-token forwards, plus the batched-slots row-cost curve.
# Pure measurement, changes no engine behaviour. Build with USE_CUDA=1 on a
# CUDA host; run under QWEN35_FUSE=0x37 to match the serve's kernel selection.
tests/bench_spec_verify_gate: tests/bench_spec_verify_gate.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/bench_spec_verify_gate.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Prefill (TTFT) bench: seq chunk loop vs the wide die pipeline, wall time +
# last-logits hash. Build with USE_CUDA=1 on a CUDA host.
tests/bench_prefill_qwen35: tests/bench_prefill_qwen35.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/bench_prefill_qwen35.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/test_batch_verify_exact: tests/test_batch_verify_exact.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_batch_verify_exact.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# One-cycle CUDA MTP step (spec_mtp_step.h) vs plain decode, token-exact; red: PN_MTP_RED=1.
tests/test_cuda_spec_step: tests/test_cuda_spec_step.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_cuda_spec_step.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Dense-FFN qwen35 (Ornith/Bonsai): batched prefill + decode-slots vs single-token, greedy.
# A BF16 dense Qwen3 GGUF on the quantized llama path (tiny synthetic model, CPU).
tests/test_llama_bf16_load: tests/test_llama_bf16_load.c $(FOUNDRY)/tt/convert/ft_gguf_write.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_llama_bf16_load.c $(FOUNDRY)/tt/convert/ft_gguf_write.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# RoPE pairing per arch (pn_arch_rope_type): a qwen2 twin (NEOX) = its permuted llama twin on every llama path.
# Red: make ROPE_RED=1 tests/test_llama_rope_pairing (qwen2 interleaved again) must fail.
tests/test_llama_rope_pairing: tests/test_llama_rope_pairing.c src/core/rope_type.c $(FOUNDRY)/tt/convert/ft_gguf_write.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) $(if $(ROPE_RED),-DPN_ROPE_TYPE_RED) -o $@ tests/test_llama_rope_pairing.c \
		$(if $(ROPE_RED),src/core/rope_type.c,) $(FOUNDRY)/tt/convert/ft_gguf_write.c \
		$(if $(ROPE_RED),$(filter-out %/rope_type.c.o,$(PN_OBJ)),$(PN_OBJ)) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Q8_0 at load (llama_q8_load.c) on a synthetic Qwen3: every row the reference quantizer, qmv within the bound.
tests/test_llama_q8_load: tests/test_llama_q8_load.c $(FOUNDRY)/tt/convert/ft_gguf_write.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_llama_q8_load.c $(FOUNDRY)/tt/convert/ft_gguf_write.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# BF16 matvec GB/s vs F32 of the same bytes, 1..N threads (not in the suite: a timing).
tests/bench_qmv_bf16: tests/bench_qmv_bf16.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/bench_qmv_bf16.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The single-die CUDA dense forward vs the CPU forward (ONE die, a model file): tokens, the
# on-die prefill, override rows, snapshot through the die. Not in the suite (GPU + model).
tests/test_llama_cuda_dense: tests/test_llama_cuda_dense.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_llama_cuda_dense.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/test_cuda_dense_slots: tests/test_cuda_dense_slots.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_cuda_dense_slots.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# End-to-end: MTP speculative decode (adaptive depth) vs plain decode, token-exact.
tests/bench_mtp_e2e: tests/bench_mtp_e2e.c src/serve/serve_spec_lookup.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/bench_mtp_e2e.c src/serve/serve_spec_lookup.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/test_qwen35_decode_split: tests/test_qwen35_decode_split.c src/models/pn_qwen35_decode_split.h
	$(CC) $(CFLAGS) -o $@ tests/test_qwen35_decode_split.c

tests/test_spec_depth: tests/test_spec_depth.c src/core/spec_depth.c src/core/spec_depth.h
	$(CC) $(CFLAGS) -o $@ tests/test_spec_depth.c src/core/spec_depth.c -lm

# Aimed MTP drafts (spec_draft_aim.h): hand cases + random rows against the plain sampler's own
# penalised ranking (pn_sampler_row_final_probs). Red: drop the penalty in pn_spec_aimed_draft.
tests/test_spec_draft_aim: tests/test_spec_draft_aim.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_spec_draft_aim.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The environment one model load sets and puts back (model_admin.c). Pure: no model.
tests/test_load_env_scope: tests/test_load_env_scope.c src/serve/load_env_scope.c src/serve/load_env_scope.h
	$(CC) $(CFLAGS) -o $@ tests/test_load_env_scope.c src/serve/load_env_scope.c

# Speculative-decoding ACCEPTANCE bench: what fraction of prompt-lookup drafts the verify
# actually accepts, on real code-edit prompts, counted separately for the
# reasoning and answer segments — the measurement 9.1's break-even has to be
# tested against. Re-runs the exactness gate too (spec stream == plain greedy).
# Build with USE_CUDA=1 on a CUDA host; run under QWEN35_FUSE=0x37.
tests/bench_spec_accept: tests/bench_spec_accept.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/bench_spec_accept.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Serve-scheduler gate (L1/L2/L3 — batched+chunked prefill, in-driver
# sampling): concurrent sg_run_completion_batched users vs the single-user
# reference (greedy text must be identical), join-during-decode, slow-client
# isolation. Build with USE_CUDA=1 on a CUDA host; run under QWEN35_FUSE=0x37.
tests/test_serve_sched_qwen35: tests/test_serve_sched_qwen35.c $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_serve_sched_qwen35.c $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# PC-batched gate: prefix caching wired into the MULTI-TENANT batched path.
# 4 concurrent users x 3 growing turns through the batch scheduler with
# session affinity + delta-prefill; every user's per-turn reply must be
# token-identical (argmax-exact) to a non-cached single-user reference. Build
# with USE_CUDA=1 on a CUDA host; run under QWEN35_BATCH_SLOTS=1 QWEN35_FUSE=0x37.
tests/test_serve_sched_prefix_cache: tests/test_serve_sched_prefix_cache.c $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_serve_sched_prefix_cache.c $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Session-switch gate: two conversations taking STRICT turns on one batched
# scheduler (A1 B1 A2 B2 A3 B3) must each resume warm (cached >= the previous
# turn's prompt) and stay token-identical to a cold reference. Build with
# USE_CUDA=1 on a CUDA host; run under QWEN35_BATCH_SLOTS=1 QWEN35_KV_Q4=1.
tests/test_serve_sched_session_switch: tests/test_serve_sched_session_switch.c $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_serve_sched_session_switch.c $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# True per-user capacity bench — realistic growing-context workload with prefix
# caching ON (steady-state delta-prefill), K concurrent users through the
# batched serve path. Reports per-user + aggregate tok/s + cost/1M. Build with
# USE_CUDA=1 on a CUDA host; run under QWEN35_BATCH_SLOTS=1 QWEN35_FUSE=0x37.
tests/bench_serve_prefix_cache: tests/bench_serve_prefix_cache.c $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/bench_serve_prefix_cache.c $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Prefix-cache gate + latency bench (pn_prefix_cache): a multi-turn agentic
# scenario run with caching ON (delta-prefill only) vs OFF (re-prefill the
# whole context each turn) must produce token-identical replies (argmax-exact),
# and the cached per-turn prefill must be far cheaper. Build with USE_CUDA=1 on
# a CUDA host; run under QWEN35_FUSE=0x37 for the strict argmax gate.
tests/test_prefix_cache_qwen35: tests/test_prefix_cache_qwen35.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_prefix_cache_qwen35.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Quality-eval driver (perplexity + greedy generation) for A/B-ing two engine
# builds whose logits are not bit-identical; driven by evals/eval_quality.sh.
# Build with USE_CUDA=1 on a CUDA host for the GPU path. Needs a model.
tests/eval_ppl: tests/eval_ppl.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/eval_ppl.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Per-layer residual probe of one forward (tests/qwen3_parity). Needs a model.
tests/qwen3_parity/probe_layers: tests/qwen3_parity/probe_layers.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/qwen3_parity/probe_layers.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/test_prefix_projection: tests/test_prefix_projection.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		src/serve/serve_prompt_tokens.c src/serve/tool_calling.c src/serve/request_id.c \
		src/serve/json_value_grammar.c \
		src/serve/json_reader.c src/serve/json_writer.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_prefix_projection.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		src/serve/serve_prompt_tokens.c src/serve/tool_calling.c src/serve/request_id.c \
		src/serve/json_value_grammar.c \
		src/serve/json_reader.c src/serve/json_writer.c \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Pantheon's prompt rendering vs the Qwen3.6 / Qwen3.8 chat templates (goldens
# from tests/host/render_qwen_template_goldens.py; no Python at test time). Reaches
# the static request parse by #including openai_chat.c, like test_chat_request.
TEMPLATE_PARITY_SERVE_SRC = src/serve/serve_prompt_tokens.c src/serve/sampling_defaults.c src/serve/gateway_mode.c src/serve/gateway_auth.c src/serve/usage_record.c src/serve/usage_timings.c \
	src/serve/tool_calling.c src/serve/request_id.c src/serve/json_value_grammar.c src/serve/json_reader.c \
	src/serve/json_writer.c src/serve/request_profile.c src/serve/serve_shutdown.c \
	src/serve/tool_call_stream.c \
	src/serve/json_canonical_stream.c src/serve/serve_emitter.c \
	src/serve/field_pattern.c src/serve/field_patterns_request.c
tests/test_template_parity_qwen: tests/test_template_parity_qwen.c \
		tests/template_parity_qwen_pins.h tests/openai_chat_link_stubs.h \
		src/serve/openai_chat.c $(TEMPLATE_PARITY_SERVE_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_template_parity_qwen.c $(TEMPLATE_PARITY_SERVE_SRC) \
		$(PN_OBJ) $(FOUNDRY_OBJ) -lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Qwen4 prompt ids vs the official encoder's (fixtures + ids from
# tests/host/render_qwen4_encoder_goldens.py); the id gate needs a Qwen4 vocab GGUF,
# see tests/host/qwen4_template_gate.sh.
tests/test_template_parity_inkling2: tests/test_template_parity_inkling2.c tests/openai_chat_link_stubs.h \
		src/serve/openai_chat.c $(TEMPLATE_PARITY_SERVE_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_template_parity_inkling2.c $(TEMPLATE_PARITY_SERVE_SRC) \
		$(PN_OBJ) $(FOUNDRY_OBJ) -lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/test_template_parity_qwen4: tests/test_template_parity_qwen4.c tests/openai_chat_link_stubs.h \
		src/serve/openai_chat.c $(TEMPLATE_PARITY_SERVE_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_template_parity_qwen4.c $(TEMPLATE_PARITY_SERVE_SRC) \
		$(PN_OBJ) $(FOUNDRY_OBJ) -lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/test_bpe_pretokenize: tests/test_bpe_pretokenize.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_bpe_pretokenize.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Clean-room property tests: pre-token split oracle over every code point, and
# bit-exact dequant/half-conversion checks against per-element references.
tests/test_pretok_props: tests/test_pretok_props.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_pretok_props.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/test_dequant_props: tests/test_dequant_props.c src/formats/gguf_dequant.c src/formats/gguf.c src/core/pn_log.c \
		src/formats/gguf_dequant.h src/formats/gguf.h
	$(CC) $(CFLAGS) -o $@ tests/test_dequant_props.c src/formats/gguf_dequant.c src/formats/gguf.c src/core/pn_log.c \
		$(TILED_SRC) $(HOST_ADMIT_SRC) -lm

tests/test_rwkvx: tests/test_rwkvx.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_rwkvx.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/test_qwen35moe: tests/test_qwen35moe.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen35moe.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Qwen4 HF BF16 checkpoint -> GGUF converter. Standalone: the converter, the GGUF
# writers / dequant, the JSON reader and foundry's safetensors reader + sha256.
QWEN4EXP_CONVERT_SRC = $(filter-out src/convert/qwen3asr_% src/convert/qwen3tts_% src/convert/hf_bpe_tokenizer.c,$(wildcard src/convert/*.c)) \
	src/formats/gguf_stream_write.c src/formats/gguf_kv_write.c src/formats/gguf_encode.c src/formats/gguf.c \
	src/core/pn_log.c src/formats/gguf_dequant.c \
	$(TILED_SRC) $(HOST_ADMIT_SRC) src/serve/json_reader.c src/serve/json_writer.c \
	$(FOUNDRY)/safetensors/safetensors.c $(FOUNDRY)/tt/convert/ft_sha256.c \
	$(FOUNDRY)/tt/convert/ft_gguf_write.c
# -fno-fast-math -ffp-contract=off: the Q8_0 rounding must equal ggml's reference quantizer
# bit for bit (fast-math rewrites x * (1/d) and changes half-way cases).
tools/qwen4exp_convert: tools/qwen4exp_convert.c $(QWEN4EXP_CONVERT_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -fno-fast-math -ffp-contract=off -o $@ tools/qwen4exp_convert.c \
		$(QWEN4EXP_CONVERT_SRC) -lm

# -fno-fast-math -ffp-contract=off: bf16 mode re-quantizes the reference to Q8_0 bit for bit.
tests/qwen4exp_gguf_diff: tests/qwen4exp_gguf_diff.c
	$(CC) $(CFLAGS) -fno-fast-math -ffp-contract=off -D_FILE_OFFSET_BITS=64 -o $@ tests/qwen4exp_gguf_diff.c -lm

tests/qwen4_tiny_hf: tests/qwen4_tiny_hf.c $(FOUNDRY)/safetensors/safetensors.c
	$(CC) $(CFLAGS) -o $@ tests/qwen4_tiny_hf.c $(FOUNDRY)/safetensors/safetensors.c -lm

tests/qwen4exp_load_check: tests/qwen4exp_load_check.c $(QWEN4EXP_LOAD_TEST_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/qwen4exp_load_check.c $(QWEN4EXP_LOAD_TEST_SRC) -lm

# Hparams, name map in both layouts, engram shard. The tiny model is
# written by tests/qwen4exp_tiny*.c under build/test_qwen4exp/.
QWEN4EXP_TINY_SRC = tests/qwen4exp_tiny.c tests/qwen4exp_tiny_meta.c $(FOUNDRY)/tt/convert/ft_gguf_write.c
QWEN4EXP_LOAD_TEST_SRC = $(QWEN4EXP_TINY_SRC) src/models/qwen4exp_load.c src/formats/gguf.c src/core/pn_log.c \
	src/formats/gguf_dequant.c src/formats/gguf_kv_write.c src/formats/gguf_encode.c \
	$(TILED_SRC) $(HOST_ADMIT_SRC) $(INGOT_LIB) $(FOUNDRY)/safetensors/safetensors.c
# Inkling 2 Mini CPU reference: the tiny inkling2_loop model (tests/inkling2_tiny.h).
INKLING2_TINY_SRC = tests/inkling2_tiny.c tests/qwen4exp_tiny_meta.c $(FOUNDRY)/tt/convert/ft_gguf_write.c \
	src/formats/gguf_kv_write.c src/formats/gguf_encode.c src/formats/gguf_dequant.c src/formats/gguf.c src/core/pn_log.c \
	$(TILED_SRC) $(HOST_ADMIT_SRC) $(INGOT_LIB) $(FOUNDRY)/safetensors/safetensors.c
tests/gen_inkling2_tiny: tests/gen_inkling2_tiny.c $(INKLING2_TINY_SRC) tests/inkling2_tiny.h $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/gen_inkling2_tiny.c $(INKLING2_TINY_SRC) -lm

tests/inkling2_logits_diff: tests/inkling2_logits_diff.c
	$(CC) $(CFLAGS) -o $@ tests/inkling2_logits_diff.c -lm
# The CPU reference is in PN_SRC (the engine runs it); kept empty so rules naming it still link once.
INKLING2_SRC =
# Inkling 2 Mini in the engine (pn_load / pn_state / pn_generate) on the tiny model vs the CPU reference.
tests/test_inkling2_engine: tests/test_inkling2_engine.c tests/inkling2_tiny.c tests/qwen4exp_tiny_meta.c $(PN_OBJ) \
		$(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_inkling2_engine.c tests/inkling2_tiny.c tests/qwen4exp_tiny_meta.c \
		$(FOUNDRY)/tt/convert/ft_gguf_write.c $(PN_OBJ) $(FOUNDRY_OBJ) -lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)
tests/inkling2_tiny_gate: tests/inkling2_tiny_gate.c $(INKLING2_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/inkling2_tiny_gate.c $(INKLING2_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) $(LDFLAGS)

# The CPU forward over the release GGUF == over metadata GGUF + FTTW artifact.
# Tiny: `make test-inkling2-release` (the gate, then its decode red). Real model: the same binary with paths.
INKLING2_RELEASE_FOUNDRY = $(FOUNDRY)/tt/convert/ft_tt_release_convert.c $(FOUNDRY)/tt/convert/ft_tt_release_names.c \
	$(FOUNDRY)/tt/convert/ft_tt_release_gguf.c $(FOUNDRY)/tt/convert/ft_nvfp4.c $(FOUNDRY)/tt/convert/ft_mxfp8.c \
	$(FOUNDRY)/tt/ft_tt_tilize.c $(FOUNDRY)/tt/convert/ft_gguf_write.c $(FOUNDRY)/tt/convert/ft_gguf_map.c \
	$(FOUNDRY)/tt/convert/ft_gguf_dequant.c $(FOUNDRY)/tt/convert/ft_float_convert.c
INKLING2_RELEASE_SRC = tests/inkling2_release_tiny.c tests/inkling2_tiny.c tests/qwen4exp_tiny_meta.c \
	$(filter-out $(PN_SRC) $(FOUNDRY_SRC),$(INKLING2_RELEASE_FOUNDRY))
tests/inkling2_release_gate: tests/inkling2_release_gate.c $(INKLING2_RELEASE_SRC) $(INKLING2_SRC) $(PN_SRC) \
		$(FOUNDRY_SRC) $(ALL_HDR) tests/inkling2_release_tiny.h tests/inkling2_tiny.h
	$(CC) $(CFLAGS) -I$(FOUNDRY)/tt -o $@ tests/inkling2_release_gate.c $(INKLING2_RELEASE_SRC) $(INKLING2_SRC) $(PN_SRC) \
		$(FOUNDRY_SRC) $(LDFLAGS) -lm
# The routing census dump (CPU forward over a token file; every visit's top-k).
tests/inkling2_route_dump: tests/inkling2_route_dump.c tests/inkling2_tokens.h $(INKLING2_SRC) $(PN_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/inkling2_route_dump.c $(INKLING2_SRC) $(PN_SRC) $(FOUNDRY_SRC) $(LDFLAGS) -lm
# Inkling 2 Mini forward dumps: teacher-forced (tools/oracle/qwen36_oracle_compare format) from the CPU oracle, its
# bf16-operand floor (--bf16-moe) or, built USE_TT=1, the card MoE (--card, src/models/inkling2_tt.c).
tests/inkling2_fwd_dump: tests/inkling2_fwd_dump.c tests/inkling2_tokens.h src/models/inkling2_tt.c src/models/inkling2_tt.h \
		$(INKLING2_SRC) $(PN_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	$(CC) $(filter-out -ffast-math -Ofast,$(CFLAGS)) -fno-fast-math -Wno-attributes -o $@ tests/inkling2_fwd_dump.c \
		$(INKLING2_SRC) $(PN_SRC) $(FOUNDRY_SRC) -lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)
# Inkling 2 Mini on p150: rtriad_bf16 over the release FTTW's BF16 dense weights vs the CPU, member-count identity
# (the runner), a red. Needs USE_TT=1, a card and the artifact.
tests/test_tt_inkling_dense: tests/test_tt_inkling_dense.c $(INKLING2_SRC) $(PN_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	$(CC) $(filter-out -ffast-math -Ofast,$(CFLAGS)) -fno-fast-math -Wno-attributes -o $@ tests/test_tt_inkling_dense.c \
		$(INKLING2_SRC) $(PN_SRC) $(FOUNDRY_SRC) -lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)
# Inkling 2 Mini forward gate: a candidate (card / floor) vs the oracle over several docs under registered bars.
tests/inkling2_fwd_gate: tests/inkling2_fwd_gate.c
	$(CC) $(filter-out -ffast-math -Ofast,$(CFLAGS)) -fno-fast-math -o $@ tests/inkling2_fwd_gate.c -lm
# The eight fp32 summation orders: each matches a double softmax, and seven differ from order 0.
tests/test_ik_sum_order: tests/test_ik_sum_order.c src/models/inkling2_sumorder.c src/models/inkling2_sumorder.h
	$(CC) $(filter-out -ffast-math -Ofast,$(CFLAGS)) -fno-fast-math -ffp-contract=off -o $@ tests/test_ik_sum_order.c \
		src/models/inkling2_sumorder.c -lm
# The shadow probe's report: per-variant local routing flips and step errors, the replay check.
tests/inkling2_shadow_report: tests/inkling2_shadow_report.c src/models/inkling2_attnprobe.h
	$(CC) $(filter-out -ffast-math -Ofast,$(CFLAGS)) -fno-fast-math -o $@ tests/inkling2_shadow_report.c -lm
# The attention probe: fp32 equals the flash orders bit for bit, the card's points round, hi / lo is closer.
tests/test_ik_attn_probe: tests/test_ik_attn_probe.c src/models/inkling2_attnprobe.c src/models/inkling2_attnprobe.h \
		src/models/inkling2_sumorder.c src/models/inkling2_sumorder.h
	$(CC) $(filter-out -ffast-math -Ofast,$(CFLAGS)) -fno-fast-math -ffp-contract=off -o $@ tests/test_ik_attn_probe.c \
		src/models/inkling2_attnprobe.c src/models/inkling2_sumorder.c -lm
# The shadow's card replays (kind 7) with CPU stand-ins for the card on the tiny model; `--red` must fail.
tests/test_ik_shadow_replay: tests/test_ik_shadow_replay.c tests/inkling2_tiny.c tests/qwen4exp_tiny_meta.c $(PN_OBJ) \
		$(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(ORACLE_LINK_CFLAGS) -fno-fast-math -o $@ tests/test_ik_shadow_replay.c tests/inkling2_tiny.c tests/qwen4exp_tiny_meta.c \
		$(FOUNDRY)/tt/convert/ft_gguf_write.c $(PN_OBJ) $(FOUNDRY_OBJ) -lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)
# The FFN controller under a card form (inkling2_ctlform.h) and the shadow's build-19 variants; `--red` must fail.
tests/test_ik_ctl_form: tests/test_ik_ctl_form.c tests/inkling2_tiny.c tests/qwen4exp_tiny_meta.c $(PN_OBJ) \
		$(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(ORACLE_LINK_CFLAGS) -fno-fast-math -o $@ tests/test_ik_ctl_form.c tests/inkling2_tiny.c tests/qwen4exp_tiny_meta.c \
		$(FOUNDRY)/tt/convert/ft_gguf_write.c $(PN_OBJ) $(FOUNDRY_OBJ) -lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)
# The attention side's controllers under a card form (inkling2_ctlattn.h, the shadow's kind 8); `--red` must fail.
tests/test_ik_ctl_attn: tests/test_ik_ctl_attn.c tests/inkling2_tiny.c tests/qwen4exp_tiny_meta.c $(PN_OBJ) \
		$(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(ORACLE_LINK_CFLAGS) -fno-fast-math -o $@ tests/test_ik_ctl_attn.c tests/inkling2_tiny.c tests/qwen4exp_tiny_meta.c \
		$(FOUNDRY)/tt/convert/ft_gguf_write.c $(PN_OBJ) $(FOUNDRY_OBJ) -lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)
# The card stream's mix and conv (foundry tt/tests/ft_tt_ikres_model.h) against the CPU reference's.
tests/test_ik_mix_card: tests/test_ik_mix_card.c src/models/inkling2_ops.c src/models/inkling2.h \
		$(FOUNDRY)/tt/tests/ft_tt_ikres_model.h
	$(CC) $(filter-out -ffast-math -Ofast,$(CFLAGS)) -fno-fast-math -ffp-contract=off -o $@ tests/test_ik_mix_card.c \
		src/models/inkling2_ops.c -lm
test-inkling2-release: tests/inkling2_release_gate
	./tests/inkling2_release_gate
	! PN_TILED_RED=1 ./tests/inkling2_release_gate

tests/qwen4_ple_hash_ref: tests/qwen4_ple_hash_ref.c
	$(CC) $(CFLAGS) -o $@ tests/qwen4_ple_hash_ref.c

tests/qwen4_ple_rows: tests/qwen4_ple_rows.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/qwen4_ple_rows.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/qwen4exp_tiny_gate: tests/qwen4exp_tiny_gate.c tests/qwen4exp_dump.h $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/qwen4exp_tiny_gate.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Oracle mode (3.6b): GGML_CPU forward vs llama.cpp graph dumps, every tapped node bit for bit.
tests/qwen4exp_oracle_gate: tests/qwen4exp_oracle_gate.c tests/qwen4exp_dump.h $(PN_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	$(CC) $(ORACLE_LINK_CFLAGS) -o $@ tests/qwen4exp_oracle_gate.c $(PN_SRC) $(FOUNDRY_SRC) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# MTP block (3.7) + oracle decode: tiny MTP rows and greedy decode vs llama.cpp's draft-mtp dumps.
tests/qwen4exp_mtp_gate: tests/qwen4exp_mtp_gate.c tests/qwen4exp_dump.h $(PN_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	$(CC) $(ORACLE_LINK_CFLAGS) -o $@ tests/qwen4exp_mtp_gate.c $(PN_SRC) $(FOUNDRY_SRC) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Qwen4 gate G1 / G1s on the real Q8_0 (a CPU host, against llama.cpp's ids).
tests/qwen4exp_g1: tests/qwen4exp_g1.c $(PN_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	$(CC) $(ORACLE_LINK_CFLAGS) -o $@ tests/qwen4exp_g1.c $(PN_SRC) $(FOUNDRY_SRC) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/test_qwen4exp_hc: tests/test_qwen4exp_hc.c src/models/qwen4exp_hc.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen4exp_hc.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/test_oracle_matvec_pool: tests/test_oracle_matvec_pool.c $(ORACLE_LIB) $(ALL_HDR)
	$(CC) $(ORACLE_LINK_CFLAGS) -o $@ tests/test_oracle_matvec_pool.c $(ORACLE_LIB) -lm $(LDFLAGS)

tests/test_qwen4exp_ple: tests/test_qwen4exp_ple.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen4exp_ple.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Gate G2: foundry's PLE / engram kernels vs the CPU reference on the tiny model.
# Needs USE_CUDA=1 and one K80 die; not part of `make test`.
tests/test_qwen4exp_ple_cuda: tests/test_qwen4exp_ple_cuda.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen4exp_ple_cuda.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Qwen4, gate G2: the foundry hyper-connection kernels vs the CPU reference on the
# tiny model. ONE K80 die and USE_CUDA=1, so not in `test`.
tests/test_qwen4exp_hc_cuda: tests/test_qwen4exp_hc_cuda.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen4exp_hc_cuda.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Qwen4, gate G3 on the tiny model: the single-stage K80 forward vs the CPU
# reference (fp32). ONE K80 die and USE_CUDA=1, so not in `test`. Red proof:
# tests/host/qwen4exp_forward_cuda_red.sh.
tests/test_qwen4exp_forward_cuda: tests/test_qwen4exp_forward_cuda.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen4exp_forward_cuda.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The same gate on the wide tiny model (six GDN k-heads), with a six-rank layout over three boards when
# QWEN4EXP_G3_DEVICES lists six dies (each board's two dies in pairs).
tests/test_qwen4exp_forward_cuda_wide: tests/test_qwen4exp_forward_cuda.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -DQWEN4EXP_TINY_WIDE -o $@ tests/test_qwen4exp_forward_cuda.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) \
		$(FOUNDRY_OBJ) -lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The CPU reference forward on the tiny model's two layouts (merged / split pairs): identical.
# The CPU reference's f16 indexer keys (the K80's idx_f16 = 1) on the tiny model.
tests/test_qwen4exp_idx_f16: tests/test_qwen4exp_idx_f16.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen4exp_idx_f16.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# G3 amended rule: the replay hooks on the tiny model (dump / replay / forced difference) and the
# near-tie compare tools on synthetic dumps, red cases included. The tools are built first (the test runs them).
tests/qwen4exp_idx_dump_compare: tests/qwen4exp_idx_dump_compare.c
	$(CC) $(CFLAGS) -o $@ tests/qwen4exp_idx_dump_compare.c -lm
tests/qwen4exp_router_dump_compare: tests/qwen4exp_router_dump_compare.c
	$(CC) $(CFLAGS) -o $@ tests/qwen4exp_router_dump_compare.c -lm
tests/test_qwen4exp_replay: tests/test_qwen4exp_replay.c tests/qwen4exp_idx_dump_compare tests/qwen4exp_router_dump_compare $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen4exp_replay.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Qwen4's f16 / Q8_0 KV formats on the CPU reference (the K80's opts.kv_type) + load options.
tests/test_qwen4exp_kv: tests/test_qwen4exp_kv.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) $(TT_Q38_FIT_LOCAL_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen4exp_kv.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) $(TT_Q38_FIT_LOCAL_SRC) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The engine's qwen4exp seam on the tiny model (CPU reference): pn_load_ex, one sequence, forward.
tests/test_qwen4exp_engine: tests/test_qwen4exp_engine.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen4exp_engine.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Qwen4 sequences + batched decode on the CPU reference: three conversations decoded together
# = each alone, bit for bit; bind / refusals. Red: tests/host/qwen4exp_slots_red.sh.
# The whole serve (as the serve-scheduler tests link it): a CUDA build of batch_sched_slots.c reaches the
# scheduler, which reaches the serve's speculation and generation code.
tests/test_qwen4exp_slots: tests/test_qwen4exp_slots.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen4exp_slots.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Qwen4 multi-turn: prefix reuse (checkpoint rewind, the prefix cache turn tier) and session
# images, bit for bit on the tiny model (CPU). Red proof: tests/host/qwen4exp_prefix_red.sh.
tests/test_qwen4exp_prefix: tests/test_qwen4exp_prefix.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen4exp_prefix.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Qwen4 prefill on the CPU reference: chunked = one-token steps, bit for bit (every chunk
# schedule across the dense-shortcut edge; the engine seam). Red: tests/host/qwen4exp_prefill_red.sh.
tests/test_qwen4exp_prefill: tests/test_qwen4exp_prefill.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen4exp_prefill.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Qwen4 batched decode on the K80 forward (tiny model): several sequences stepped together = each
# alone, bit for bit, on one die and on 2 TP2 stages + 2 engram dies. Red:
# tests/host/qwen4exp_slots_cuda_red.sh. A bank job (tests/host/qwen4exp_slots_k80.sh MODE=gate).
tests/test_qwen4exp_slots_cuda: tests/test_qwen4exp_slots_cuda.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen4exp_slots_cuda.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The same on the wide tiny model (six GDN k-heads), with 1 stage x 6 ranks when QWEN4EXP_G3_DEVICES lists six dies.
tests/test_qwen4exp_slots_cuda_wide: tests/test_qwen4exp_slots_cuda.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -DQWEN4EXP_TINY_WIDE -o $@ tests/test_qwen4exp_slots_cuda.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Qwen4 MTP speculative decoding on the K80 forward (tiny model): verify rows = steps bit for bit,
# the state digest after every commit = the steps', MTP drafts vs the CPU block, greedy decode by
# draft + verify = plain greedy. Red: tests/host/qwen4exp_mtp_cuda_red.sh.
tests/test_qwen4exp_mtp_cuda: tests/test_qwen4exp_mtp_cuda.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen4exp_mtp_cuda.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The same on the wide tiny model (six GDN k-heads), with 1 stage x 6 ranks when QWEN4EXP_G3_DEVICES lists six dies.
tests/test_qwen4exp_mtp_cuda_wide: tests/test_qwen4exp_mtp_cuda.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -DQWEN4EXP_TINY_WIDE -o $@ tests/test_qwen4exp_mtp_cuda.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Qwen4 MTP on the K80, real model: greedy decode by draft + verify vs plain (LOSSLESS), accepted
# length, aggregate tok/s at N seats and draft depth d. Runs on a K80 bank.
tests/qwen4exp_mtp_k80: tests/qwen4exp_mtp_k80.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/qwen4exp_mtp_k80.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/qwen4exp_mtp_headcheck: tests/qwen4exp_mtp_headcheck.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/qwen4exp_mtp_headcheck.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# K80 die memory retention (ECC off): patterns left wait_s seconds, flipped bytes listed. A bank job.
tests/k80_die_retention: tests/k80_die_retention.c $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/k80_die_retention.c $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Qwen4 batched decode on the K80, real model: each slot's ids vs that conversation alone, and
# aggregate / per-slot decode tok/s at N slots. A bank job (tests/host/qwen4exp_slots_k80.sh).
tests/qwen4exp_slots_k80: tests/qwen4exp_slots_k80.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/qwen4exp_slots_k80.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Qwen4 prefill on the K80 forward (tiny model): chunked passes vs one-token steps and the CPU
# reference, over layouts. USE_CUDA=1 and K80 dies, so not in `test`. Red:
# tests/host/qwen4exp_prefill_cuda_red.sh.
tests/test_qwen4exp_prefill_cuda: tests/test_qwen4exp_prefill_cuda.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen4exp_prefill_cuda.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The same on the wide tiny model (six GDN k-heads), with 1 stage x 6 ranks when QWEN4EXP_G3_DEVICES lists six dies.
tests/test_qwen4exp_prefill_cuda_wide: tests/test_qwen4exp_prefill_cuda.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -DQWEN4EXP_TINY_WIDE -o $@ tests/test_qwen4exp_prefill_cuda.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Qwen4 prefill on the real model, six K80 dies: prefill tok/s at 8k / 32k / 128k and the ids
# vs the one-token path. A bank job (tests/host/qwen4exp_prefill_k80.sh).
tests/qwen4exp_prefill_k80: tests/qwen4exp_prefill_k80.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/qwen4exp_prefill_k80.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Qwen4 prefix reuse + session images on the K80 forward (CUDA host; tests/host/qwen4exp_prefix_k80.sh).
tests/qwen4exp_prefix_k80: tests/qwen4exp_prefix_k80.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/qwen4exp_prefix_k80.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Qwen4 KV formats on the real model, six K80 dies: max cap per format, prefill / decode tok/s and
# the drift per context length against the most precise format that holds it (tests/host/qwen4exp_kv_k80.sh).
tests/qwen4exp_kv_long: tests/qwen4exp_kv_long.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/qwen4exp_kv_long.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/test_qwen4exp_layouts: tests/test_qwen4exp_layouts.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen4exp_layouts.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Qwen4, gate G3 on the real model: the K80 forward (any layout) vs llama.cpp's greedy
# ids or the CPU reference, and decode tok/s. USE_CUDA=1; a bank job.
# G3 on the real model: K80 logprobs vs the fp32 CPU table (no model needed; host-side).
tests/qwen4exp_g3_compare: tests/qwen4exp_g3_compare.c
	$(CC) $(CFLAGS) -o $@ tests/qwen4exp_g3_compare.c -lm

# Qwen4 KV formats on the real model: one K80 run's log-probs against another's (f16 / Q8_0 vs fp32).
tests/qwen4exp_kv_compare: tests/qwen4exp_kv_compare.c
	$(CC) $(CFLAGS) -o $@ tests/qwen4exp_kv_compare.c -lm

tests/qwen4exp_g3: tests/qwen4exp_g3.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/qwen4exp_g3.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The engram .ingot vs its GGUF, every row decoded on the dies (CUDA host).
tests/qwen4exp_engram_check: tests/qwen4exp_engram_check.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/qwen4exp_engram_check.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The K80 engine test: the engine path (pn_load_on, one state, reset) on six dies, run by tests/host/qwen4exp_engine_k80.sh.
tests/qwen4exp_engine_k80: tests/qwen4exp_engine_k80.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/qwen4exp_engine_k80.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The G3 non-finite guard (fast-math build on purpose: a float compare would call NaN a tie).
tests/test_qwen4exp_finite: tests/test_qwen4exp_finite.c tests/qwen4exp_finite.h
	$(CC) $(CFLAGS) -o $@ tests/test_qwen4exp_finite.c -lm

# CPU forward sigmoid / SiLU: finite and accurate under -ffast-math. The _old build is the red proof
# (the pre-fix formula; fails on x86 gcc, run by tests/host/qwen4exp_numdiff_g5.sh, not by `make test`).
tests/test_qwen4exp_sigmoid: tests/test_qwen4exp_sigmoid.c src/models/qwen4exp.h tests/qwen4exp_finite.h
	$(CC) $(CFLAGS) -o $@ tests/test_qwen4exp_sigmoid.c -lm

tests/test_qwen4exp_sigmoid_old: tests/test_qwen4exp_sigmoid.c src/models/qwen4exp.h tests/qwen4exp_finite.h
	$(CC) $(CFLAGS) -DOLD_SIGMOID -o $@ tests/test_qwen4exp_sigmoid.c -lm

# Why the K80 differs from llama.cpp on the real model (a CPU job on the G5). The oracle
# build has no fast-math (the ggml session refuses a flushing process); the _fm build is the fp32
# session as G3's CPU reference is built (-F only).
tests/qwen4exp_numdiff: tests/qwen4exp_numdiff.c tests/qwen4exp_finite.h $(PN_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	$(CC) $(ORACLE_LINK_CFLAGS) -g -rdynamic -o $@ tests/qwen4exp_numdiff.c $(PN_SRC) $(FOUNDRY_SRC) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/qwen4exp_numdiff_fm: tests/qwen4exp_numdiff.c tests/qwen4exp_finite.h $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/qwen4exp_numdiff.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# ASan + UBSan build of the numdiff tool at -O3 (both sessions): finds the oracle's real-model crash (-O1 ASan ran clean).
tests/qwen4exp_numdiff_asan: tests/qwen4exp_numdiff.c tests/qwen4exp_finite.h $(PN_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	$(CC) $(filter-out -O3 -ffast-math -Ofast,$(CFLAGS)) -O3 -g -fno-omit-frame-pointer -fsanitize=address,undefined -o $@ tests/qwen4exp_numdiff.c $(PN_SRC) $(FOUNDRY_SRC) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/test_qwen4exp_hparams: tests/test_qwen4exp_hparams.c $(QWEN4EXP_LOAD_TEST_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen4exp_hparams.c $(QWEN4EXP_LOAD_TEST_SRC) -lm

tests/test_qwen4exp_names: tests/test_qwen4exp_names.c $(QWEN4EXP_LOAD_TEST_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen4exp_names.c $(QWEN4EXP_LOAD_TEST_SRC) -lm

tests/gen_qwen4exp_tiny: tests/gen_qwen4exp_tiny.c $(QWEN4EXP_LOAD_TEST_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/gen_qwen4exp_tiny.c $(QWEN4EXP_LOAD_TEST_SRC) -lm

tests/qwen4_tokenize_lines: tests/qwen4_tokenize_lines.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/qwen4_tokenize_lines.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/test_qwen4exp_tokenizer: tests/test_qwen4exp_tokenizer.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen4exp_tokenizer.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/test_qwen4exp_engram: tests/test_qwen4exp_engram.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen4exp_engram.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The engram from an .ingot file (row access) against its GGUF: same rows, same logits (tiny).
tests/test_qwen4exp_engram_ingot: tests/test_qwen4exp_engram_ingot.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen4exp_engram_ingot.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The trunk as a coded GGUF (.ingot, decoded at load) against its GGUF: same bytes, same logits (tiny).
tests/test_gguf_ingot: tests/test_gguf_ingot.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_gguf_ingot.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# A plain GGUF's released tensors leave the process's memory and read back the same (tiny).
tests/test_gguf_release_plain: tests/test_gguf_release_plain.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_gguf_release_plain.c $(QWEN4EXP_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Batched-prefill causality (reference-free) on every qwen35 batched path the build has:
# CUDA forward_batch + 9b/9c, TT prefill. SKIPs without PN_QWEN35_MODEL or such a path.
# Red proof: tests/causality_red/run_red.sh.
tests/test_qwen35_prefill_causality: tests/test_qwen35_prefill_causality.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen35_prefill_causality.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Metal kernel-coverage gate: every weight the forward DISPATCHES must have a
# Metal matvec kernel registered for its quant type, or the stock mixed-quant
# GGUF turns into garbage logits at Phase-5 bring-up.  Built TWICE from one
# source: the `_fake` binary links a stub fm_matvec_q5k, so Q5_K must flip to
# covered while the other missing types do not.  A gate that printed a constant
# could not tell the two binaries apart — that difference IS the proof it
# measures registration.  Both are model-gated on PN_QWEN35_MODEL.
tests/test_qwen35moe_metal_coverage: tests/test_qwen35moe_metal_coverage.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen35moe_metal_coverage.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/test_qwen35moe_metal_coverage_fake: tests/test_qwen35moe_metal_coverage.c $(PN_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -DPN_COVERAGE_FAKE_KERNEL -o $@ \
		tests/test_qwen35moe_metal_coverage.c $(PN_SRC) $(FOUNDRY_SRC) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Losslessness gate for greedy speculative decoding: proves the speculative
# stream is bit-identical to plain greedy decode for any draft. Needs a model.
tests/test_spec_decode: tests/test_spec_decode.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_spec_decode.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# End-to-end losslessness + realized-speedup measurement for the speculative
# generation loop (pn_spec_generate). Needs a model.
tests/test_spec_generate: tests/test_spec_generate.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_spec_generate.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# M1 bench: verify-pass cost vs number of rows M (picks the default draft width
# and confirms the batched-verify payoff). Needs a model.
tests/bench_verify_rows: tests/bench_verify_rows.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/bench_verify_rows.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# M2/M3 gate: pn_llama_verify_batch ragged multi-sequence verify is bit-identical
# (memcmp) to an independent per-slot forward_batch replay. Needs a model.
tests/test_verify_batch: tests/test_verify_batch.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_verify_batch.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# M4/M5 gate: batched speculative decode (pn_batch_decoder_step_spec) emits a
# token stream bit-identical to plain forward and plain batch decode for any
# draft, across batch sizes, K widths, mixed spec/plain slots, and EOS. Needs a model.
tests/test_spec_batch: tests/test_spec_batch.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_spec_batch.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# MemoryAware unit test (host signals + memwatch publish/read + level
# derivation + reserve policy). Self-contained: links only the mem module + the
# host-signal reader + libm, so it builds and runs on the Mac (no model/GPU).
MEM_SRC = src/core/mem/pn_host_signals.c src/core/mem/pn_memwatch.c \
	src/core/mem/pn_admission.c src/core/mem/pn_ladder.c \
	src/serve/signal_handlers.c
tests/test_memwatch: tests/test_memwatch.c $(MEM_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_memwatch.c $(MEM_SRC) $(CUDA_SRC) -lm $(LDFLAGS) $(LDFLAGS_CUDA)

# B5: host anon RAM stays flat across many concurrent requests (glibc only;
# SKIPs elsewhere). Runs the unmanaged heap (must grow) and pn_host_heap
# (must stay flat) in child processes.
tests/test_host_heap_churn: tests/test_host_heap_churn.c src/core/mem/pn_host_heap.c src/models/qwen35moe_state_snapshot.c $(HOST_ADMIT_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_host_heap_churn.c src/core/mem/pn_host_heap.c \
		src/models/qwen35moe_state_snapshot.c $(HOST_ADMIT_SRC) -lm $(LDFLAGS)

# The margin draw returns the dense draw's token for the same uniform (sampler_margin_draw.h).
tests/test_sampler_margin_draw: tests/test_sampler_margin_draw.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_sampler_margin_draw.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Short logits row (engine.h pn_sampler_short_row): a draw from the exact top 257 + fill is the
# full row's draw, token and RNG state, on both serve shapes (red arms must mismatch).
tests/test_sampler_short_row: tests/test_sampler_short_row.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_sampler_short_row.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# B6: a thread that samples frees its _Thread_local sampler buffers at exit
# (the serve samples token #1 on a per-request thread).
tests/test_sampler_thread_scratch: tests/test_sampler_thread_scratch.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_sampler_thread_scratch.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Die-manager unit test (placement primitive). Self-contained: logical
# dies only — links just the die-manager module, no model/GPU, so it builds
# and runs on the Mac. The pn_dm_init_cuda probe is validated on the K80 test machine.
tests/test_die_manager: tests/test_die_manager.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_die_manager.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Model-registry unit test (multi-model serving). Bookkeeping asserts
# run everywhere; the model-backed part (two names resident, generation,
# unload-drain) uses models/qwen3-0.6b-Q8_0.gguf and skips if it is absent
# (override with PN_TEST_MODEL).
tests/test_model_registry: tests/test_model_registry.c src/serve/model_registry.c src/serve/music_backend.c src/serve/speech_backend.c src/serve/frames_backend.c src/serve/images_backend.c src/serve/model_session.c src/serve/model_replica_route.c src/serve/replica_affinity.c src/serve/batch_sched.c src/serve/batch_sched_turn_checkpoint.c src/serve/batch_sched_admission.c src/serve/batch_sched_watchdog.c src/serve/batch_sched_slots.c src/serve/batch_sched_spec.c src/serve/serve_spec_mtp_cuda.c src/serve/request_profile.c src/serve/serve_backend_guard.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_model_registry.c src/serve/model_registry.c src/serve/music_backend.c src/serve/speech_backend.c src/serve/frames_backend.c src/serve/images_backend.c src/serve/model_session.c src/serve/model_replica_route.c src/serve/replica_affinity.c src/serve/batch_sched.c src/serve/batch_sched_turn_checkpoint.c src/serve/batch_sched_admission.c src/serve/batch_sched_watchdog.c src/serve/batch_sched_slots.c src/serve/batch_sched_spec.c src/serve/serve_spec_mtp_cuda.c src/serve/request_profile.c src/serve/serve_backend_guard.c \
		$(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Unload-reclaim regression (the /admin/models/unload die leak). Proves the die
# budget comes BACK — a DIFFERENT model loads onto the SAME die in the SAME
# process, on a die sized to fit exactly one — and that an unload which cannot
# drain REFUSES instead of reporting success and stranding the dies. Same link
# set as test_model_registry; logical dies only, so it runs on the Mac.
tests/test_model_unload_reclaim: tests/test_model_unload_reclaim.c src/serve/model_registry.c src/serve/music_backend.c src/serve/speech_backend.c src/serve/frames_backend.c src/serve/images_backend.c src/serve/model_session.c src/serve/model_replica_route.c src/serve/replica_affinity.c src/serve/batch_sched.c src/serve/batch_sched_turn_checkpoint.c src/serve/batch_sched_admission.c src/serve/batch_sched_watchdog.c src/serve/batch_sched_slots.c src/serve/batch_sched_spec.c src/serve/serve_spec_mtp_cuda.c src/serve/request_profile.c src/serve/serve_backend_guard.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_model_unload_reclaim.c src/serve/model_registry.c src/serve/music_backend.c src/serve/speech_backend.c src/serve/frames_backend.c src/serve/images_backend.c src/serve/model_session.c src/serve/model_replica_route.c src/serve/replica_affinity.c src/serve/batch_sched.c src/serve/batch_sched_turn_checkpoint.c src/serve/batch_sched_admission.c src/serve/batch_sched_watchdog.c src/serve/batch_sched_slots.c src/serve/batch_sched_spec.c src/serve/serve_spec_mtp_cuda.c src/serve/request_profile.c src/serve/serve_backend_guard.c \
		$(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Unload vs open /session/watch (Argus Unload refused while a chat tab was
# open). Real registry + real watch manager + poll thread over a socketpair: an
# idle or in-grace watch never blocks an unload and gets `model_unloaded`; a
# live turn is waited for, then cancelled; a turn that will not stop refuses.
tests/test_unload_closes_watch: tests/test_unload_closes_watch.c src/serve/model_registry.c src/serve/music_backend.c src/serve/speech_backend.c src/serve/frames_backend.c src/serve/images_backend.c src/serve/model_replica_route.c src/serve/replica_affinity.c src/serve/session_watch.c src/serve/model_session.c src/serve/http_server.c src/serve/http_body.c src/serve/batch_sched.c src/serve/batch_sched_turn_checkpoint.c src/serve/batch_sched_admission.c src/serve/batch_sched_watchdog.c src/serve/batch_sched_slots.c src/serve/batch_sched_spec.c src/serve/serve_spec_mtp_cuda.c src/serve/request_profile.c src/serve/serve_backend_guard.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_unload_closes_watch.c src/serve/model_registry.c src/serve/music_backend.c src/serve/speech_backend.c src/serve/frames_backend.c src/serve/images_backend.c src/serve/model_replica_route.c src/serve/replica_affinity.c src/serve/session_watch.c src/serve/model_session.c src/serve/http_server.c src/serve/http_body.c src/serve/batch_sched.c src/serve/batch_sched_turn_checkpoint.c src/serve/batch_sched_admission.c src/serve/batch_sched_watchdog.c src/serve/batch_sched_slots.c src/serve/batch_sched_spec.c src/serve/serve_spec_mtp_cuda.c src/serve/request_profile.c src/serve/serve_backend_guard.c \
		$(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The silent-deploy class: compiled-backend identity, the refuse-to-start guard
# for a `--dies` this binary cannot honour, and the SERVED-vs-configured
# concurrency the two JSON surfaces advertise. Links the whole serve + engine
# (like test_serve_sched_qwen35) so the JSON assertions run the REAL
# oai_handle_models / ma_handle_models over a socketpair rather than a
# reimplementation of them. No GPU, no model file, no network.
tests/test_serve_nonstream_disconnect: tests/test_serve_nonstream_disconnect.c $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_serve_nonstream_disconnect.c $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The engine's transcription backend without a model (bad inputs, which models transcribe).
tests/test_asr_backend: tests/test_asr_backend.c $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_asr_backend.c $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)
# POST /v1/audio/transcriptions end to end on the CPU core with the tiny Qwen3-ASR model.
QWEN3_ASR_TINY_SRC = tests/qwen3_asr_tiny.c tests/qwen4exp_tiny_meta.c $(FOUNDRY)/tt/convert/ft_gguf_write.c
tests/test_asr_route_e2e: tests/test_asr_route_e2e.c $(QWEN3_ASR_TINY_SRC) $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_asr_route_e2e.c $(QWEN3_ASR_TINY_SRC) $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# POST /v1/audio/transcriptions through the real handler with a fake backend (no model).
tests/test_openai_audio: tests/test_openai_audio.c $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_openai_audio.c $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Live sessions across two copies of a speech model: opens spread, requests follow the session's copy (tiny, CPU).
tests/test_asr_replica_route: tests/test_asr_replica_route.c $(QWEN3_ASR_TINY_SRC) $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_asr_replica_route.c $(QWEN3_ASR_TINY_SRC) $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# /v1/audio/transcriptions/sessions through the real handler with a fake stream backend (no model).
tests/test_openai_audio_stream: tests/test_openai_audio_stream.c $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_openai_audio_stream.c $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# POST /v1/audio/generations through the real handler with a fake music backend (no model).
tests/test_openai_speech: tests/test_openai_speech.c $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_openai_speech.c $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# POST /v1/frames/interpolations through the real handler with a fake frames backend (no model).
# The k80-stage layout (roles, a loopback stage, the HTTP stage on localhost) on a tiny Z-Image, the CPU.
tests/test_zimage_stage: tests/test_zimage_stage.c tests/zimage_tiny.h $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -iquote src/serve -o $@ tests/test_zimage_stage.c $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) \
		$(FOUNDRY)/tt/convert/ft_gguf_write.c -lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The engine's image path (pn_image_generate, the route's engine backend) on a tiny Z-Image, the CPU.
tests/test_images_serve_zimage: tests/test_images_serve_zimage.c tests/zimage_tiny.h $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -iquote src/serve -o $@ tests/test_images_serve_zimage.c $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) \
		$(FOUNDRY)/tt/convert/ft_gguf_write.c -lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# POST /v1/images/generations and /edits through the real handlers with a fake image backend (no model).
tests/test_openai_images: tests/test_openai_images.c tests/frames_test_form.h $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -iquote src/serve -o $@ tests/test_openai_images.c $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/test_openai_frames: tests/test_openai_frames.c tests/frames_test_form.h $(PN_SRC) $(SERVE_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -iquote src/serve -o $@ tests/test_openai_frames.c $(PN_SRC) $(SERVE_SRC) $(FOUNDRY_SRC) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# POST /v1/audio/voices/encode on a fake speech backend (no model).
tests/test_openai_voice_encode: tests/test_openai_voice_encode.c $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_openai_voice_encode.c $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# POST /v1/frames/interpolations end to end on the CPU core: a synthetic RIFE GGUF through the registry.
tests/test_frames_serve_rife: tests/test_frames_serve_rife.c tests/frames_test_form.h $(PN_SRC) $(SERVE_SRC) \
		$(FOUNDRY)/tt/convert/ft_gguf_write.c $(FOUNDRY_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -iquote src/serve -o $@ tests/test_frames_serve_rife.c $(PN_SRC) $(SERVE_SRC) $(FOUNDRY)/tt/convert/ft_gguf_write.c \
		$(FOUNDRY_SRC) -lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/test_openai_music: tests/test_openai_music.c $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_openai_music.c $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/test_host_admit_serve: tests/test_host_admit_serve.c $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_host_admit_serve.c $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/test_backend_guard: tests/test_backend_guard.c $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_backend_guard.c $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Dispatch-layer bs_get_load() accessor test (Phase G0). Exercises the pure
# slot/queue snapshot (sched==NULL single-user + hand-built cap=4 states);
# links batch_sched.c + the engine (batch_sched.c's other fns need it), no GPU.
tests/test_bs_load: tests/test_bs_load.c src/serve/batch_sched.c src/serve/batch_sched_turn_checkpoint.c src/serve/batch_sched_admission.c src/serve/batch_sched_watchdog.c src/serve/batch_sched_slots.c src/serve/batch_sched_spec.c src/serve/serve_spec_mtp_cuda.c src/serve/request_profile.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_bs_load.c src/serve/batch_sched.c src/serve/batch_sched_turn_checkpoint.c src/serve/batch_sched_admission.c src/serve/batch_sched_watchdog.c src/serve/batch_sched_slots.c src/serve/batch_sched_spec.c src/serve/serve_spec_mtp_cuda.c src/serve/request_profile.c \
		$(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# A finished slot queued in bs_slot_finalize makes a long prefill yield at its next
# chunk boundary (its reply waits on finalize). Hand-built scheduler, no GPU.
# A slot retired mid-step waits for the step (a driver MTP cycle frees nothing under it). Hand-built scheduler, no GPU.
tests/test_bs_retire_waits_step: tests/test_bs_retire_waits_step.c src/serve/batch_sched.c src/serve/batch_sched_turn_checkpoint.c src/serve/batch_sched_admission.c src/serve/batch_sched_watchdog.c src/serve/batch_sched_slots.c src/serve/batch_sched_spec.c src/serve/serve_spec_mtp_cuda.c src/serve/request_profile.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_bs_retire_waits_step.c src/serve/batch_sched.c src/serve/batch_sched_turn_checkpoint.c src/serve/batch_sched_admission.c src/serve/batch_sched_watchdog.c src/serve/batch_sched_slots.c src/serve/batch_sched_spec.c src/serve/serve_spec_mtp_cuda.c src/serve/request_profile.c \
		$(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/test_bs_finalize_yield: tests/test_bs_finalize_yield.c src/serve/batch_sched.c src/serve/batch_sched_turn_checkpoint.c src/serve/batch_sched_admission.c src/serve/batch_sched_watchdog.c src/serve/batch_sched_slots.c src/serve/batch_sched_spec.c src/serve/serve_spec_mtp_cuda.c src/serve/request_profile.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_bs_finalize_yield.c src/serve/batch_sched.c src/serve/batch_sched_turn_checkpoint.c src/serve/batch_sched_admission.c src/serve/batch_sched_watchdog.c src/serve/batch_sched_slots.c src/serve/batch_sched_spec.c src/serve/serve_spec_mtp_cuda.c src/serve/request_profile.c \
		$(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/test_decode_budget: tests/test_decode_budget.c src/serve/batch_sched.c src/serve/batch_sched_turn_checkpoint.c src/serve/batch_sched_admission.c src/serve/batch_sched_watchdog.c src/serve/batch_sched_slots.c src/serve/batch_sched_spec.c src/serve/serve_spec_mtp_cuda.c src/serve/request_profile.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_decode_budget.c src/serve/batch_sched.c src/serve/batch_sched_turn_checkpoint.c src/serve/batch_sched_admission.c src/serve/batch_sched_watchdog.c src/serve/batch_sched_slots.c src/serve/batch_sched_spec.c src/serve/serve_spec_mtp_cuda.c src/serve/request_profile.c \
		$(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/test_bs_prefill_rr: tests/test_bs_prefill_rr.c src/serve/batch_sched.c src/serve/batch_sched_turn_checkpoint.c src/serve/batch_sched_admission.c src/serve/batch_sched_watchdog.c src/serve/batch_sched_slots.c src/serve/batch_sched_spec.c src/serve/serve_spec_mtp_cuda.c src/serve/request_profile.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_bs_prefill_rr.c src/serve/batch_sched.c src/serve/batch_sched_turn_checkpoint.c src/serve/batch_sched_admission.c src/serve/batch_sched_watchdog.c src/serve/batch_sched_slots.c src/serve/batch_sched_spec.c src/serve/serve_spec_mtp_cuda.c src/serve/request_profile.c \
		$(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The per-request [req] timing line: fields, decode rate, arrival mark, release stats.
tests/test_request_timing_line: tests/test_request_timing_line.c src/serve/request_timing_line.c src/serve/batch_sched.c src/serve/batch_sched_turn_checkpoint.c src/serve/batch_sched_admission.c src/serve/batch_sched_watchdog.c src/serve/batch_sched_slots.c src/serve/batch_sched_spec.c src/serve/serve_spec_mtp_cuda.c src/serve/request_profile.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_request_timing_line.c src/serve/request_timing_line.c src/serve/batch_sched.c src/serve/batch_sched_turn_checkpoint.c src/serve/batch_sched_admission.c src/serve/batch_sched_watchdog.c src/serve/batch_sched_slots.c src/serve/batch_sched_spec.c src/serve/serve_spec_mtp_cuda.c src/serve/request_profile.c \
		$(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# B3/B4: a decode slot's owner always gets control back (watched token wait,
# legacy wait limit, SSE write failure + send timeout). Hand-built scheduler.
tests/test_bs_prefill_share: tests/test_bs_prefill_share.c src/serve/batch_sched_prefill_share.h
	$(CC) $(CFLAGS) -o $@ tests/test_bs_prefill_share.c -lm

tests/test_bs_pd_budget: tests/test_bs_pd_budget.c src/serve/batch_sched_pd_budget.h
	$(CC) $(CFLAGS) -o $@ tests/test_bs_pd_budget.c -lm

tests/test_decode_watchdog: tests/test_decode_watchdog.c src/serve/batch_sched.c src/serve/batch_sched_turn_checkpoint.c src/serve/batch_sched_admission.c src/serve/batch_sched_watchdog.c src/serve/batch_sched_slots.c src/serve/batch_sched_spec.c src/serve/serve_spec_mtp_cuda.c src/serve/request_profile.c src/serve/http_server.c src/serve/http_body.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_decode_watchdog.c src/serve/batch_sched.c src/serve/batch_sched_turn_checkpoint.c src/serve/batch_sched_admission.c src/serve/batch_sched_watchdog.c src/serve/batch_sched_slots.c src/serve/batch_sched_spec.c src/serve/serve_spec_mtp_cuda.c src/serve/request_profile.c src/serve/http_server.c src/serve/http_body.c \
		$(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/test_think_flip_backlog: tests/test_think_flip_backlog.c src/serve/serve_emitter.c $(TEST_GRP_SRC) src/serve/batch_sched.c src/serve/batch_sched_turn_checkpoint.c src/serve/batch_sched_admission.c src/serve/batch_sched_watchdog.c src/serve/batch_sched_slots.c src/serve/batch_sched_spec.c src/serve/serve_spec_mtp_cuda.c src/serve/request_profile.c src/serve/http_server.c src/serve/http_body.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_think_flip_backlog.c src/serve/serve_emitter.c $(TEST_GRP_SRC) src/serve/batch_sched.c src/serve/batch_sched_turn_checkpoint.c src/serve/batch_sched_admission.c src/serve/batch_sched_watchdog.c src/serve/batch_sched_slots.c src/serve/batch_sched_spec.c src/serve/serve_spec_mtp_cuda.c src/serve/request_profile.c src/serve/http_server.c src/serve/http_body.c \
		$(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# A4: unit tests for pn_gguf_dequantize_row (per-row byte-offset math +
# per-row == slice-of-full-tensor) and pn_qwen35moe_model_embed_row.
# Part A always runs (synthetic data); Part B needs PN_TEST_MODEL (a real GGUF).
# The card-format oracle's weight path (gguf_fttw_overlay + gguf_tiled + qweight_tiled, and the
# PN_MIXW_BFP4 repack in gguf_fttw_repack), with
# fixtures built by foundry's own converter. Green run, then the red run (one tile per column
# decoded with its exponent off by one) which must FAIL.
FTTW_ORACLE_TEST_SRC = tests/test_fttw_oracle.c src/formats/gguf.c src/core/pn_log.c src/formats/gguf_dequant.c \
	src/formats/gguf_tiled.c src/formats/gguf_fttw_overlay.c src/formats/gguf_fttw_repack.c \
	src/core/qweight.c src/core/qweight_tiled.c \
	src/accel/simd.c $(HOST_ADMIT_SRC) $(THREADPOOL_SRC) \
	$(FOUNDRY)/tt/convert/ft_bfp.c $(FOUNDRY)/tt/convert/ft_float_convert.c $(FOUNDRY)/tt/convert/ft_gguf_map.c \
	$(FOUNDRY)/tt/convert/ft_gguf_dequant.c $(FOUNDRY)/tt/convert/ft_gguf_write.c \
	$(FOUNDRY)/tt/convert/ft_tt_precision_ledger.c $(FOUNDRY)/tt/convert/ft_tt_weight_convert.c \
	$(FOUNDRY)/tt/convert/ft_tt_ingottt.c $(FOUNDRY)/tt/convert/ft_tt_ingottt_file.c \
	$(FOUNDRY)/tt/ft_tt_tilize.c
# The oracle's tile-column decode (NEON fast path) vs foundry's codec + the scalar transpose, and the
# fused one-row matvec vs pn_dot_f32 over that reference.
tests/test_tiled_fast_decode: tests/test_tiled_fast_decode.c src/formats/gguf_tiled.c src/formats/gguf_tiled.h \
	src/accel/simd.c src/formats/gguf_dequant.c src/formats/gguf.c src/core/pn_log.c $(HOST_ADMIT_SRC) $(FOUNDRY)/tt/convert/ft_bfp.c
	$(CC) $(CFLAGS) -o $@ tests/test_tiled_fast_decode.c src/formats/gguf_tiled.c src/accel/simd.c \
		src/formats/gguf_dequant.c src/formats/gguf.c src/core/pn_log.c $(HOST_ADMIT_SRC) $(FOUNDRY)/tt/convert/ft_bfp.c -lm

tests/test_fttw_oracle: $(FTTW_ORACLE_TEST_SRC)
	$(CC) $(CFLAGS) -o $@ $(FTTW_ORACLE_TEST_SRC) -lm $(LDFLAGS) $(LDFLAGS_BLAS)

# The oracle's dumper, whole-program like the tests.
tools/oracle/qwen36_oracle_dump: tools/oracle/qwen36_oracle_dump.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tools/oracle/qwen36_oracle_dump.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tools/oracle/qwen36_oracle_compare: tools/oracle/qwen36_oracle_compare.c
	$(CC) $(CFLAGS) -o $@ tools/oracle/qwen36_oracle_compare.c -lm

# llama-perplexity's PPL through the serving path (pn_infer token by token: the CPU forward, or the CUDA dense forward
# on a die); the log-softmax without -ffast-math.
tools/ppl/moltra-ppl: tools/ppl/moltra_ppl.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(ORACLE_LINK_CFLAGS) -fno-fast-math -ffp-contract=off -o $@ tools/ppl/moltra_ppl.c \
		$(PN_OBJ) $(FOUNDRY_OBJ) -lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# llama-perplexity --kl-divergence on one CUDA die (tools/kld): the KL arithmetic with the oracle's strict FP flags
# (llama.cpp's CPU rounding), linked without -ffast-math; a USE_CUDA=1 build (without CUDA it only says so).
tools/kld/moltra-kld: tools/kld/moltra_kld.c tools/kld/kld_math.c tools/kld/kld_math.h $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(ORACLE_CFLAGS) -c -o tools/kld/kld_math.o tools/kld/kld_math.c
	$(CC) $(ORACLE_LINK_CFLAGS) -fno-fast-math -ffp-contract=off -o $@ tools/kld/moltra_kld.c tools/kld/kld_math.o \
		$(PN_OBJ) $(FOUNDRY_OBJ) -lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)
	rm -f tools/kld/kld_math.o

# The KL arithmetic against independent formulas; the red build (the KL term's sign flipped) must fail.
tests/test_kld_math: tests/test_kld_math.c tools/kld/kld_math.c tools/kld/kld_math.h
	$(CC) $(ORACLE_CFLAGS) -o $@ tests/test_kld_math.c tools/kld/kld_math.c -lm
	$(CC) $(ORACLE_CFLAGS) -DKLD_RED=1 -o $@.red tests/test_kld_math.c tools/kld/kld_math.c -lm

test-fttw-oracle: tests/test_fttw_oracle
	mkdir -p build && ./tests/test_fttw_oracle
	! PN_TILED_RED=1 ./tests/test_fttw_oracle --red

tests/test_embed_row: tests/test_embed_row.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_embed_row.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/test_embed_model: tests/test_embed_model.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_embed_model.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The column-tile permutation that de-interleaves a joint Q+gate projection. Links ONLY the
# module under test: it has no device, no artifact and no USE_TT, which is the point — the
# de-interleave is the one on-card attention item with no proven shape to inherit, so its arithmetic
# is settled with no card and on any host.
tests/test_tt_column_runs: tests/test_tt_column_runs.c src/accel/tt/pn_tt_column_runs.c \
                           src/accel/tt/pn_tt_column_runs.h
	$(CC) $(CFLAGS) -o $@ tests/test_tt_column_runs.c src/accel/tt/pn_tt_column_runs.c -lm

# The elementwise core split's tile arithmetic. Links ONLY the module under test — no device,
# no artifact, no USE_TT — because the one thing a split can get wrong that nothing reports is
# an ADDRESS, and that is settled here rather than on a card.
# The grid M split's row partition (pn_tt_grid_msplit.h): the module alone, no card.
tests/test_tt_grid_msplit: tests/test_tt_grid_msplit.c src/accel/tt/pn_tt_grid_msplit.c \
                           src/accel/tt/pn_tt_grid_msplit.h
	$(CC) $(CFLAGS) -o $@ tests/test_tt_grid_msplit.c src/accel/tt/pn_tt_grid_msplit.c

# The grid A-multicast policy (pn_tt_grid_amc_policy.h): the module alone, no card.
tests/test_tt_grid_amc: tests/test_tt_grid_amc.c src/accel/tt/pn_tt_grid_amc_policy.c \
                        src/accel/tt/pn_tt_grid_amc_policy.h
	$(CC) $(CFLAGS) -o $@ tests/test_tt_grid_amc.c src/accel/tt/pn_tt_grid_amc_policy.c

# G.2 grid step marks (pn_tt_grid_marks.h): the module alone, no card.
tests/test_tt_grid_marks: tests/test_tt_grid_marks.c src/accel/tt/pn_tt_grid_marks.c \
                          src/accel/tt/pn_tt_grid_marks.h
	$(CC) $(CFLAGS) -o $@ tests/test_tt_grid_marks.c src/accel/tt/pn_tt_grid_marks.c

# The grid idle guard (pn_tt_grid_idle.h): the module alone, no card.
tests/test_tt_grid_idle: tests/test_tt_grid_idle.c src/accel/tt/pn_tt_grid_idle.c \
                         src/accel/tt/pn_tt_grid_idle.h
	$(CC) $(CFLAGS) -o $@ tests/test_tt_grid_idle.c src/accel/tt/pn_tt_grid_idle.c

# The same with a guard that never re-arms: must FAIL.
test-tt-grid-idle-red:
	rm -f tests/test_tt_grid_idle_red
	$(CC) $(CFLAGS) -DPN_TT_GRID_IDLE_RED -o tests/test_tt_grid_idle_red \
	  tests/test_tt_grid_idle.c src/accel/tt/pn_tt_grid_idle.c
	! ./tests/test_tt_grid_idle_red
	rm -f tests/test_tt_grid_idle_red

# The prefill overlap's step placement (qwen35moe_prefill_ov_plan.h): the module alone.
tests/test_qwen35_ov_plan: tests/test_qwen35_ov_plan.c src/models/qwen35moe_prefill_ov_plan.c \
                           src/models/qwen35moe_prefill_ov_plan.h
	$(CC) $(CFLAGS) -o $@ tests/test_qwen35_ov_plan.c src/models/qwen35moe_prefill_ov_plan.c

# U.3 levers 2 and 3, the prefill's embedding gathers (qwen35moe_prefill_embed.h): the module alone.
tests/test_qwen35_prefill_embed: tests/test_qwen35_prefill_embed.c \
                                 src/models/qwen35moe_prefill_embed.c \
                                 src/models/qwen35moe_prefill_embed.h
	$(CC) $(CFLAGS) -o $@ tests/test_qwen35_prefill_embed.c src/models/qwen35moe_prefill_embed.c

# The same with a take that does not join the worker, then with the MTP rows unshifted: both FAIL.
test-qwen35-prefill-embed-red:
	rm -f tests/test_qwen35_prefill_embed_red
	$(CC) $(CFLAGS) -DPN_PREFILL_EMBED_RED_NO_JOIN -o tests/test_qwen35_prefill_embed_red \
	  tests/test_qwen35_prefill_embed.c src/models/qwen35moe_prefill_embed.c
	! ./tests/test_qwen35_prefill_embed_red
	$(CC) $(CFLAGS) -DPN_PREFILL_EMBED_RED_SHIFT -o tests/test_qwen35_prefill_embed_red \
	  tests/test_qwen35_prefill_embed.c src/models/qwen35moe_prefill_embed.c
	! ./tests/test_qwen35_prefill_embed_red
	rm -f tests/test_qwen35_prefill_embed_red

# Split-K decode attention's plan (pn_tt_attn_splitk.h): the module alone, no card, no USE_TT.
tests/test_tt_attn_splitk: tests/test_tt_attn_splitk.c src/accel/tt/pn_tt_attn_splitk.c \
                           src/accel/tt/pn_tt_attn_splitk.h
	$(CC) $(CFLAGS) -o $@ tests/test_tt_attn_splitk.c src/accel/tt/pn_tt_attn_splitk.c -lm

# The same with every chunk overlapping its predecessor by a tile: must FAIL. Rebuilt every
# time (macOS make 3.81 one-second mtimes).
test-tt-attn-splitk-red:
	rm -f tests/test_tt_attn_splitk_red
	$(CC) $(CFLAGS) -DPN_TT_ATTN_SPLITK_RED -o tests/test_tt_attn_splitk_red \
	  tests/test_tt_attn_splitk.c src/accel/tt/pn_tt_attn_splitk.c -lm
	! ./tests/test_tt_attn_splitk_red

# Dispatch replay across split-K's plan changes (pn_tt_attn_splitk_plan_key): no card, no USE_TT.
tests/test_tt_dispatch_shape_key: tests/test_tt_dispatch_shape_key.c src/accel/tt/pn_tt_attn_splitk.c \
                                  src/accel/tt/pn_tt_attn_splitk.h
	$(CC) $(CFLAGS) -o $@ tests/test_tt_dispatch_shape_key.c src/accel/tt/pn_tt_attn_splitk.c

# The same with a key that ignores chunk lengths (misses 9,217): must FAIL. Rebuilt every time
# (macOS make 3.81 one-second mtimes).
test-tt-dispatch-shape-key-red:
	rm -f tests/test_tt_dispatch_shape_key_red
	$(CC) $(CFLAGS) -DPN_TT_ATTN_SPLITK_KEY_RED -o tests/test_tt_dispatch_shape_key_red \
	  tests/test_tt_dispatch_shape_key.c src/accel/tt/pn_tt_attn_splitk.c
	! ./tests/test_tt_dispatch_shape_key_red

# Attention fast-math program selection (pn_tt_attn_fast.h): the module alone, no card, no USE_TT.
tests/test_tt_attn_fast: tests/test_tt_attn_fast.c src/accel/tt/pn_tt_attn_fast.c \
                         src/accel/tt/pn_tt_attn_fast.h
	$(CC) $(CFLAGS) -o $@ tests/test_tt_attn_fast.c src/accel/tt/pn_tt_attn_fast.c

# The same with `exp` mapped to the LoFi program: must FAIL. Rebuilt every time (macOS make
# 3.81 one-second mtimes).
test-tt-attn-fast-red:
	rm -f tests/test_tt_attn_fast_red
	$(CC) $(CFLAGS) -DPN_TT_ATTN_FAST_RED -o tests/test_tt_attn_fast_red \
	  tests/test_tt_attn_fast.c src/accel/tt/pn_tt_attn_fast.c
	! ./tests/test_tt_attn_fast_red

# The "96-110,0-15" core-list parser (PN_TT_MATMUL_CORE_LIST): the module alone, no card.
# Build with -DPN_TT_CORE_LIST_RED to see it fail.
tests/test_tt_core_list: tests/test_tt_core_list.c src/accel/tt/pn_tt_core_list.c \
                         src/accel/tt/pn_tt_core_list.h
	$(CC) $(CFLAGS) -o $@ tests/test_tt_core_list.c src/accel/tt/pn_tt_core_list.c

# L1a's prefill lend ledger (pn_tt_lend_ledger.h): the module alone, no card.
tests/test_tt_lend_ledger: tests/test_tt_lend_ledger.c src/accel/tt/pn_tt_lend_ledger.c \
                           src/accel/tt/pn_tt_lend_ledger.h
	$(CC) $(CFLAGS) -o $@ tests/test_tt_lend_ledger.c src/accel/tt/pn_tt_lend_ledger.c

# The same with stuck cores handed back for a boot, then with deep attention off by default
# (L1a never on unasked): each must FAIL.
test-tt-lend-ledger-red:
	rm -f tests/test_tt_lend_ledger_red
	$(CC) $(CFLAGS) -DPN_TT_LEND_LEDGER_RED -o tests/test_tt_lend_ledger_red \
	  tests/test_tt_lend_ledger.c src/accel/tt/pn_tt_lend_ledger.c
	! ./tests/test_tt_lend_ledger_red
	rm -f tests/test_tt_lend_ledger_red
	$(CC) $(CFLAGS) -DPN_TT_LEND_DEFAULT_RED -o tests/test_tt_lend_ledger_red \
	  tests/test_tt_lend_ledger.c src/accel/tt/pn_tt_lend_ledger.c
	! ./tests/test_tt_lend_ledger_red

# Deep-queued prefill attention's schedule (pn_tt_attn_deep.h): the module alone, no card.
tests/test_tt_attn_deep: tests/test_tt_attn_deep.c src/accel/tt/pn_tt_attn_deep.c \
                         src/accel/tt/pn_tt_attn_deep.h
	$(CC) $(CFLAGS) -o $@ tests/test_tt_attn_deep.c src/accel/tt/pn_tt_attn_deep.c

# The same with the last unit never queued, and with no settle before a full ring: both must FAIL.
test-tt-attn-deep-red:
	rm -f tests/test_tt_attn_deep_red
	$(CC) $(CFLAGS) -DPN_TT_ATTN_DEEP_RED -o tests/test_tt_attn_deep_red \
	  tests/test_tt_attn_deep.c src/accel/tt/pn_tt_attn_deep.c
	! ./tests/test_tt_attn_deep_red
	rm -f tests/test_tt_attn_deep_red_overrun
	$(CC) $(CFLAGS) -DPN_TT_ATTN_DEEP_RED_NO_SETTLE -o tests/test_tt_attn_deep_red_overrun \
	  tests/test_tt_attn_deep.c src/accel/tt/pn_tt_attn_deep.c
	! ./tests/test_tt_attn_deep_red_overrun

# Which qwen35 loads get the fastest exact decode defaults (S3a, H2): the module alone, no card.
# Build with -DPN_TT_Q38_DEFAULTS_RED to see it fail (Ornith's shape expected on).
tests/test_tt_q38_decode_defaults: tests/test_tt_q38_decode_defaults.c \
	src/models/qwen35moe_tt_decode_defaults.c src/models/qwen35moe_tt_decode_defaults.h
	$(CC) $(CFLAGS) -o $@ tests/test_tt_q38_decode_defaults.c src/models/qwen35moe_tt_decode_defaults.c

# Gb's slice arithmetic (decode GDN state across banks): the module alone, no card.
# Build with -DPN_TT_GDN_STATE_SLICES_RED to see it fail (a straddling range accepted).
tests/test_tt_gdn_state_slices: tests/test_tt_gdn_state_slices.c \
	src/accel/tt/pn_tt_gdn_state_slices.c src/accel/tt/pn_tt_gdn_state_slices.h
	$(CC) $(CFLAGS) -o $@ tests/test_tt_gdn_state_slices.c src/accel/tt/pn_tt_gdn_state_slices.c

# When the multi-turn checkpoint capture may copy (pn_tt_gdn_checkpoint_gate.h): also while a
# long prompt's prefill LEND has stopped the decode GDN residency. -DPN_TT_GDN_CKPT_GATE_RED fails.
tests/test_tt_gdn_ckpt_gate: tests/test_tt_gdn_ckpt_gate.c src/accel/tt/pn_tt_gdn_checkpoint_gate.h
	$(CC) $(CFLAGS) -o $@ tests/test_tt_gdn_ckpt_gate.c

# d1 `PN_TT_GDN_ROUND`: the knob and the gdn / gdnc state round bits, no card.
# Build with -DPN_TT_GDN_ROUND_RED to see it fail (CONV gets the bit).
tests/test_tt_gdn_round: tests/test_tt_gdn_round.c src/accel/tt/pn_tt_gdn_round.c \
	src/accel/tt/pn_tt_gdn_round.h src/accel/tt/pn_tt_gdn_conv_split.c \
	$(FOUNDRY)/tt/ft_tt_op_gdn.c $(FOUNDRY)/tt/ft_tt_op_gdn.h $(FOUNDRY)/tt/ft_tt_op_gdnc.h
	$(CC) $(CFLAGS) -I$(FOUNDRY)/tt -o $@ tests/test_tt_gdn_round.c src/accel/tt/pn_tt_gdn_round.c \
	  src/accel/tt/pn_tt_gdn_conv_split.c $(FOUNDRY)/tt/ft_tt_op_gdn.c -lm

tests/test_tt_name_list: tests/test_tt_name_list.c \
	src/accel/tt/pn_tt_name_list.c src/accel/tt/pn_tt_name_list.h
	$(CC) $(CFLAGS) -o $@ tests/test_tt_name_list.c \
	  src/accel/tt/pn_tt_name_list.c -lm

# The staging pipeline's release contract, off hardware: a released item is always built.
# Build it with -DPN_TT_STAGE_PIPELINE_RED to see it fail.
tests/test_tt_stage_pipeline: tests/test_tt_stage_pipeline.c \
	src/accel/tt/pn_tt_stage_pipeline.c src/accel/tt/pn_tt_stage_pipeline.h
	$(CC) $(CFLAGS) -o $@ tests/test_tt_stage_pipeline.c src/accel/tt/pn_tt_stage_pipeline.c

tests/test_tt_eltwise_split: tests/test_tt_eltwise_split.c \
	src/accel/tt/pn_tt_eltwise_split.c src/accel/tt/pn_tt_eltwise_split.h
	$(CC) $(CFLAGS) -o $@ tests/test_tt_eltwise_split.c \
	  src/accel/tt/pn_tt_eltwise_split.c -lm

# P3: the norm schedules and the residency extents they need, off hardware.
tests/test_tt_norm_schedule: tests/test_tt_norm_schedule.c \
	src/accel/tt/pn_tt_norm_schedule.c src/accel/tt/pn_tt_norm_schedule.h
	$(CC) $(CFLAGS) -o $@ tests/test_tt_norm_schedule.c src/accel/tt/pn_tt_norm_schedule.c

# P0: the persistent norm role's step map and forward cursor, off hardware.
tests/test_tt_norm_role: tests/test_tt_norm_role.c \
	src/accel/tt/pn_tt_norm_role_plan.c src/accel/tt/pn_tt_norm_role_plan.h
	$(CC) $(CFLAGS) -o $@ tests/test_tt_norm_role.c src/accel/tt/pn_tt_norm_role_plan.c

# P0: the role table's claims and mode-switch order, off hardware.
tests/test_tt_role_table: tests/test_tt_role_table.c \
	src/accel/tt/pn_tt_role_table.c src/accel/tt/pn_tt_role_table.h
	$(CC) $(CFLAGS) -o $@ tests/test_tt_role_table.c src/accel/tt/pn_tt_role_table.c

tests/test_tt_descriptor_census: tests/test_tt_descriptor_census.c \
	src/accel/tt/pn_tt_descriptor_census.c src/accel/tt/pn_tt_descriptor_census.h \
	src/accel/tt/pn_tt_name_list.c src/accel/tt/pn_tt_name_list.h
	$(CC) $(CFLAGS) -o $@ tests/test_tt_descriptor_census.c \
	  src/accel/tt/pn_tt_descriptor_census.c src/accel/tt/pn_tt_name_list.c -lm

# card timeline: the host mirror of the kernel's L1 layout (parsed from the foundry
# header), the ring decode, the join and its checks, the summary arithmetic and the negative
# control, with REDs that must fail. Pure: no card, no USE_TT.
tests/test_tt_timeline: tests/test_tt_timeline.c src/accel/tt/pn_tt_timeline_join.c \
	src/accel/tt/pn_tt_timeline_join.h src/accel/tt/pn_tt_timeline_report.c \
	src/accel/tt/pn_tt_timeline_report.h src/accel/tt/pn_tt_timeline_wire.h \
	$(FOUNDRY)/tt/kernels/resident_queue_protocol.h
	$(CC) $(CFLAGS) -DPN_TEST_FOUNDRY_DIR='"$(FOUNDRY)"' -o $@ tests/test_tt_timeline.c \
	  src/accel/tt/pn_tt_timeline_join.c src/accel/tt/pn_tt_timeline_report.c -lm

# card timeline, the device glue end to end against a fake card (USE_TT headers, stubs
# for what the glue calls outside itself; no card). Three arms: knob off, on, red.
tests/test_tt_timeline_e2e: tests/test_tt_timeline_e2e.c src/accel/tt/pn_tt_timeline.c \
	src/accel/tt/pn_tt_timeline.h src/accel/tt/pn_tt_timeline_join.c \
	src/accel/tt/pn_tt_timeline_report.c src/accel/tt/pn_tt_timeline_wire.h
	$(CC) $(CFLAGS) -DUSE_TT -DFT_TT_PHASE1B_NOC_ENABLED -I$(FOUNDRY)/tt -o $@ \
	  tests/test_tt_timeline_e2e.c src/accel/tt/pn_tt_timeline.c \
	  src/accel/tt/pn_tt_timeline_join.c src/accel/tt/pn_tt_timeline_report.c -lm

# IDLE CLOCK window: spanning waits, a family not running at the start, the clip.
tests/test_tt_idle_window: tests/test_tt_idle_window.c src/accel/tt/pn_tt_idle_window.c \
	src/accel/tt/pn_tt_idle_window.h
	$(CC) $(CFLAGS) -o $@ tests/test_tt_idle_window.c src/accel/tt/pn_tt_idle_window.c

# A per-tensor Bfp8/Bfp4 format map priced per DRAM bank for Qwen3.8: the
# modules alone, no card, no USE_TT. The catalog parser checks the 262,144 tier profile.
TT_TIER_CATALOG_SRC = src/local/catalog_manifest.c src/local/load_options.c \
	src/local/unit_place.c src/local/catalog_match.c src/serve/json_reader.c \
	src/serve/sampling_defaults.c src/serve/json_writer.c
tests/test_tt_q38_mixw_fit: tests/test_tt_q38_mixw_fit.c src/accel/tt/pn_tt_mixw_fit.c \
	src/accel/tt/pn_tt_mixw_fit.h src/models/qwen35moe_tt_mixw_census.c \
	src/models/qwen35moe_tt_mixw_census.h src/models/qwen35moe_tt_fit_plan.c \
	src/models/qwen35moe_tt_fit_plan.h $(TT_TIER_CATALOG_SRC) \
	tests/local/fixtures/catalog_q38_tier.json catalog/catalog.json
	$(CC) $(CFLAGS) -o $@ tests/test_tt_q38_mixw_fit.c src/accel/tt/pn_tt_mixw_fit.c \
	  src/models/qwen35moe_tt_mixw_census.c src/models/qwen35moe_tt_fit_plan.c \
	  $(TT_TIER_CATALOG_SRC) -lm

# The fit policy's bank rule (128 MiB a bank, verify slots and the checkpoint in): the trigger
# alone, no card, no USE_TT.
tests/test_tt_q38_fit_banks: tests/test_tt_q38_fit_banks.c src/models/qwen35moe_tt_fit_plan.c \
	src/models/qwen35moe_tt_fit_plan.h
	$(CC) $(CFLAGS) -o $@ tests/test_tt_q38_fit_banks.c src/models/qwen35moe_tt_fit_plan.c

# A column view of a resident weight reads its source's bytes in place (the MTP draft head).
tests/test_tt_weight_view: tests/test_tt_weight_view.c src/accel/tt/pn_tt_weight_view.c \
	src/accel/tt/pn_tt_weight_view.h src/accel/tt/pn_tt_column_runs.c
	$(CC) $(CFLAGS) -DUSE_TT -o $@ tests/test_tt_weight_view.c src/accel/tt/pn_tt_weight_view.c \
	src/accel/tt/pn_tt_column_runs.c -lm

# The fit policy's levers (GDNC copies, tall bands, unmirrored gated strips) for the bank rule.
tests/test_tt_q38_fit_levers: tests/test_tt_q38_fit_levers.c src/models/qwen35moe_tt_fit_plan.c \
	src/models/qwen35moe_tt_fit_plan.h $(TT_TIER_CATALOG_SRC) catalog/catalog.json
	$(CC) $(CFLAGS) -o $@ tests/test_tt_q38_fit_levers.c src/models/qwen35moe_tt_fit_plan.c \
	  $(TT_TIER_CATALOG_SRC) -lm

# The exact card gates' tables vs the host gates they replace, and the refusal that keeps a
# load on the host gates: no card, no USE_TT.
tests/test_tt_gate_tables: tests/test_tt_gate_tables.c $(FOUNDRY)/tt/kernels/ftgc_table.h $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_tt_gate_tables.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The alpha/beta readback's tile runs (rider (a)): no card, no USE_TT.
tests/test_tt_reader_runs: tests/test_tt_reader_runs.c src/accel/tt/pn_tt_reader_runs.h
	$(CC) $(CFLAGS) -o $@ tests/test_tt_reader_runs.c

tests/test_tt_dispatch_hoist: tests/test_tt_dispatch_hoist.c \
	src/accel/tt/pn_tt_dispatch_hoist.c src/accel/tt/pn_tt_dispatch_hoist.h \
	src/accel/tt/pn_tt_precondition.c src/accel/tt/pn_tt_precondition_verify.c \
	src/accel/tt/pn_tt_precondition.h
	$(CC) $(CFLAGS) -o $@ tests/test_tt_dispatch_hoist.c src/accel/tt/pn_tt_dispatch_hoist.c \
	  src/accel/tt/pn_tt_precondition.c src/accel/tt/pn_tt_precondition_verify.c

# S2 on-card completion: the AWAIT -> wait-sidecar rewrite of the puller's programs and the
# plan check that guards it, on hand-built cases and a synthesized Qwen3.8 decode token
# (replay + stream), with mutated plans and the `precondition_early` red refused. Pure.
tests/test_tt_precondition: tests/test_tt_precondition.c src/accel/tt/pn_tt_dispatch_hoist.c \
	src/accel/tt/pn_tt_dispatch_hoist.h src/accel/tt/pn_tt_precondition.c \
	src/accel/tt/pn_tt_precondition_verify.c src/accel/tt/pn_tt_precondition_dump.c \
	src/accel/tt/pn_tt_precondition.h
	$(CC) $(CFLAGS) -o $@ tests/test_tt_precondition.c src/accel/tt/pn_tt_dispatch_hoist.c \
	  src/accel/tt/pn_tt_precondition.c src/accel/tt/pn_tt_precondition_verify.c \
	  src/accel/tt/pn_tt_precondition_dump.c

# Self-contained differential parity test for the optimized token sampler:
# diffs a verbatim copy of the original sampler against the optimized one over
# thousands of random cases. No model/engine deps, so it links only libm.
tests/test_sampler_parity: tests/test_sampler_parity.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_sampler_parity.c -lm

# GPU-vs-CPU parity harness for the qwen35moe CUDA kernels. Always links the
# Foundry CUDA backend (dlopen, -ldl) so it builds + runs everywhere: on a
# host with no CUDA driver it self-gates on fc_available() and prints
# [SKIP] no CUDA. The actual GPU diffs run on a K80 host. The backend is
# pulled in directly (not via USE_CUDA) so the harness is self-contained.
tests/test_kernel_parity: tests/test_kernel_parity.c $(FOUNDRY)/cuda/fc_cuda.c $(FOUNDRY)/barswap/barswap.c $(ALL_HDR)
	$(CC) $(CFLAGS) -DUSE_CUDA -o $@ tests/test_kernel_parity.c \
		$(FOUNDRY)/cuda/fc_cuda.c $(FOUNDRY)/barswap/barswap.c -lm -ldl $(LDFLAGS)

# GATING smoke test for the 2-die barswap context swap (Task 1). Proves two
# live CUDA contexts (one per K80 die, both ordinal 0) coexist and survive
# bs_acquire/release multiplexing through the single MMIO slot. Self-gates on
# fc_driver_load(): on a host with no CUDA driver it prints [SKIP] no CUDA.
# Linked like test_kernel_parity (fc_cuda.c + barswap.c, dlopen -ldl). The
# operator runs this FIRST — it gates the 2-die layer-split forward.
tests/test_2die_swap: tests/test_2die_swap.c $(FOUNDRY)/cuda/fc_cuda.c $(FOUNDRY)/barswap/barswap.c $(ALL_HDR)
	$(CC) $(CFLAGS) -DUSE_CUDA -o $@ tests/test_2die_swap.c \
		$(FOUNDRY)/cuda/fc_cuda.c $(FOUNDRY)/barswap/barswap.c -lm -ldl $(LDFLAGS)

# Regression guard for the GLOBAL stream-capture bug (task #28). Captures a
# graph on one die while a second thread allocates/syncs on another, and fails
# if either side is disturbed — which is what CU_STREAM_CAPTURE_MODE_GLOBAL did
# process-wide, showing up as unexplained 900/901 in the production log. Needs
# two visible devices; self-gates to [SKIP] otherwise. Run it on idle dies,
# e.g. CUDA_VISIBLE_DEVICES=2,3 tests/test_graph_capture_concurrency.
# Linked like test_kernel_parity (fc_cuda.c + barswap.c, dlopen -ldl).
tests/test_graph_capture_concurrency: tests/test_graph_capture_concurrency.c $(FOUNDRY)/cuda/fc_cuda.c $(FOUNDRY)/barswap/barswap.c $(ALL_HDR)
	$(CC) $(CFLAGS) -DUSE_CUDA -o $@ tests/test_graph_capture_concurrency.c \
		$(FOUNDRY)/cuda/fc_cuda.c $(FOUNDRY)/barswap/barswap.c -lm -ldl -lpthread $(LDFLAGS)

# CPU-reference golden-vector generator for the qwen35moe GPU kernels (no model).
# Builds the generator, then runs it to (re)produce tests/golden/*.bin.
tests/gen_golden_qwen35: tests/gen_golden_qwen35.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/gen_golden_qwen35.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

.PHONY: golden
golden: tests/gen_golden_qwen35
	./tests/gen_golden_qwen35

# ACE-Step prompt strings + FSQ code maps (self-contained).
tests/test_acestep_prompt: tests/test_acestep_prompt.c src/models/acestep_prompt.c src/models/acestep_fsq.c \
		src/models/acestep_prompt.h src/models/acestep_fsq.h
	$(CC) $(CFLAGS) -o $@ tests/test_acestep_prompt.c src/models/acestep_prompt.c src/models/acestep_fsq.c -lm

# The ACE-Step DiT on a tiny synthetic GGUF vs a double-precision reference (red proof: tests/host/acestep_dit_red.sh)
ACESTEP_DIT_SRC = src/models/acestep_dit.c src/models/acestep_dit_load.c src/models/acestep_wload.c
# The GGUF side the ACE-Step tests link (gguf_ingot.c sizes tensor types through gguf_dequant.c)
ACESTEP_GGUF_SRC = src/formats/gguf.c src/core/pn_log.c src/formats/gguf_ingot.c src/formats/gguf_dequant.c $(TILED_SRC) \
	$(HOST_ADMIT_SRC) src/formats/gguf_kv_write.c $(FOUNDRY)/tt/convert/ft_gguf_write.c $(FOUNDRY)/safetensors/safetensors.c
tests/test_acestep_dit: tests/test_acestep_dit.c tests/acestep_dit_ref.inc tests/acestep_ref_ops.inc $(ACESTEP_DIT_SRC) $(DIFFUSION_LIB) $(INGOT_LIB) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_acestep_dit.c $(ACESTEP_DIT_SRC) $(ACESTEP_GGUF_SRC) \
		$(DIFFUSION_LIB) $(INGOT_LIB) -lm $(LDFLAGS) $(LDFLAGS_BLAS)

# The ACE-Step condition encoder on a tiny synthetic GGUF vs a double-precision reference
# (red proof: tests/host/acestep_cond_red.sh)
tests/test_acestep_cond: tests/test_acestep_cond.c tests/acestep_ref_ops.inc src/models/acestep_cond.c src/models/acestep_detok.c src/models/acestep_modes.c \
		src/models/acestep_wload.c $(DIFFUSION_LIB) $(INGOT_LIB) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_acestep_cond.c src/models/acestep_cond.c src/models/acestep_detok.c src/models/acestep_fsq.c \
		src/models/acestep_modes.c \
		src/models/acestep_wload.c $(ACESTEP_GGUF_SRC) $(DIFFUSION_LIB) $(INGOT_LIB) -lm $(LDFLAGS) $(LDFLAGS_BLAS)

# The ACE-Step text encoder on a tiny BF16 qwen3 GGUF vs a double-precision causal reference
# (red proof: tests/host/acestep_te_red.sh)
tests/test_acestep_te: tests/test_acestep_te.c tests/acestep_ref_ops.inc src/models/acestep_te.c src/models/acestep_wload.c \
		$(PN_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_acestep_te.c $(PN_SRC) $(FOUNDRY_SRC) \
		$(FOUNDRY)/tt/convert/ft_gguf_write.c -lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# ACE-Step stage dumps for the reference comparison: one acestep.cpp request JSON through the C oracle.
ACESTEP_SRC = $(wildcard src/models/acestep*.c)
build/acestep_stage_run: tests/acestep_stage_run.c $(ACESTEP_SRC) $(PN_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	@mkdir -p build
	$(CC) $(ORACLE_LINK_CFLAGS) -fno-fast-math -ffp-contract=off -o $@ tests/acestep_stage_run.c src/serve/json_reader.c src/serve/json_writer.c \
		$(PN_SRC) $(FOUNDRY_SRC) -lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Where the ACE-Step LM's decode step goes on a CUDA die (the head, a layer's matvecs for one row and two).
build/acestep_lm_bench: tests/acestep_lm_bench.c $(ACESTEP_SRC) $(PN_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	@mkdir -p build
	$(CC) $(CFLAGS) -o $@ tests/acestep_lm_bench.c $(PN_SRC) $(FOUNDRY_SRC) -lm $(LDFLAGS) $(LDFLAGS_BLAS) \
		$(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The LM's codes-phase draw on the host (pn_ace_lm_sample over 64,001 rows): ms per draw, peaked to flat logits.
build/acestep_sample_bench: tests/acestep_sample_bench.c $(ACESTEP_SRC) $(PN_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	@mkdir -p build
	$(CC) $(CFLAGS) -o $@ tests/acestep_sample_bench.c $(PN_SRC) $(FOUNDRY_SRC) -lm $(LDFLAGS) $(LDFLAGS_BLAS) \
		$(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The ACE-Step turbo sampler loop on toy velocity fields (red proof: tests/host/acestep_sample_red.sh)
tests/test_acestep_sample: tests/test_acestep_sample.c src/models/acestep_sample.c src/models/acestep_dcw.c \
		src/models/acestep_dit.c $(DIFFUSION_LIB) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_acestep_sample.c src/models/acestep_sample.c src/models/acestep_dcw.c \
		src/models/acestep_dit.c $(DIFFUSION_LIB) -lm $(LDFLAGS) $(LDFLAGS_BLAS)

# ACE-Step DCW sampler correction (self-contained).
tests/test_acestep_dcw: tests/test_acestep_dcw.c src/models/acestep_dcw.c src/models/acestep_dcw.h
	$(CC) $(CFLAGS) -o $@ tests/test_acestep_dcw.c src/models/acestep_dcw.c -lm

# Converter CLI (pantheon-convert: the old name, a symlink). `moltra-convert qwen3-asr` is the
# Qwen3-ASR HF -> GGUF converter (src/convert/qwen3asr_*.c); `moltra-convert rife` the RIFE 4.25
# torch checkpoint -> GGUF converter (src/convert/rife_convert.c); `moltra-convert acestep` the ACE-Step 1.5
# one (src/convert/acestep_convert*.c: DiT, LM, text encoder, VAE). -fno-fast-math -ffp-contract=off: the
# VAE weight-norm fold must round the same on every machine.
# Narration converters: torch .pt reader, GGUF writer, JSON reader, sha256.
TTS_CONVERT_SRC = cli/convert_tts.c src/convert/kokoro_convert.c src/convert/torch_zip.c \
	src/convert/torch_pickle.c src/formats/gguf_kv_write.c src/serve/json_reader.c \
	src/serve/json_writer.c $(FOUNDRY)/tt/convert/ft_gguf_write.c $(FOUNDRY)/tt/convert/ft_sha256.c
RIFE_CONVERT_OWN = src/convert/rife_convert.c src/models/rife_arch.c src/formats/gguf_stream_write.c \
	src/formats/gguf.c src/formats/gguf_dequant.c $(TILED_SRC) $(HOST_ADMIT_SRC) src/core/pn_log.c
RIFE_CONVERT_SRC = $(RIFE_CONVERT_OWN) src/formats/gguf_kv_write.c $(FOUNDRY)/pth/pth.c \
	$(FOUNDRY)/safetensors/safetensors.c $(FOUNDRY)/tt/convert/ft_sha256.c $(FOUNDRY)/tt/convert/ft_gguf_write.c
QWEN3ASR_CONVERT_SRC = $(wildcard src/convert/qwen3asr_*.c) src/convert/hf_bpe_tokenizer.c src/formats/gguf_stream_write.c \
	src/formats/gguf_kv_write.c src/formats/gguf.c src/formats/gguf_dequant.c src/core/pn_log.c $(TILED_SRC) \
	$(HOST_ADMIT_SRC) src/serve/json_reader.c src/serve/json_writer.c \
	$(FOUNDRY)/safetensors/safetensors.c $(FOUNDRY)/tt/convert/ft_sha256.c $(FOUNDRY)/tt/convert/ft_gguf_write.c
ACESTEP_CONVERT_SRC = $(wildcard src/convert/acestep_convert*.c)
# NemotronLabs VoiceChat HF checkpoint -> the `ref` GGUF (moltra-convert voicechat; src/convert/voicechat_convert*.c)
VOICECHAT_CONVERT_SRC = $(wildcard src/convert/voicechat_convert*.c) src/formats/gguf_stream_write.c \
	src/formats/gguf_kv_write.c src/formats/gguf.c src/formats/gguf_dequant.c src/core/pn_log.c $(TILED_SRC) \
	$(HOST_ADMIT_SRC) src/serve/json_reader.c src/serve/json_writer.c \
	$(FOUNDRY)/safetensors/safetensors.c $(FOUNDRY)/tt/convert/ft_sha256.c $(FOUNDRY)/tt/convert/ft_gguf_write.c
# Qwen3-TTS HF -> GGUF converter (src/convert/qwen3tts_*.c): reuses the ASR converter's name map, sha256 and BPE writer.
QWEN3TTS_CONVERT_SRC = $(wildcard src/convert/qwen3tts_*.c) $(QWEN3ASR_CONVERT_SRC)
# Z-Image HF checkpoint -> BF16 GGUF (moltra-convert z-image)
ZIMAGE_CONVERT_SRC = $(wildcard src/convert/zimage_convert*.c) src/formats/gguf_stream_write.c \
	src/formats/gguf_kv_write.c src/formats/gguf_encode.c src/formats/gguf.c src/formats/gguf_dequant.c src/core/pn_log.c \
	$(TILED_SRC) $(HOST_ADMIT_SRC) src/serve/json_reader.c src/serve/json_writer.c \
	$(FOUNDRY)/tt/convert/ft_sha256.c $(FOUNDRY)/tt/convert/ft_gguf_write.c
CONVERT_CLI_SRC = $(sort $(FOUNDRY)/pth/pth.c $(FOUNDRY)/safetensors/safetensors.c $(TTS_CONVERT_SRC) $(QWEN3ASR_CONVERT_SRC) $(wildcard src/convert/qwen3tts_*.c) \
	$(RIFE_CONVERT_OWN) $(ACESTEP_CONVERT_SRC) $(wildcard src/convert/voicechat_convert*.c) \
	$(ZIMAGE_CONVERT_SRC))
moltra-convert: cli/convert.c $(CONVERT_CLI_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -fno-fast-math -ffp-contract=off -o $@ cli/convert.c $(CONVERT_CLI_SRC) -lm
	@rm -f pantheon-convert
	@ln -s moltra-convert pantheon-convert

# The shared HF byte-BPE tokenizer -> GGUF keys unit.
tests/test_hf_bpe_tokenizer: tests/test_hf_bpe_tokenizer.c $(QWEN3ASR_CONVERT_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_hf_bpe_tokenizer.c $(QWEN3ASR_CONVERT_SRC) -lm

# Qwen3-ASR output parse + repetition fix (self-contained).
tests/test_qwen3_asr_parse: tests/test_qwen3_asr_parse.c src/models/qwen3_asr_parse.c src/models/qwen3_asr_parse.h
	$(CC) $(CFLAGS) -o $@ tests/test_qwen3_asr_parse.c src/models/qwen3_asr_parse.c

# The Qwen3-TTS converter on a tiny synthetic checkpoint the test writes under build/
tests/test_qwen3tts_convert: tests/test_qwen3tts_convert.c $(QWEN3TTS_CONVERT_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen3tts_convert.c $(QWEN3TTS_CONVERT_SRC) -lm

# The VoiceChat converter on a synthetic 2-layer checkpoint the test writes under build/
# (red proof: tests/voicechat_convert_mutants.sh)
tests/test_voicechat_convert: tests/test_voicechat_convert.c tests/voicechat_convert_fixture.inc $(VOICECHAT_CONVERT_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_voicechat_convert.c $(VOICECHAT_CONVERT_SRC) -lm

# The Qwen3-ASR converter on a tiny synthetic checkpoint the test writes under build/
tests/test_qwen3asr_convert: tests/test_qwen3asr_convert.c $(QWEN3ASR_CONVERT_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen3asr_convert.c $(QWEN3ASR_CONVERT_SRC) -lm

# The ACE-Step converter on a tiny synthetic checkpoint the test writes under build/
# (red proof: tests/host/acestep_convert_red.sh)
tests/test_acestep_convert: tests/test_acestep_convert.c tests/acestep_convert_fixtures.inc \
		tests/acestep_convert_checks.inc $(FOUNDRY)/pth/pth.c $(QWEN3ASR_CONVERT_SRC) $(ACESTEP_CONVERT_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -fno-fast-math -ffp-contract=off -o $@ tests/test_acestep_convert.c $(FOUNDRY)/pth/pth.c \
		$(QWEN3ASR_CONVERT_SRC) $(ACESTEP_CONVERT_SRC) -lm

# pn_interp_frames and `moltra interpolate` through libmoltra on a synthetic RIFE GGUF. Red-proof:
# tests/rife_interp_mutants.sh (RIFE_INTERP_MUT = a mutated copy of one rife_*.c, linked ahead of libmoltra.a).
RIFE_INTERP_MUT ?=
RIFE_INTERP_MUT_O = $(if $(RIFE_INTERP_MUT),build/scratch/rife_interp_mut.o)
tests/test_rife_interp: tests/test_rife_interp.c libmoltra.a $(FOUNDRY)/tt/convert/ft_gguf_write.c $(RIFE_INTERP_MUT)
	$(if $(RIFE_INTERP_MUT),$(CC) $(RIFE_CFLAGS) -c $(RIFE_INTERP_MUT) -o $(RIFE_INTERP_MUT_O))
	$(CC) $(CFLAGS) -o $@ tests/test_rife_interp.c $(RIFE_INTERP_MUT_O) $(FOUNDRY)/tt/convert/ft_gguf_write.c libmoltra.a \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Seconds per in-between through pn_interp_frames on a converted model (R-G3): build/rife_bench --help
build/rife_bench: tests/rife_bench.c libmoltra.a
	@mkdir -p build
	$(CC) $(CFLAGS) -o $@ tests/rife_bench.c libmoltra.a -lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Gate R-G1c: pn_interp_frames vs the CPU oracle's frames, PSNR per case: build/rife_g1c (usage in the file).
# G1C_SRC / G1C_BIN: tests/rife_g1c_mutants.sh builds mutated copies elsewhere.
G1C_SRC ?= tests/rife_g1c.c
G1C_BIN ?= build/rife_g1c
$(G1C_BIN): $(G1C_SRC) libmoltra.a
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -o $@ $(G1C_SRC) libmoltra.a -lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The RIFE converter on synthetic torch checkpoints the test writes under build/scratch/
tests/test_rife_convert: tests/test_rife_convert.c $(RIFE_CONVERT_SRC) src/models/rife_load.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_rife_convert.c $(RIFE_CONVERT_SRC) src/models/rife_load.c -lm

pantheon-convert: moltra-convert

# RIFE ops: the C reference is built without fast-math or FMA contraction (products rounded before
# their adds), so GPU kernels can be checked against it bit for bit. Red-proof: tests/rife_ops_mutants.sh.
RIFE_CFLAGS = $(filter-out -ffast-math -Ofast,$(CFLAGS)) -fno-fast-math -ffp-contract=off
# The blend's sigmoid is foundry's (cuda_kernels/rife_math.h), so every backend gets its bits.
RIFE_OPS_SRC = src/models/rife_ops_cpu.c src/models/rife.c src/models/rife_arch.c
RIFE_OPS_HDR = src/models/rife.h src/models/rife_ops_cpu_internal.h $(FOUNDRY)/cuda_kernels/rife_math.h \
	$(FOUNDRY)/cuda_kernels/encoder_math.h
tests/test_rife_ops: tests/test_rife_ops.c $(RIFE_OPS_SRC) $(RIFE_OPS_HDR)
	$(CC) $(RIFE_CFLAGS) -o $@ tests/test_rife_ops.c $(RIFE_OPS_SRC) -lm
tests/test_rife_net: tests/test_rife_net.c $(RIFE_OPS_SRC) $(RIFE_OPS_HDR) src/models/rife_arch.h
	$(CC) $(RIFE_CFLAGS) -o $@ tests/test_rife_net.c $(RIFE_OPS_SRC) -lm
# The CUDA op table against the reference on ONE K80 die (USE_CUDA=1; not in `test`). RIFE_CUDA_SRC is
# overridden by the red proof, tests/rife_ops_cuda_mutants.sh.
RIFE_CUDA_SRC ?= src/models/rife_ops_cuda.c
tests/test_rife_ops_cuda: tests/test_rife_ops_cuda.c $(RIFE_OPS_SRC) $(RIFE_CUDA_SRC) $(RIFE_OPS_HDR) \
		src/models/rife_ops_cuda.h $(PN_PTX_HEADER)
	$(CC) $(RIFE_CFLAGS) -o $@ tests/test_rife_ops_cuda.c $(RIFE_OPS_SRC) $(RIFE_CUDA_SRC) $(CUDA_SRC) -lm \
		$(LDFLAGS_CUDA)
# The BLAS backend against the reference (always built with BLAS: Accelerate on macOS, OpenBLAS elsewhere).
ifeq ($(shell uname -s),Darwin)
  RIFE_BLAS = -DUSE_BLAS -DACCELERATE_NEW_LAPACK -framework Accelerate
else
  RIFE_BLAS = -DUSE_BLAS -lopenblas
endif
RIFE_HOST_SRC = src/models/rife_ops_blas.c src/models/rife_ops_neon.c
tests/test_rife_ops_blas: tests/test_rife_ops_blas.c $(RIFE_OPS_SRC) $(RIFE_HOST_SRC) src/models/rife.h \
		src/models/rife_ops_cpu_internal.h src/models/rife_ops_neon.h
	$(CC) $(RIFE_CFLAGS) -o $@ tests/test_rife_ops_blas.c $(RIFE_OPS_SRC) $(RIFE_HOST_SRC) -lm $(RIFE_BLAS)
tests/bench_rife_ops: tests/bench_rife_ops.c $(RIFE_OPS_SRC) $(RIFE_HOST_SRC) src/models/rife.h src/models/rife_ops_neon.h
	$(CC) $(RIFE_CFLAGS) -o $@ tests/bench_rife_ops.c $(RIFE_OPS_SRC) $(RIFE_HOST_SRC) -lm $(RIFE_BLAS)

# Clean. Test/bench/debug binaries go by pattern (sources are .c/.h), the same rule as
# .gitignore, so a new test cannot be missed.
clean:
	rm -f moltra pantheon moltra-convert pantheon-convert libmoltra.a libpantheon.a $(PN_ALL_BINS)
	find tests -maxdepth 1 -type f \( -name 'test_*' -o -name 'bench_*' -o -name 'gen_golden_*' \) ! -name '*.c' ! -name '*.h' ! -name '*.py' -delete
	rm -rf *.dSYM tests/*.dSYM
	rm -f *.o src/core/*.o src/formats/*.o src/models/*.o src/memory/*.o src/accel/*.o
	rm -rf $(LIB_OBJDIR)
	rm -rf $(INGOT_OBJDIR)
	rm -rf build/ptx

# ============================================================
# Pantheon Local tests (tests/test_local_*.c, tests/test_sampling_defaults.c).
# LOCAL_TESTS_FULL link the whole serve (they fork a `pantheon local` child);
# the rest link only the module under test.
# ============================================================
# LOCAL_TESTS_FULL is defined above the test: rule.

$(filter-out $(LOCAL_KEYED_TESTS),$(LOCAL_TESTS_FULL)): tests/%: tests/%.c tests/local_test_support.h $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ $< $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The keyed tests (defined above) compile with -DPN_LOCAL_TEST_CATALOG_KEY (target-specific CFLAGS), which
# three of the serve's units read: those are compiled from source for them, the rest link the shared objects.
LOCAL_KEYED_OBJ = $(patsubst %,$(LIB_OBJDIR)/%.o,$(LOCAL_KEYED_SRC))
$(filter-out tests/test_local_desktop_load,$(LOCAL_KEYED_TESTS)): tests/%: tests/%.c tests/local_test_support.h $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ $< $(PN_OBJ) $(filter-out $(LOCAL_KEYED_OBJ),$(SERVE_OBJ)) $(LOCAL_KEYED_SRC) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/test_sampling_defaults: tests/test_sampling_defaults.c src/serve/sampling_defaults.c src/serve/json_reader.c src/serve/json_writer.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_sampling_defaults.c src/serve/sampling_defaults.c \
		src/serve/json_reader.c src/serve/json_writer.c -lm $(LDFLAGS)

tests/test_local_unit_place: tests/test_local_unit_place.c src/local/unit_place.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_local_unit_place.c src/local/unit_place.c -lm $(LDFLAGS)

tests/test_local_pick_port: tests/test_local_pick_port.c tests/local_test_support.h
	$(CC) $(CFLAGS) -o $@ tests/test_local_pick_port.c $(LDFLAGS)

tests/test_local_mdns_packet: tests/test_local_mdns_packet.c src/local/mdns_packet.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_local_mdns_packet.c src/local/mdns_packet.c -lm $(LDFLAGS)

tests/test_local_minisign: tests/test_local_minisign.c src/local/minisign_verify.c src/local/sha256.c src/serve/base64.c $(MONOCYPHER_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_local_minisign.c src/local/minisign_verify.c \
		src/local/sha256.c src/serve/base64.c $(MONOCYPHER_SRC) -lm $(LDFLAGS)

LOCAL_CATALOG_TEST_SRC = src/local/catalog.c src/local/catalog_manifest.c src/local/catalog_match.c src/local/load_options.c \
	src/local/unit_place.c src/local/minisign_verify.c src/local/curl_runner.c \
	src/local/local_file_io.c src/serve/sampling_defaults.c src/serve/base64.c \
	src/serve/json_reader.c src/serve/json_writer.c $(MONOCYPHER_SRC)
tests/test_local_catalog: tests/test_local_catalog.c $(LOCAL_CATALOG_TEST_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_local_catalog.c $(LOCAL_CATALOG_TEST_SRC) -lm $(LDFLAGS)
# `moltra local check-catalog` without the engine, for tools/local/sign_catalog.sh and publish_catalog.sh.
.PHONY: catalog-check
catalog-check: build/tools/catalog_check
build/tools/catalog_check: tools/local/catalog_check.c $(LOCAL_CATALOG_TEST_SRC) $(ALL_HDR)
	@mkdir -p build/tools
	$(CC) $(CFLAGS) -o $@ tools/local/catalog_check.c $(LOCAL_CATALOG_TEST_SRC) -lm $(LDFLAGS)
# The same, also trusting the TEST ONLY key, for tests/local/test_publish_catalog.sh.
build/tests/catalog_check_test: tools/local/catalog_check.c $(LOCAL_CATALOG_TEST_SRC) $(ALL_HDR)
	@mkdir -p build/tests
	$(CC) $(CFLAGS) -DPN_LOCAL_TEST_CATALOG_KEY -o $@ tools/local/catalog_check.c $(LOCAL_CATALOG_TEST_SRC) -lm $(LDFLAGS)

LOCAL_DOWNLOAD_TEST_SRC = src/local/downloader.c src/local/install_worker.c src/local/model_store.c \
	src/local/curl_runner.c src/local/sha256.c src/local/catalog_manifest.c src/local/unit_place.c \
	src/local/ingot_fetch.c src/local/tswarm_runner.c src/serve/sampling_defaults.c src/serve/json_reader.c \
	src/serve/json_writer.c $(FOUNDRY)/safetensors/safetensors.c $(INGOT_LIB)
tests/test_local_download: tests/test_local_download.c tests/local_fixture_httpd.h $(LOCAL_DOWNLOAD_TEST_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_local_download.c $(LOCAL_DOWNLOAD_TEST_SRC) -lm $(LDFLAGS)

# .ingot catalog downloads decoded while they arrive (bounded memory,
# resume after a cut, corrupt / delta base refusals).
tests/test_local_ingot: tests/test_local_ingot.c tests/local_fixture_httpd.h $(LOCAL_DOWNLOAD_TEST_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_local_ingot.c $(LOCAL_DOWNLOAD_TEST_SRC) -lm $(LDFLAGS)
# P2P downloads and the seeder against tests/local/fake_tswarm.sh.
tests/test_local_p2p_unit: tests/test_local_p2p_unit.c tests/local_fixture_httpd.h src/local/tswarm_seeder.c \
	$(LOCAL_DOWNLOAD_TEST_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_local_p2p_unit.c src/local/tswarm_seeder.c $(LOCAL_DOWNLOAD_TEST_SRC) -lm $(LDFLAGS)
# One kept .ingot install on the box (tests/host/qwen4exp_catalog_k80.sh MODE=keep); not in `test`.
tests/local_keep_fetch: tests/local_keep_fetch.c $(LOCAL_DOWNLOAD_TEST_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/local_keep_fetch.c $(LOCAL_DOWNLOAD_TEST_SRC) -lm $(LDFLAGS)

# H2m: store listing + uninstall by catalog id.
tests/test_local_store_cleanup: tests/test_local_store_cleanup.c src/local/model_store_cleanup.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_local_store_cleanup.c src/local/model_store_cleanup.c -lm $(LDFLAGS)

# Static file server standing in for Hugging Face in the on-hardware scripts.
build/fixture_httpd: tests/local/fixture_httpd.c tests/local_fixture_httpd.h
	@mkdir -p build
	$(CC) -O2 -Wall -Wextra -std=c11 $(if $(filter Darwin,$(shell uname -s)),,-D_GNU_SOURCE) -o $@ tests/local/fixture_httpd.c

# L3: load options (grid, fit, refusals, the catalog's memory model vs measured peaks).
LOCAL_OPTIONS_TEST_SRC = src/local/load_options.c src/local/unit_place.c src/local/catalog_manifest.c \
	src/local/catalog_match.c src/local/local_file_io.c src/serve/sampling_defaults.c \
	src/serve/json_reader.c src/serve/json_writer.c src/core/mem/pn_ladder.c
tests/test_local_load_options: tests/test_local_load_options.c $(LOCAL_OPTIONS_TEST_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_local_load_options.c $(LOCAL_OPTIONS_TEST_SRC) -lm $(LDFLAGS)

# Request bodies: chunked decoding, the body cap, read timeouts (socketpair, threads only).
tests/test_http_chunked: tests/test_http_chunked.c src/serve/http_server.c src/serve/http_body.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_http_chunked.c src/serve/http_server.c src/serve/http_body.c $(LDFLAGS)

# L4: one served name on several replicas (session routing; hand-built registry).
tests/test_replica_route: tests/test_replica_route.c src/serve/model_replica_route.c src/serve/replica_affinity.c src/serve/replica_pin.c src/serve/http_server.c src/serve/http_body.c src/serve/json_reader.c src/serve/json_writer.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_replica_route.c src/serve/model_replica_route.c \
		src/serve/replica_affinity.c src/serve/replica_pin.c src/serve/http_server.c src/serve/http_body.c \
		src/serve/json_reader.c src/serve/json_writer.c -lm $(LDFLAGS)

tests/test_local_loaded_set: tests/test_local_loaded_set.c src/local/loaded_set.c src/local/local_file_io.c src/serve/json_reader.c src/serve/json_writer.c $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_local_loaded_set.c src/local/loaded_set.c \
		src/local/local_file_io.c src/serve/json_reader.c src/serve/json_writer.c -lm $(LDFLAGS)

# People registry: people.json and the admin tree.
LOCAL_PEOPLE_TEST_SRC = src/local/people_store.c src/local/local_file_io.c src/local/local_random.c \
	src/local/sha256.c src/serve/json_reader.c src/serve/json_writer.c
tests/test_local_people_store: tests/test_local_people_store.c $(LOCAL_PEOPLE_TEST_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_local_people_store.c $(LOCAL_PEOPLE_TEST_SRC) -lm $(LDFLAGS)

# People registry: keys.json v2 and the v1 migration.
LOCAL_KEYS_TEST_SRC = $(LOCAL_PEOPLE_TEST_SRC) src/local/key_store.c src/local/key_migration.c
tests/test_local_key_migration: tests/test_local_key_migration.c $(LOCAL_KEYS_TEST_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_local_key_migration.c $(LOCAL_KEYS_TEST_SRC) -lm $(LDFLAGS)

# People registry: route classes x callers through the real auth hook.
LOCAL_AUTH_TEST_SRC = $(LOCAL_KEYS_TEST_SRC) src/local/local_auth.c src/local/local_caller.c \
	src/local/rate_limit.c src/serve/http_server.c src/serve/http_body.c
tests/test_local_route_classes: tests/test_local_route_classes.c $(LOCAL_AUTH_TEST_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_local_route_classes.c $(LOCAL_AUTH_TEST_SRC) -lm $(LDFLAGS)

# People registry: sessions.json and the registry rules (no sockets).
LOCAL_REGISTRY_TEST_SRC = src/local/session_registry.c src/local/local_file_io.c \
	src/serve/json_reader.c src/serve/json_writer.c $(MONOCYPHER_SRC)
tests/test_local_session_registry: tests/test_local_session_registry.c $(LOCAL_REGISTRY_TEST_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_local_session_registry.c $(LOCAL_REGISTRY_TEST_SRC) -lm $(LDFLAGS)

# People registry: the hub's held waits over socketpairs.
LOCAL_HUB_TEST_SRC = $(LOCAL_REGISTRY_TEST_SRC) src/local/hosts_hub.c src/local/hub_relays.c \
	src/local/used_nonces.c src/local/local_random.c src/local/sha256.c src/serve/http_server.c src/serve/http_body.c
tests/test_local_hosts_hub: tests/test_local_hosts_hub.c $(LOCAL_HUB_TEST_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_local_hosts_hub.c $(LOCAL_HUB_TEST_SRC) -lm $(LDFLAGS)

# People registry: relay pairs in the hub over socketpairs.
tests/test_local_hub_relays: tests/test_local_hub_relays.c $(LOCAL_HUB_TEST_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_local_hub_relays.c $(LOCAL_HUB_TEST_SRC) -lm $(LDFLAGS)

# People registry: HMAC-SHA256 and attach tickets.
LOCAL_TICKET_TEST_SRC = src/local/attach_ticket.c src/local/sha256.c src/local/local_random.c \
	src/serve/json_reader.c src/serve/json_writer.c $(MONOCYPHER_SRC)
tests/test_local_attach_ticket: tests/test_local_attach_ticket.c $(LOCAL_TICKET_TEST_SRC) \
	tests/local_fixture_replay.h $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_local_attach_ticket.c $(LOCAL_TICKET_TEST_SRC) -lm $(LDFLAGS)

# People registry: the contract fixtures are replayed against a forked box.
tests/test_local_pairing_devices tests/test_local_people_routes tests/test_local_host_routes \
	tests/test_local_session_routes tests/test_local_relay_routes: tests/local_fixture_replay.h tests/local_people_test_support.h \
	tests/local_host_wait_support.h

# The Mac end-to-end flow trusts the TEST ONLY catalog key (this binary only).
tests/test_local_flow: CFLAGS += -DPN_LOCAL_TEST_CATALOG_KEY
tests/test_local_unit_types: CFLAGS += -DPN_LOCAL_TEST_CATALOG_KEY
tests/test_local_p2p: CFLAGS += -DPN_LOCAL_TEST_CATALOG_KEY

# Regenerate src/core/bpe_unicode_classes.h (UCD=path to UnicodeData.txt, UCD_VERSION=16.0.0)
tools/gen_bpe_unicode_classes: tools/gen_bpe_unicode_classes.c
	$(CC) -std=c11 -O2 -Wall -Wextra -o $@ tools/gen_bpe_unicode_classes.c

# Audio + text core tests: plain C, no engine, no model.
TTS_CORE_TESTS = tests/test_audio_fft tests/test_audio_stft tests/test_audio_mel \
	tests/test_audio_log_mel \
	tests/test_audio_encode tests/test_audio_mp3 tests/test_audio_post tests/test_text_norm \
	tests/test_text_sentences tests/test_vocoder_ops tests/test_tts_driver tests/test_tts_sessions
$(TTS_CORE_TESTS): tests/%: tests/%.c $(TTS_SRC) $(TTS_HDR)
	$(CC) $(CFLAGS) $(if $(FLAC_RED),-DPN_FLAC_RED=$(FLAC_RED)) -o $@ $< $(TTS_SRC) -lm $(LDFLAGS_BLAS)

# The ACE-Step Oobleck VAE decoder on a tiny synthetic GGUF vs a double-precision reference
# (red proof: tests/host/acestep_vae_red.sh)
tests/test_acestep_vae: tests/test_acestep_vae.c tests/acestep_vae_ref.inc src/models/acestep_vae.c src/models/acestep_vae.h \
		src/models/acestep_audio.c src/models/acestep_wload.c $(TTS_SRC) $(TTS_HDR) $(INGOT_LIB) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_acestep_vae.c src/models/acestep_vae.c src/models/acestep_audio.c src/models/acestep_wload.c \
		$(ACESTEP_GGUF_SRC) $(TTS_SRC) $(INGOT_LIB) -lm $(LDFLAGS) $(LDFLAGS_BLAS)

# Qwen3-TTS sampling chain (penalty, masks, temperature, top-k / top-p, seeded draw).
tests/test_qwen3tts_sample: tests/test_qwen3tts_sample.c src/models/qwen3tts_sample.c src/models/qwen3tts_sample.h src/core/sampling_modifiers.c
	$(CC) $(CFLAGS) -o $@ tests/test_qwen3tts_sample.c src/models/qwen3tts_sample.c src/core/sampling_modifiers.c -lm

# Qwen3-TTS end to end on a tiny random checkpoint (convert, pn_load, generate, decode): run under the guard.
tests/test_qwen3tts_model: tests/test_qwen3tts_model.c $(PN_SRC) $(FOUNDRY_SRC) $(QWEN3TTS_CONVERT_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen3tts_model.c \
		$(filter-out %.a,$(sort $(PN_SRC) $(FOUNDRY_SRC) $(QWEN3TTS_CONVERT_SRC))) $(filter %.a,$(PN_SRC)) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Qwen3-TTS G1a tool: generate the reference job's lines, write WAVs, compare with the reference WAVs.
tests/qwen3tts_ref_check: tests/qwen3tts_ref_check.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/qwen3tts_ref_check.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Qwen3-TTS G1a vs the reference dump (codes, logits): codec on its codes, free greedy, teacher forced.
tests/qwen3tts_codes_check: tests/qwen3tts_codes_check.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/qwen3tts_codes_check.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Qwen3-TTS greedy margins per frame (G1a debugging: how close each talker / code predictor pick is).
tests/qwen3tts_margins: tests/qwen3tts_margins.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/qwen3tts_margins.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Qwen3-TTS G1a intelligibility: Qwen3-ASR transcripts + WER of rendered WAVs against their lines.
tests/qwen3tts_asr_check: tests/qwen3tts_asr_check.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/qwen3tts_asr_check.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The Qwen3-TTS speaker encoder: mel vs a direct DFT, ECAPA vs a double reference.
tests/test_qwen3tts_voice: tests/test_qwen3tts_voice.c $(QWEN3TTS_SRC) $(TTS_SRC) $(TTS_HDR) src/models/qwen3tts_voice.h
	$(CC) $(CFLAGS) -o $@ tests/test_qwen3tts_voice.c $(QWEN3TTS_TEST_SRC) $(TTS_SRC) -lm $(LDFLAGS_BLAS)

# The Qwen3-TTS codec decoder on a tiny random codec (op table only, no model file).
tests/test_qwen3tts_codec: tests/test_qwen3tts_codec.c $(QWEN3TTS_SRC) $(TTS_SRC) $(TTS_HDR) src/models/qwen3tts_codec.h
	$(CC) $(CFLAGS) -o $@ tests/test_qwen3tts_codec.c $(QWEN3TTS_TEST_SRC) $(TTS_SRC) -lm $(LDFLAGS_BLAS)

# Regenerate src/audio/mp3_tables.c from an independent decoder (MINIMP3=dir holding minimp3.h,
# github.com/lieff/minimp3, CC0; not vendored).
mp3-tables:
	$(CC) -O2 -w -I$(MINIMP3) -o build/gen_mp3_tables tools/gen_mp3_tables.c -lm
	build/gen_mp3_tables $(MINIMP3)/minimp3.h > src/audio/mp3_tables.c
.PHONY: mp3-tables

# Qwen3-ASR shared core unit tests (self-contained: the core files only).
tests/test_audio_wav: tests/test_audio_wav.c src/audio/wav.c src/audio/wav.h
	$(CC) $(CFLAGS) -o $@ tests/test_audio_wav.c src/audio/wav.c -lm
tests/test_audio_resample: tests/test_audio_resample.c src/audio/resample.c src/audio/resample.h
	$(CC) $(CFLAGS) -o $@ tests/test_audio_resample.c src/audio/resample.c -lm
tests/test_qwen3_asr_ops: tests/test_qwen3_asr_ops.c $(QWEN3_ASR_SRC) src/models/qwen3_asr.h
	$(CC) $(CFLAGS) -fno-fast-math -ffp-contract=off -o $@ tests/test_qwen3_asr_ops.c src/models/qwen3_asr_ops_cpu.c src/models/qwen3_asr_encoder.c -lm
# The CUDA op table against the CPU table at the model's shapes (ONE die; not in the suite).
tests/test_qwen3_asr_ops_cuda: tests/test_qwen3_asr_ops_cuda.c $(PN_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen3_asr_ops_cuda.c $(PN_SRC) $(FOUNDRY_SRC) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)
# The encoder at full shapes on ONE die: ms per audio second per GEMM arm (not in the suite).
tests/bench_qwen3_asr_encoder_cuda: tests/bench_qwen3_asr_encoder_cuda.c $(PN_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/bench_qwen3_asr_encoder_cuda.c $(PN_SRC) $(FOUNDRY_SRC) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)
# The K80 parity gate G1c: a clip list on the CPU oracle or ONE die, and the compare (not in the suite).
tests/asr_g1c: tests/asr_g1c.c $(PN_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/asr_g1c.c $(PN_SRC) $(FOUNDRY_SRC) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)
# What a live dictation costs on a real model (pn_asr_stream_*; not in the suite).
tests/asr_stream_bench: tests/asr_stream_bench.c src/serve/asr_gang.c src/serve/asr_gang.h $(PN_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/asr_stream_bench.c src/serve/asr_gang.c $(PN_SRC) $(FOUNDRY_SRC) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)
# A .ingot Qwen3-ASR model vs its plain GGUF (tiny model; CPU, or ONE die a layer at a time).
QWEN3_ASR_TINY_SRC = tests/qwen3_asr_tiny.c tests/qwen4exp_tiny_meta.c $(FOUNDRY)/tt/convert/ft_gguf_write.c
tests/test_qwen3_asr_ingot: tests/test_qwen3_asr_ingot.c $(QWEN3_ASR_TINY_SRC) $(PN_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen3_asr_ingot.c $(QWEN3_ASR_TINY_SRC) $(PN_SRC) $(FOUNDRY_SRC) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)
# Live speech recognition (pn_asr_stream_*): the reference re-feed, wake mode, limits (tiny model, CPU).
tests/test_qwen3_asr_stream: tests/test_qwen3_asr_stream.c $(QWEN3_ASR_TINY_SRC) $(PN_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen3_asr_stream.c $(QWEN3_ASR_TINY_SRC) $(PN_SRC) $(FOUNDRY_SRC) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)
# A dictation in segments: passes read only the audio since the last pause; the finish stays the offline text (tiny model, CPU).
tests/test_qwen3_asr_segments: tests/test_qwen3_asr_segments.c $(QWEN3_ASR_TINY_SRC) $(PN_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen3_asr_segments.c $(QWEN3_ASR_TINY_SRC) $(PN_SRC) $(FOUNDRY_SRC) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)
# Pass rounds: three dictations on threads, their decoder rows stacked on the die (forced one at a time elsewhere),
# each = alone byte for byte (tiny model).
tests/test_asr_gang: tests/test_asr_gang.c src/serve/asr_gang.c src/serve/asr_gang.h $(QWEN3_ASR_TINY_SRC) $(PN_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_asr_gang.c src/serve/asr_gang.c $(QWEN3_ASR_TINY_SRC) $(PN_SRC) $(FOUNDRY_SRC) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Greedy rows with an expected leading run (pn_llama_prefill_argmax_until, pn_llama_seq.expect) = the full ones where
# they are wanted, alone and stacked; on the die the head stops after the first miss (tiny model).
tests/test_llama_argmax_until: tests/test_llama_argmax_until.c $(QWEN3_ASR_TINY_SRC) $(PN_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_llama_argmax_until.c $(QWEN3_ASR_TINY_SRC) $(PN_SRC) $(FOUNDRY_SRC) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Two live dictations on one model in turns = each alone (tiny model; CPU, Metal, or one die with two KV sets).
tests/test_asr_multi_session: tests/test_asr_multi_session.c $(QWEN3_ASR_TINY_SRC) $(PN_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_asr_multi_session.c $(QWEN3_ASR_TINY_SRC) $(PN_SRC) $(FOUNDRY_SRC) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)
# pn_llama_kv_drop on one CUDA die (the tiny decoder, two KV sets): nothing left on the die, rows back on the host
# (SKIP without CUDA). LC_RED=10 or 11 builds the mutations that must fail.
tests/test_llama_kv_drop: tests/test_llama_kv_drop.c $(QWEN3_ASR_TINY_SRC) $(PN_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) $(if $(LC_RED),-DPN_LLAMA_CUDA_RED=$(LC_RED)) -o $@ tests/test_llama_kv_drop.c \
		$(QWEN3_ASR_TINY_SRC) $(PN_SRC) $(FOUNDRY_SRC) -lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)
# The live re-decode cache: kept mel frames, encoder windows and decoder rows equal a full re-feed (tiny model, CPU).
tests/test_qwen3_asr_cache: tests/test_qwen3_asr_cache.c $(QWEN3_ASR_TINY_SRC) $(PN_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen3_asr_cache.c $(QWEN3_ASR_TINY_SRC) $(PN_SRC) $(FOUNDRY_SRC) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)
# No host f32 embedding table: rows decoded on lookup (CPU), or read from the tied head on the die (CUDA).
tests/test_llama_embd_rows: tests/test_llama_embd_rows.c $(QWEN3_ASR_TINY_SRC) $(PN_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_llama_embd_rows.c $(QWEN3_ASR_TINY_SRC) $(PN_SRC) $(FOUNDRY_SRC) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)
# The Metal units link as objects built with OBJCFLAGS (the rest of Foundry as usual).
METAL_LIB_OBJ = $(patsubst %,$(LIB_OBJDIR)/%.o,$(METAL_SRC))
FOUNDRY_OBJ_NO_METAL = $(call lib_obj,$(filter-out $(METAL_SRC),$(FOUNDRY_SRC)))
# The Metal encoder op table vs the reference and profile mac-metal-bf16 (only the fallback checks without USE_METAL).
tests/test_qwen3_asr_ops_metal: tests/test_qwen3_asr_ops_metal.c $(QWEN3_ASR_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ_NO_METAL) \
		$(METAL_LIB_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen3_asr_ops_metal.c $(QWEN3_ASR_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ_NO_METAL) \
		$(METAL_LIB_OBJ) -lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)
# The dense Qwen3 forward on Metal vs the CPU forward on the tiny model (only the refusal without USE_METAL).
tests/test_llama_metal_dense: tests/test_llama_metal_dense.c $(QWEN3_ASR_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ_NO_METAL) \
		$(METAL_LIB_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_llama_metal_dense.c $(QWEN3_ASR_TINY_SRC) $(PN_OBJ) $(FOUNDRY_OBJ_NO_METAL) \
		$(METAL_LIB_OBJ) -lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)
# The opt-in real-model parity run of mac-metal-bf16 (not in the suite: it needs the model and clips; run it guarded).
tests/gate_qwen3_asr_metal: tests/gate_qwen3_asr_metal.c $(PN_OBJ) $(FOUNDRY_OBJ_NO_METAL) $(METAL_LIB_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/gate_qwen3_asr_metal.c $(PN_OBJ) $(FOUNDRY_OBJ_NO_METAL) $(METAL_LIB_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)
# /v1/audio/transcriptions/sessions end to end on the CPU core with the tiny Qwen3-ASR model.
tests/test_asr_stream_route_e2e: tests/test_asr_stream_route_e2e.c $(QWEN3_ASR_TINY_SRC) $(PN_SRC) $(SERVE_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_asr_stream_route_e2e.c $(QWEN3_ASR_TINY_SRC) $(PN_SRC) $(SERVE_SRC) $(FOUNDRY_SRC) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)
# `moltra serve --model <speech model> --max-sessions N`: a state per live dictation (forked serve, tiny model, CPU).
tests/test_asr_serve_pool: tests/test_asr_serve_pool.c $(QWEN3_ASR_TINY_SRC) $(PN_SRC) $(SERVE_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_asr_serve_pool.c $(QWEN3_ASR_TINY_SRC) $(PN_SRC) $(SERVE_SRC) $(FOUNDRY_SRC) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)
# The zero-on-demand KV ring (a die-resident speech model's host ring): residency, zeroing, admission,
# and the tiny Qwen3-ASR model transcribing the same with it.
tests/test_llama_kv_lazy: tests/test_llama_kv_lazy.c $(QWEN3_ASR_TINY_SRC) $(PN_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_llama_kv_lazy.c $(QWEN3_ASR_TINY_SRC) $(PN_SRC) $(FOUNDRY_SRC) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)
# The reference op table keeps its sum order: no fast-math reassociation, no fused multiply-add.
$(LIB_OBJDIR)/src/models/qwen3_asr_ops_cpu.c.o $(LIB_OBJDIR)/src/models/qwen3_asr_encoder.c.o: CFLAGS += -fno-fast-math -ffp-contract=off
# The fast CPU op table against the reference: with BLAS on macOS (Accelerate is always there), else as built.
ASR_BLAS_TEST_FLAGS = $(if $(filter Darwin,$(shell uname -s)),-DUSE_BLAS -DACCELERATE_NEW_LAPACK,)
ASR_BLAS_TEST_LIBS = $(if $(filter Darwin,$(shell uname -s)),-framework Accelerate,$(LDFLAGS_BLAS))
tests/test_qwen3_asr_ops_blas: tests/test_qwen3_asr_ops_blas.c src/models/qwen3_asr_ops_blas.c src/models/qwen3_asr_ops_cpu.c \
		src/models/qwen3_asr.h
	$(CC) $(CFLAGS) $(ASR_BLAS_TEST_FLAGS) -fno-fast-math -ffp-contract=off -o $@ tests/test_qwen3_asr_ops_blas.c \
		src/models/qwen3_asr_ops_blas.c src/models/qwen3_asr_ops_cpu.c -lm -lpthread $(ASR_BLAS_TEST_LIBS)
tests/test_qwen3_asr_split: tests/test_qwen3_asr_split.c src/models/qwen3_asr_split.c src/models/qwen3_asr.h
	$(CC) $(CFLAGS) -o $@ tests/test_qwen3_asr_split.c src/models/qwen3_asr_split.c -lm
# The CPU pn_asr_decoder (prefill / step / reset, hidden_out) on a tiny model the test writes.
tests/test_qwen3_asr_decoder: tests/test_qwen3_asr_decoder.c $(PN_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen3_asr_decoder.c $(FOUNDRY)/tt/convert/ft_gguf_write.c $(PN_SRC) $(FOUNDRY_SRC) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)
# pn_model_status_get's architecture names.
tests/test_arch_names: tests/test_arch_names.c $(PN_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_arch_names.c $(PN_SRC) $(FOUNDRY_SRC) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)
# A loaded model's live speed (model_stats.h) through pn_model_status_get.
tests/test_model_stats: tests/test_model_stats.c $(PN_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_model_stats.c $(PN_SRC) $(FOUNDRY_SRC) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)
# A transcript token's bytes (byte-level BPE symbols mapped back).
tests/test_qwen3_asr_detok: tests/test_qwen3_asr_detok.c $(PN_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_qwen3_asr_detok.c $(PN_SRC) $(FOUNDRY_SRC) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)
tests/test_audio_resample_any: tests/test_audio_resample_any.c src/audio/resample.c include/moltra.h
	$(CC) $(CFLAGS) -o $@ tests/test_audio_resample_any.c src/audio/resample.c -lm

# PyTorch .pt reader (zip + whitelisted pickle) on archives the test builds.
tests/test_torch_zip: tests/test_torch_zip.c src/convert/torch_zip.c src/convert/torch_pickle.c \
		src/convert/torch_zip.h src/convert/torch_zip_internal.h tests/audio_check.h
	$(CC) $(CFLAGS) -o $@ tests/test_torch_zip.c src/convert/torch_zip.c src/convert/torch_pickle.c

# Kokoro CPU forward vs the ONNX reference dump (by hand: needs the model file).
tests/kokoro_ref_check: tests/kokoro_ref_check.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/kokoro_ref_check.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# G2P vs reference phoneme strings (by hand: needs the model's lexicons).
tests/g2p_samples_check: tests/g2p_samples_check.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/g2p_samples_check.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# G2P without the model: a tiny lexicon GGUF and a fake espeak-ng shared object.
build/tests-out/fake_espeak.so: tests/fake_espeak.c
	@mkdir -p build/tests-out
	$(CC) -shared -fPIC -O1 -o $@ tests/fake_espeak.c
tests/test_g2p_en: tests/test_g2p_en.c build/tests-out/fake_espeak.so $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_g2p_en.c $(FOUNDRY)/tt/convert/ft_gguf_write.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The public narration calls on pn_load models (PN_KOKORO_GGUF=<gguf> adds the real-model checks).
# Qwen3-TTS through pn_tts_synthesize / pn_tts_voices on the tiny checkpoint test_qwen3tts_model writes.
tests/test_tts_qwen3tts: tests/test_tts_qwen3tts.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_tts_qwen3tts.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

tests/test_tts_model: tests/test_tts_model.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_tts_model.c $(FOUNDRY)/tt/convert/ft_gguf_write.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# A text set -> phoneme-id chunks as the driver plans them (by hand: needs the model).
tests/kokoro_text_ids: tests/kokoro_text_ids.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/kokoro_text_ids.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The ACE-Step LM planner: CoT state machine, prompts, sampler (tokenizer only), then the planner on a tiny LM
# (red proofs: tests/host/acestep_lm_fsm_red.sh, tests/host/acestep_lm_red.sh)
ACESTEP_LM_SRC = src/models/acestep_lm.c src/models/acestep_lm_fsm.c src/models/acestep_lm_prompt.c src/models/acestep_prompt.c
tests/test_acestep_lm_fsm: tests/test_acestep_lm_fsm.c tests/acestep_lm_tiny.inc $(ACESTEP_LM_SRC) $(PN_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) $(if $(ACE_LM_RED),-DPN_ACE_LM_RED=$(ACE_LM_RED) src/models/acestep_lm.c) -o $@ tests/test_acestep_lm_fsm.c $(PN_SRC) $(FOUNDRY_SRC) \
		$(FOUNDRY)/tt/convert/ft_gguf_write.c -lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)
tests/test_acestep_lm: tests/test_acestep_lm.c tests/acestep_lm_tiny.inc $(ACESTEP_LM_SRC) $(PN_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) $(if $(ACE_RED),-DPN_ACE_CUDA_RED=$(ACE_RED)) $(if $(LC_RED),-DPN_LLAMA_CUDA_RED=$(LC_RED)) -o $@ tests/test_acestep_lm.c $(PN_SRC) $(FOUNDRY_SRC) \
		$(FOUNDRY)/tt/convert/ft_gguf_write.c -lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The ACE-Step engine glue: model directory, caps, status, pn_music_generate's refusals, a bad directory load
# (red proof: tests/host/acestep_engine_red.sh)
tests/test_acestep_engine: tests/test_acestep_engine.c $(PN_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_acestep_engine.c $(PN_SRC) $(FOUNDRY_SRC) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# `moltra music --request`: the fields, audio_codes, DCW (red proof: tests/host/acestep_song_red.sh)
tests/test_acestep_song: tests/test_acestep_song.c src/serve/json_reader.c src/serve/json_writer.c $(PN_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_acestep_song.c $(PN_SRC) $(FOUNDRY_SRC) src/serve/json_reader.c src/serve/json_writer.c \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Desktop mode with a real model over the socket: refusal, cancel (held open by the test-only hook), serving.
tests/test_local_desktop_load: CFLAGS += -DPN_LOCAL_TEST_CATALOG_KEY -DPN_LOCAL_TEST_LOAD_HOLD
tests/test_local_desktop_load: tests/test_local_desktop_load.c tests/local_test_support.h $(PN_SRC) $(SERVE_SRC) $(FOUNDRY_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_local_desktop_load.c $(PN_SRC) $(SERVE_SRC) $(FOUNDRY_SRC) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The serve's sockets are close-on-exec (children never hold them).
tests/test_http_cloexec: tests/test_http_cloexec.c $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_http_cloexec.c $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)
# Z-Image on one CUDA die vs the CPU, op by op and stage by stage on a tiny model (needs one die and
# USE_CUDA=1; SKIP without CUDA; not in `test`). Links libmoltra.a, so a red build (ZC_RED=N) recompiles only
# the two CUDA files; LC_RED=N also compiles the dense CUDA forward's upload and prefill with PN_LLAMA_CUDA_RED=N
# (the text encoder's reds), ZE_RED=N the engine with PN_ZIMAGE_ENGINE_RED=N, ZA_RED=N the image API with
# PN_ZIMAGE_API_RED=N, ahead of the archive.
ZC_LLAMA_RED_SRC = src/models/llama_forward_cuda.c src/models/llama_cuda_prefill.c
tests/test_zimage_cuda: tests/test_zimage_cuda.c tests/zimage_tiny.h libmoltra.a $(ZIMAGE_CUDA_SRC) $(ALL_HDR)
	$(CC) $(ORACLE_LINK_CFLAGS) -fno-fast-math -ffp-contract=off $(if $(ZC_RED),-DZC_RED=$(ZC_RED)) \
		$(if $(LC_RED),-DPN_LLAMA_CUDA_RED=$(LC_RED) $(ZC_LLAMA_RED_SRC)) \
		$(if $(ZE_RED),-DPN_ZIMAGE_ENGINE_RED=$(ZE_RED) src/core/engine.c) \
		$(if $(ZA_RED),-DPN_ZIMAGE_API_RED=$(ZA_RED) src/models/zimage_api.c) -o $@ $< \
		$(ZIMAGE_CUDA_SRC) $(FOUNDRY)/tt/convert/ft_gguf_write.c libmoltra.a -lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# ACE-Step's ops on one CUDA die vs the CPU at the model's shapes (G1b; needs one die, USE_CUDA=1; SKIP without).
# ACE_RED=N builds the DiT table with PN_ACE_CUDA_RED=N (the test must then fail).
tests/test_acestep_cuda: tests/test_acestep_cuda.c libmoltra.a $(ZIMAGE_CUDA_SRC) $(ACESTEP_CUDA_SRC) $(ALL_HDR)
	$(CC) $(ORACLE_LINK_CFLAGS) -fno-fast-math -ffp-contract=off $(if $(ACE_RED),-DPN_ACE_CUDA_RED=$(ACE_RED)) -o $@ $< \
		$(ZIMAGE_CUDA_SRC) $(ACESTEP_CUDA_SRC) libmoltra.a -lm $(LDFLAGS) $(ASR_BLAS_TEST_LIBS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Moltra Local desktop mode over a unix socket (curl --unix-socket).
tests/test_local_desktop: tests/test_local_desktop.c $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/test_local_desktop.c $(PN_OBJ) $(SERVE_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# The CUDA vocoder table vs the CPU table, op by op at Kokoro shapes (needs one die; USE_CUDA=1).
# VC_RED=N builds a red mutation of the table (the test must then fail).
tests/test_vocoder_ops_cuda: tests/test_vocoder_ops_cuda.c $(TTS_SRC) $(VOC_CUDA_SRC) $(ALL_HDR)
	$(CC) $(CFLAGS) $(if $(VC_RED),-DVC_RED=$(VC_RED)) -o $@ $< $(TTS_SRC) $(VOC_CUDA_SRC) \
		$(if $(USE_CUDA),$(FOUNDRY)/cuda/fc_cuda.c) -lm $(LDFLAGS_BLAS) $(LDFLAGS_CUDA)

# Qwen3-TTS talker + code predictor on one die vs the CPU oracle (--dump on a CPU box, --ref on the die).
# Its gate's reds (CC="cc -DPN_Q3T_CP_CUDA_RED=N" / -DPN_LLAMA_CUDA_RED=N) live in these units: they are compiled
# from source here, the rest link the shared objects.
Q3T_RED_SRC = $(filter src/models/qwen3tts_cuda.c src/models/llama_cuda_attn.c src/models/llama_cuda_prefill.c \
	src/models/llama_forward_cuda.c,$(PN_SRC))
tests/qwen3tts_cuda_check: tests/qwen3tts_cuda_check.c $(PN_OBJ) $(Q3T_RED_SRC) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/qwen3tts_cuda_check.c $(filter-out $(call lib_obj,$(Q3T_RED_SRC)),$(PN_OBJ)) \
		$(Q3T_RED_SRC) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# Kokoro: N requests at once on one model, each byte-identical to alone, + memory (CPU or --die D; needs the model).
tests/kokoro_sessions_check: tests/kokoro_sessions_check.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/kokoro_sessions_check.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)

# N listeners at once against a speech serve (plain sockets, no engine code).
tests/speech_sessions_bench: tests/speech_sessions_bench.c
	$(CC) $(CFLAGS) -o $@ tests/speech_sessions_bench.c

# Kokoro on one die vs the CPU oracle (by hand or as a job: needs the model and a die).
tests/kokoro_cuda_check: tests/kokoro_cuda_check.c $(PN_OBJ) $(FOUNDRY_OBJ) $(ALL_HDR)
	$(CC) $(CFLAGS) -o $@ tests/kokoro_cuda_check.c $(PN_OBJ) $(FOUNDRY_OBJ) \
		-lm $(LDFLAGS) $(LDFLAGS_BLAS) $(LDFLAGS_METAL) $(LDFLAGS_CUDA)
