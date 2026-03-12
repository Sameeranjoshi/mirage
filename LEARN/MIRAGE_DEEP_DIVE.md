# Mirage (MPK) — Complete Deep Dive Documentation

> Branch: `mpk` | Repo: `mirage-project/mirage` | Location: `amd-air/mirage/`

---

## Table of Contents

1. [What Is Mirage?](#1-what-is-mirage)
2. [Repository Layout](#2-repository-layout)
3. [Build & Setup (CHPC)](#3-build--setup-chpc)
4. [End-to-End Example: Qwen3-8B with MPK](#4-end-to-end-example-qwen3-8b-with-mpk)
5. [Compiler Stack Internals](#5-compiler-stack-internals)
6. [TaskGraph In Depth](#6-taskgraph-in-depth)
7. [Key Task Implementations](#7-key-task-implementations)
8. [Multi-GPU (NVSHMEM)](#8-multi-gpu-nvshmem)
9. [Profiling](#9-profiling)
10. [Running Tests](#10-running-tests)

---

## 1. What Is Mirage?

Mirage (branch `mpk` = Mirage Persistent Kernel) is a **GPU compiler for LLM inference**. Its core idea: instead of launching hundreds of separate CUDA kernels per decode step (one for each layer operation), Mirage compiles the entire LLM decode step into a **single persistent megakernel** that stays resident on the GPU across the whole autoregressive generation loop.

### Why This Matters

A standard LLM inference stack (vLLM, TGI, etc.) looks like:

```
CPU:  [schedule] → launch embed → launch norm → launch attn → launch ffn → ...
GPU:  [idle]        [embed]       [norm]         [attn]        [ffn]       ...
```

Each `→` is a kernel launch: PCIe round-trip + CUDA launch overhead + GPU idle time. For small-batch decode (batch=1–8), compute time per kernel is tiny (microseconds) but launch overhead is fixed (~5–20 µs each). With 32 layers × ~6 ops/layer = ~192 kernel launches per token, this overhead dominates.

MPK eliminates this entirely:

```
CPU:  launch megakernel once → wait for EOS
GPU:  [embed → norm → attn → ffn → norm → ... × 32 layers × N tokens]
```

The GPU runs through all decode steps with no CPU involvement per step.

### Two Modes

| Mode | Entry point | Use case |
|------|-------------|----------|
| **Search/Superoptimize** | `KNGraph.superoptimize()` | Find optimal tiling for a specific op, generate best CUDA kernel |
| **MPK** | `MPK` / `PersistentKernel` | Compile full LLM → persistent megakernel |

---

## 2. Repository Layout

```
mirage/
│
├── README.md                    # Project overview
├── BUILD_AND_RUN.md             # CHPC build + run guide (start here)
├── INSTALL.md                   # General install (pip / Docker / Modal)
├── env_mirage.sh                # Source this before running: sets CUDA 12.8.1 + LD_LIBRARY_PATH
├── config.cmake                 # Build flags: USE_CUDA, USE_CUDNN, BUILD_CPP_EXAMPLES, ...
├── setup.py                     # pip install entry: triggers CMake + Rust + Cython
│
├── python/mirage/               # Python package
│   ├── __init__.py              # exports KNGraph, TBGraph, MPK, PersistentKernel, ...
│   ├── kernel.py                # KNGraph Python class + compile/superoptimize/run
│   ├── threadblock.py           # TBGraph Python class
│   ├── global_config.py         # gpu_device_id, bypass_compile_errors
│   ├── graph_dataset.py         # Cache of previously optimized mugraphs
│   ├── profiler.py              # Export perfetto trace from profiler buffer
│   ├── utils.py                 # get_configurations_from_gpu, dtype helpers
│   └── mpk/
│       ├── mpk.py               # MPK class: high-level wrapper (build/compile/run)
│       ├── mpk.py               # MPKMetadata dataclass
│       ├── persistent_kernel.py # PersistentKernel: low-level compile + launch
│       ├── speculative.py       # SpecDecodeConfig (promptlookup, lookahead)
│       ├── multigpu.py          # auto_select_allreduce_implementation
│       ├── cuda_utils.py        # lazily-initialized CUDA driver utils
│       ├── model_registry.py    # model name → builder class mapping
│       └── models/
│           ├── graph_builder.py    # MirageModelConfig, base GraphBuilder
│           └── qwen3/             # Qwen3-specific graph builder
│
├── src/
│   ├── base/                    # data_type.cc, layout.cc
│   ├── kernel/
│   │   ├── graph.cc             # KNGraph C++: operator construction, memory allocator
│   │   ├── runtime.cc           # generate_task_graph() — THE MPK compiler
│   │   ├── task_register.cc     # TaskRegister: codegen per task type
│   │   ├── customized.cc        # KNCustomizedOp (wraps TBGraph)
│   │   ├── matmul.cc            # KNMatmulOp
│   │   ├── rms_norm.cc          # KNRMSNormOp
│   │   ├── element_unary.cc     # exp, silu, gelu, relu, sqrt, ...
│   │   ├── element_binary.cc    # add, mul, div, pow
│   │   ├── device_memory_manager.cc/.cu
│   │   └── cuda/                # CUDA implementations for search-mode ops
│   ├── transpiler/              # Search-mode CUDA code generator
│   │   ├── transpile.cc         # Main entry: transpile(kngraph) → CUDA string
│   │   ├── transpiler_kn.cc     # Kernel-level pass
│   │   ├── transpiler_tb.cc     # Threadblock-level pass (Ampere)
│   │   ├── transpiler_tb_hopper.cc   # Threadblock-level pass (Hopper/SM90)
│   │   ├── transpiler_tb_blackwell.cc # Threadblock-level pass (SM100)
│   │   ├── resolve_tb_fusion.cc      # Epilogue fusion chain planning
│   │   ├── resolve_tensor_layout.cc  # Z3 ILP → innermost dim + strides
│   │   ├── sched_tb_graph.cc         # DAG → linear schedule (topo sort by depth)
│   │   ├── plan_tb_swizzle.cc        # XOR / shift swizzle planning
│   │   ├── plan_tb_swizzle_hopper.cc
│   │   ├── plan_stensor_memory.cc    # DSA memory planner (NP-hard heuristics)
│   │   └── plan_dtensor_memory.cc
│   └── search/
│       ├── search.cc            # Superoptimize: enumerate tile configs
│       ├── search_context.cc
│       ├── dim_strategy.cc
│       └── symbolic_graph/      # Fingerprint / formal verification
│
├── include/mirage/
│   ├── kernel/
│   │   ├── graph.h              # KNGraph declaration
│   │   ├── operator.h           # KNOperator base
│   │   ├── device_tensor.h      # DTensor: guid, dims, strides, data_type
│   │   ├── task_register.h      # TaskRegister (singleton)
│   │   └── runtime.h            # IODesc, TaskGraphResult
│   ├── threadblock/             # TBGraph, STensor, TBOperator headers
│   ├── transpiler/
│   │   └── runtime/             # Header-only runtime for transpiled mugraphs
│   │       ├── runtime.h        # Top-level include
│   │       ├── kn/              # Kernel-level ops (gemm, rms_norm wrappers)
│   │       └── tb/              # Threadblock-level ops (matmul, epilogue, ...)
│   └── persistent_kernel/
│       ├── runtime_header.h     # TaskType enum, FullTaskDesc, TaskDesc, RuntimeConfig
│       ├── persistent_kernel.cuh # GPU kernels: init, prepare, worker, scheduler
│       ├── mpk_atoms.cuh        # PTX atomics: atom.add.release, ld.acquire, ...
│       ├── profiler.h           # Perfetto profiler macros
│       ├── tma.cuh              # TMA descriptor helpers
│       └── tasks/
│           ├── ampere/          # Ampere task implementations
│           │   ├── task_header.cuh     # includes all ampere task headers
│           │   ├── embedding.cuh
│           │   ├── rmsnorm.cuh
│           │   ├── linear.cuh / linear_cutlass.cuh
│           │   ├── multitoken_paged_attention.cuh
│           │   ├── argmax.cuh
│           │   ├── silu_mul.cuh
│           │   └── ...
│           ├── hopper/          # Hopper (SM90) task implementations
│           │   ├── task_header.cuh
│           │   ├── linear_hopper.cuh     # WGMMA + TMA linear
│           │   ├── norm_hopper.cuh
│           │   ├── multitoken_paged_attention_hopper.cuh
│           │   └── ...
│           └── blackwell/       # Blackwell (SM100) task implementations
│
├── demo/
│   ├── qwen3/
│   │   ├── demo.py              # Main demo: baseline torch + --use-mirage
│   │   ├── demo_hopper.py       # Hopper-specific demo
│   │   ├── demo_modal.py        # Run on Modal cloud GPUs
│   │   └── models/
│   │       └── modeling_qwen3.py # Qwen3ForCausalLM (HF-compatible)
│   ├── demo_group_query_attention.py
│   ├── demo_rms_norm.py
│   └── profiler/
│       └── profile_rmsnorm.py
│
├── tests/
│   ├── python/test_tensor_program.py
│   ├── ci-tests/
│   │   ├── run_ci_tests_qwen3.sh
│   │   └── test_inference_output.py
│   └── runtime_python/          # GPU-architecture-specific tests
│
└── deps/
    ├── cutlass/                 # NVIDIA CUTLASS (MMA, TMA, cute)
    └── z3/                      # Z3 SMT solver (layout ILP)
```

---

## 3. Build & Setup (CHPC)

### Prerequisites

| Tool | Minimum version | Notes |
|------|----------------|-------|
| CMake | 3.24 | `cmake --version` |
| CUDA | 11.0 | 12.4 for build; 12.8.1 for running with PyTorch 2.8 |
| Python | 3.10+ | 3.11 recommended |
| Rust | any stable | For `abstract_subexpr` and `formal_verifier` crates |
| cuDNN | 8.0+ | Optional; set `USE_CUDNN` in `config.cmake` |

### Step 1 — Load modules

```bash
# For building (CUDA 12.4 is fine):
module load cuda/12.4.0 python/3.11.3

# For running (PyTorch 2.8 needs CUDA 12.8's libnvJitLink):
module load cuda/12.8.1 python/3.11.3
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
# Or just:
source env_mirage.sh
```

### Step 2 — Initialize submodules

```bash
cd /uufs/chpc.utah.edu/common/home/u1418973/other/amd-air/mirage
export MIRAGE_HOME=$(pwd)

git submodule update --init --recursive
# Fetches: deps/cutlass, deps/z3, deps/nlohmann
```

### Step 3 — Install Rust (if not present)

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source $HOME/.cargo/env
```

### Step 4 — Build Python package

```bash
pip install -e . -v
```

What this does internally:
1. `setup.py` detects CUDA via `nvcc --version` and `CUDA_HOME`
2. Calls `cargo build --release` in `src/abstract_subexpr/` and `src/formal_verifier/`
3. Runs `cmake .. && make -j` in `build/` directory, building `libmirage.a`
4. Calls Cython to compile `python/mirage/_cython/core.pyx` → `core.cpython-311-x86_64-linux-gnu.so`
5. Installs `python/mirage/` in editable mode

First build: ~20–40 minutes. Subsequent builds (after Python-only changes): seconds.

### Step 5 — Verify installation

```bash
source env_mirage.sh   # sets CUDA 12.8.1 + LD_LIBRARY_PATH

# Import check (needs GPU node):
python3 -c 'import mirage; print("Mirage OK, version:", mirage.__version__)'
```

### Step 6 — Optional: Standalone C++ library

```bash
# Build Z3 first:
cd $MIRAGE_HOME/deps/z3
mkdir build && cd build
cmake .. && make -j

# Build mirage:
export Z3_DIR=$MIRAGE_HOME/deps/z3/build
cd $MIRAGE_HOME
mkdir build && cd build
cmake -DCMAKE_INSTALL_PREFIX=/path/to/install ..
make -j && make install
```

### Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| `undefined symbol: __nvJitLinkCreate_12_8` | PyTorch 2.8 built for CUDA 12.8 but system CUDA is 12.4 | Load `cuda/12.8.1` and set `LD_LIBRARY_PATH=$CUDA_HOME/lib64:...` |
| `import mirage` fails on login node | No GPU available | Run on a GPU node |
| Submodule not found / CMake error | Submodules not initialized | `git submodule update --init --recursive` |
| Rust build fails | Rust not installed | Install via rustup |
| `libabstract_subexpr.so not found` | Rust build not run | Re-run `pip install -e . -v` |

---

## 4. End-to-End Example: Qwen3-8B with MPK

### Commands

```bash
# On GPU node, with env sourced:
source env_mirage.sh
cd $MIRAGE_HOME

# Baseline (pure PyTorch + FlashInfer):
python3 demo/qwen3/demo.py

# MPK megakernel:
python3 demo/qwen3/demo.py --use-mirage

# With profiling trace:
python3 demo/qwen3/demo.py --use-mirage --profiling

# With speculative decoding:
python3 demo/qwen3/demo.py --use-mirage --spec-decode promptlookup

# Custom prompt:
python3 demo/qwen3/demo.py --use-mirage --prompt "Explain transformers in 3 sentences."

# All flags:
python3 demo/qwen3/demo.py --help
```

### Detailed Step-by-Step Trace

#### Step 1 — Load model weights

```python
# demo/qwen3/demo.py lines 157–169
model = Qwen3ForCausalLM.from_pretrained("Qwen/Qwen3-8B",
    world_size=1, max_num_pages=16, page_size=4096).to("cuda")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
```

Loads all HuggingFace safetensors weights into CUDA bfloat16 tensors:
- `model.model.embed_tokens.weight` — [vocab_size, hidden_size]
- Per-layer: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj, input_layernorm, post_attention_layernorm weights
- `model.lm_head.weight` — [vocab_size, hidden_size]

#### Step 2 — Tokenize prompt and prepare metadata tensors

```python
tokens = torch.full((1, 512), 0, dtype=torch.long, device="cuda")
# ... encode prompt into tokens[0, :L]

# MPK uses these shared-memory tensors for communication:
step          = torch.zeros(1, dtype=torch.int32, device="cuda")  # current step
tokens        = ...    # [num_requests, max_seq_length]
input_tokens  = ...    # [max_num_batched_tokens, 1]
output_tokens = ...    # [max_num_batched_tokens, 1]
num_new_tokens = ...
prompt_lengths = ...
qo_indptr_buffer = ...         # paged attention pointers
paged_kv_indptr_buffer = ...
paged_kv_indices_buffer = ...
paged_kv_last_page_len_buffer = ...
```

#### Step 3 — Create PersistentKernel

```python
# demo/qwen3/demo.py lines 272–301
import mirage as mi

num_workers, num_schedulers = mi.get_configurations_from_gpu(rank)
# e.g. on H100: num_workers=96, num_schedulers=8

mpk = mi.PersistentKernel(
    mode="offline",
    world_size=1, mpi_rank=0,
    num_workers=num_workers,
    num_local_schedulers=num_schedulers,
    num_remote_schedulers=0,
    max_seq_length=512,
    max_num_batched_requests=1,
    max_num_batched_tokens=8,
    max_num_pages=16, page_size=4096,
    eos_token_id=model.config.eos_token_id,
    meta_tensors={
        "step": step, "tokens": tokens,
        "input_tokens": input_tokens, "output_tokens": output_tokens,
        "num_new_tokens": num_new_tokens, "prompt_lengths": prompt_lengths,
        "qo_indptr_buffer": qo_indptr_buffer, ...
    },
)
```

`PersistentKernel.__init__()` (in `python/mirage/mpk/persistent_kernel.py`):
- Creates a `KNGraph` (`self.kn_graph = mi.new_kernel_graph()`)
- Allocates device memory for per-worker task queues and per-scheduler event queues
- Stores all metadata tensor pointers

#### Step 4 — Attach weight tensors to the KNGraph

```python
x = mpk.attach_input(input_tokens, "input_token")
cos = mpk.attach_input(position_embeddings[0][0, :4096, :], "cos_position_embedding")
sin = mpk.attach_input(position_embeddings[1][0, :4096, :], "sin_position_embedding")

# Intermediate tensors (DRAM buffers between ops):
y = mpk.new_tensor(dims=(8, 4096), dtype=mi.bfloat16, name="embed_out", ...)
rmsnorm_out = mpk.new_tensor(dims=(8, 4096), dtype=mi.bfloat16, name="rmsnorm_out", ...)
attn_in = mpk.new_tensor(dims=(8, 6144), dtype=mi.bfloat16, name="attn_in", ...)
# ... etc.
```

These calls populate `kn_graph.io_config` — a map from tensor `guid` to `IODesc` (type=TorchTensor, name, base_ptr). This is how the compiler knows the real device pointer for each named tensor.

#### Step 5 — Register tasks layer by layer

```python
# Embedding
embed_bgraph = mi.new_threadblock_graph(grid_dim=(1,1,1), block_dim=(128,1,1),
                                         forloop_range=1, reduction_dimx=1)
# ... define ops in embed_bgraph
mpk.register_task(embed_bgraph, task_type="embedding", params=[1])

# For each of 28–32 transformer layers:
# RMSNorm + fused QKV projection:
mpk.register_task(rmsnorm_bgraph, "rmsnorm_linear")

# Paged attention (2 phases):
mpk.register_task(attn1_bgraph, "paged_attention_1")
mpk.register_task(attn2_bgraph, "paged_attention_2")

# Output projection + residual:
mpk.register_task(o_proj_bgraph, "linear_with_residual")

# FFN: RMSNorm + gate/up proj + silu*mul + down proj + residual:
mpk.register_task(ffn_bgraph, "silu_mul_linear_with_residual")

# Final: argmax over vocab (2 phases):
mpk.register_task(argmax_partial_bgraph, "argmax_partial")
mpk.register_task(argmax_reduce_bgraph, "argmax_reduce")
```

Internally, `register_task` calls:
1. `KNGraph.register_task(bgraph, task_type, params)` (Python)
2. → `kn::Graph::register_task(task_type_str, params)` (C++ via Cython)
3. Creates a `KNCustomizedOp` with the given `bgraph`
4. Calls `TaskRegister::get_instance()->register_*_task(bgraph, params)` to get `variant_id`
5. Stores `task_config[op] = {num_inputs, num_outputs, TaskType, variant_id}`

The `bgraph` carries the critical metadata:
- `grid_dim`: how many thread blocks run this task (e.g., (num_requests, 1, 1) for attention)
- `imap`: maps grid dims to input tensor dims — the partitioning rule
- `omap`: maps grid dims to output tensor dims — how outputs are assembled

#### Step 6 — generate_task_graph() [THE compile step]

```python
# python/mirage/mpk/mpk.py
result = self.persistent_kernel.kn_graph.generate_task_graph(
    num_gpus=self.world_size, my_gpu_id=self.rank)
```

Calls `kn::Graph::generate_task_graph()` → `register_mugraph()` in `src/kernel/runtime.cc`.

**Output**: `TaskGraphResult` with two fields:
- `result.cuda_code`: C++ string containing `_init_persistent_kernel()` function
- `result.json_file`: JSON serialization of the same task/event tables

Example fragment of the generated code:

```cpp
static void _init_persistent_kernel(
    std::vector<FullTaskDesc> &all_tasks,
    std::vector<EventDesc>    &all_events,
    std::vector<TaskId>       &first_tasks,
    int num_gpus, int my_gpu_id) {

  // Task 0: BEGIN_TASK_GRAPH
  { FullTaskDesc t(TASK_BEGIN_TASK_GRAPH, 0);
    t.trigger_event = get_event_id(0, 0, false);
    all_tasks.push_back(t); }

  // Task 1: EMBEDDING for block (0,0,0)
  { FullTaskDesc t(TASK_EMBEDDING_HOPPER, 0);
    t.inputs[0] = {2, input_token_ptr, DT_BFLOAT16, {8,1}, {1,1}};
    t.inputs[1] = {2, embed_weight_ptr, DT_BFLOAT16, {153600,4096}, {4096,1}};
    t.outputs[0] = {2, embed_out_ptr, DT_BFLOAT16, {8,4096}, {4096,1}};
    t.dependent_event = get_event_id(0, 1, false);
    t.trigger_event = get_event_id(0, 2, false);
    all_tasks.push_back(t); }

  // ... thousands more tasks for all 32 layers ...

  // Events
  all_events.push_back(EventDesc(EVENT_END_OF_TASK_GRAPH, 1, 0, 0));
  all_events.push_back(EventDesc(EVENT_LAUNCH_DEPENDENT_TASKS, 1, 2, 847));
  // ...
  first_tasks.push_back(1);
}
```

For a Qwen3-8B 32-layer model: typically **thousands of tasks** and **hundreds of events** in the table.

#### Step 7 — compile()

```python
mpk.compile(output_dir="./mpk_output/")
```

`PersistentKernel.compile()` in `python/mirage/mpk/persistent_kernel.py`:

1. Calls `generate_task_graph()` if not already done
2. Writes the generated `cuda_code` to a temp `.cu` file
3. Appends the Python C-extension launcher stub (hardcoded `HARD_CODE` string in `persistent_kernel.py`) which defines `init_func`, `launch_func` etc. as Python-callable C functions
4. Invokes `nvcc`:
   ```bash
   nvcc test.cu \
     -O3 -arch=sm_90a -gencode=arch=compute_90a,code=sm_90a \
     -I{INCLUDE_PATH}/mirage/transpiler/runtime \
     -I{DEPS_PATH}/cutlass/include \
     -DMIRAGE_BACKEND_USE_CUDA \
     -DMPK_TARGET_CC=90 \
     -DMPK_MAX_NUM_BATCHED_REQUESTS=1 \
     -DMPK_MAX_NUM_BATCHED_TOKENS=8 \
     -DMPK_MAX_NUM_PAGES=16 \
     -DMPK_PAGE_SIZE=4096 \
     -DMPK_MAX_SEQ_LENGTH=512 \
     -DMODE_OFFLINE \
     -shared -std=c++17 --expt-relaxed-constexpr \
     -o test.so
   ```
5. Loads `test.so` via `importlib.util.spec_from_file_location`
6. Sets `self.init_func`, `self.launch_func` from the loaded module

#### Step 8 — Launch decode loop

```python
# python/mirage/mpk/mpk.py
mpk()

# Internally:
self.persistent_kernel()

# Which does:
self.init_func(meta_tensors_ptrs, profiler_buffer_ptr, mpi_rank,
               num_workers, num_schedulers, 0, max_seq_length,
               total_num_requests, eos_token_id, 0)
self.launch_func(meta_tensors_ptrs, profiler_buffer_ptr)
```

On the GPU this launches:

```cuda
// Phase 1: init per-iteration state
init_kernel<<<1, 128>>>(config);

// Phase 2: pre-populate task queues (all tasks pushed upfront)
prepare_kernel<<<ceil_div(num_workers + num_schedulers, 128), 128>>>(config, end_event_pos);

// Phase 3: THE MEGAKERNEL — runs until EOS or max_seq_length
persistent_kernel<<<num_workers + ceil_div(num_schedulers, 4), 256>>>(config);
```

The CPU blocks on `cudaStreamSynchronize` until the persistent kernel returns.

#### Step 9 — Read output

```python
for r in range(total_num_requests):
    generated_ids = tokens[r, :step[r] + 1]
    response = tokenizer.decode(generated_ids, skip_special_tokens=True)
    print(response)
```

The `tokens` tensor was modified in-place by the GPU kernel at each decode step.

---

## 5. Compiler Stack Internals

### 5.1 The uGraph Multi-Level IR

Mirage's IR is a **hierarchy of graphs**, mirroring the GPU memory hierarchy:

```
KNGraph (kernel graph)                    ← DRAM level
  └── KNOperator nodes
       ├── KNInputOp          (input DTensor)
       ├── KNMatmulOp         (calls cuBLAS GEMM)
       ├── KNRMSNormOp        (calls cuDNN or custom)
       ├── KNElementUnaryOp   (exp, silu, sqrt, ...)
       ├── KNElementBinaryOp  (add, mul, div, ...)
       └── KNCustomizedOp     (user-defined, specified by TBGraph)
            └── threadblock::Graph (TBGraph)  ← SMEM level
                 ├── grid_dim (x, y, z blocks)
                 ├── forloop_range (iterations per block)
                 ├── imap: grid_dim → input tensor dims
                 ├── omap: grid_dim → output tensor dims
                 ├── fmap: forloop dim → tensor dims
                 └── TBOperator nodes
                      ├── TBInputOp   (load DRAM → SMEM)
                      ├── TBOutputOp  (store SMEM → DRAM)
                      ├── TBMatmulOp  (SMEM matmul via ldmatrix + mma)
                      ├── TBElementUnaryOp
                      └── TBElementBinaryOp
```

- **DTensor**: lives in DRAM, has `guid`, `dim[4]`, `stride[4]`, `data_type`
- **STensor**: lives in SMEM, same fields but no persistent address (re-allocated per invocation)

### 5.2 Search-Mode Transpiler: 6-Pass Pipeline

Used by `KNGraph.superoptimize()` and `KNGraph()` (direct call). Converts a KNGraph into efficient CUDA code.

#### Pass 1: TB Fusion (Epilogue Chains)
**File**: `src/transpiler/resolve_tb_fusion.cc`

Scans the TB graph for elementwise unary ops following a "leading" op (matmul, etc.) and chains them as epilogues:

```
BEFORE: matmul → [write to smem] → [read from smem] → exp → [write to smem]
AFTER:  matmul-with-exp-epilogue → [write to smem]
```

The epilogue chain is a linked list of lambdas:
```cpp
// Runtime epilogue representation:
// store(exp(accumulator[i]))
// vs
// store(accumulator[i])  // unfused
```

Only elementwise unary ops (exp, silu, accumulate) are currently fused. Multi-input fusion is not yet supported.

#### Pass 2: Layout Resolution
**File**: `src/transpiler/resolve_tensor_layout.cc`

Formulates an ILP (integer linear programming) problem to pick the **innermost dimension** for every DTensor and STensor:

```
Variables:    is_innermost[tensor][dim]  ∈ {0, 1}
              is_swizzled[stensor][dim]  ∈ {0, 1}

Constraints:  Exactly one innermost dim per tensor
              cuBLAS: innermost must be among last 2 dims
              TMA: innermost must be dim 0 (contiguous in last dim)
              ... (per operator constraints)

Objective:    Minimize Σ cost(operator, layout_assignment)
```

Uses the **Z3 SMT solver** (`deps/z3`) to find the optimal assignment.

Then `calc_tensor_strides()` computes actual byte strides from the innermost dim:
- Innermost dim: stride = 1
- Other dims: assigned in order `[innermost, N-1, N-2, ..., innermost+1, innermost-1, ..., 0]`
- First non-1 dim is padded to multiple of 8 elements (16-byte alignment)

#### Pass 3: TB Graph Scheduling
**File**: `src/transpiler/sched_tb_graph.cc`

Converts the TB graph (DAG) to a **linear execution schedule** that minimizes synchronizations:

```
Algorithm:
1. For each TBOperator, compute depth:
   - Input ops: depth = 0
   - Fused with predecessor: depth = predecessor.depth
   - Otherwise: depth = max(depth(all_inputs)) + 1

2. Sort operators by depth (ascending)

3. Insert __syncthreads() when depth increases

4. Attach OpMeta to each op:
   - Use chunked copy (128-bit loads)? → can_use_chunked_copy()
   - Software pipelining (cp.async + pipeline stages)?
   - Store accumulator in registers? → if register_burden < 192
```

**Example** — conflict between sync count and peak SMEM:
```
Graph: ops 1,2,3,4,5,6,7

Schedule A: "12 534 6 7"  → 3 syncs, peak smem = 4
Schedule B: "1234 56 7"   → 2 syncs, peak smem = 5

Heuristic: minimize syncs first, then minimize peak smem.
→ Choose B.
```

#### Pass 4: Swizzle Planning
**File**: `src/transpiler/plan_tb_swizzle.cc`

For each STensor accessed by `ldmatrix` (warp-level 16×16 tile load), picks a swizzle to avoid SMEM bank conflicts.

**XOR swizzle** (used when cols is a power of 2):
```
new_addr = old_addr XOR (row_number)
```
Implemented as `cute::Swizzle<B, M, S>`. Zero memory overhead.

**Shift swizzle** (used otherwise):
```
new_addr = old_addr + row_number × shift
```
`shift` chosen so `gcd(original_stride + shift, 128) == 1`. Tiny memory overhead (`shift × num_rows` padding).

#### Pass 5: STensor Memory Planning (DSA)
**File**: `src/transpiler/plan_stensor_memory.cc`

Assigns SMEM offsets to all STensors. This is the **Dynamic Storage Allocation problem**:

```
Input:  N tensors, each with (byte_size, alloc_time, free_time)
Goal:   Assign non-overlapping address ranges, minimize peak usage

The DSA problem is NP-Complete.
Mirage tries: first-fit, best-fit, last-fit, random
             → picks the assignment with minimum peak SMEM
```

#### Pass 6: CUDA Code Generation
**Files**: `src/transpiler/transpiler_kn.cc`, `transpiler_tb.cc`, `transpiler_tb_hopper.cc`

For each KNOperator:
- **Pre-defined ops** (matmul, rms_norm): emit call to `kn::gemm<CUBLAS_COMPUTE_16F>(...)` or similar Runtime function
- **Customized ops**: emit a `__global__` kernel function containing:
  - Input loads: `tma_copy<...>(src, dst)` (Hopper) or `cp.async<16>(src, dst)` (Ampere)
  - Matmul: `cute::gemm(tiled_mma, rC, sA, sB)` with optimal `thr_layout`
  - Epilogue chain: inline lambdas for fused unary ops
  - Output stores: coalesced stores with optional swizzle

---

## 6. TaskGraph In Depth

The TaskGraph is the central output of the MPK compiler. It is a **fully-unrolled, statically-computed, data-flow DAG** encoding every unit of work for every thread block across all layers of one decode step.

### 6.1 Core Data Structures

All defined in `include/mirage/persistent_kernel/runtime_header.h`:

```cpp
// ── TensorDesc ─────────────────────────────────────────────────────────────
// Describes one tensor argument to a task
struct TensorDesc {
  int num_dims;
  void *base_ptr;      // device pointer into the named weight or activation buffer
  int data_type;       // DT_BFLOAT16, DT_FLOAT32, etc.
  int dim[MAX_TENSOR_DIMS];
  int stride[MAX_TENSOR_DIMS];
};

// ── FullTaskDesc ────────────────────────────────────────────────────────────
// Everything needed to execute one thread block's worth of one operation
struct FullTaskDesc {
  TaskType task_type;    // e.g. TASK_LINEAR_CUTLASS_HOPPER
  unsigned variant_id;   // selects code snippet in dispatch switch
  int num_inputs;        // up to 7
  int num_outputs;       // up to 3
  EventId trigger_event;   // signal this event when this task completes
  EventId dependent_event; // wait for this event to fire before executing
  TensorDesc inputs[7];
  TensorDesc outputs[3];
  union TaskMetadata {
    int16_t request_id;     // for attention tasks (which KV cache to use)
    int expert_offset;       // for MoE tasks (which expert's weight)
    uint16_t kv_idx;         // for split-KV attention (which KV chunk)
    int merge_task_offset;   // for split-KV merge
    int task_offset;         // for NVSHMEM allreduce (team mapping)
    unsigned long long raw_payload;  // raw access
  } task_metadata;
};

// ── EventDesc ───────────────────────────────────────────────────────────────
// A synchronization barrier that fires when N producer tasks complete
struct EventDesc {
  EventType event_type;  // LAUNCH_TASKS | LAUNCH_MASSIVE_TASKS | EMPTY |
                         // END_OF_TASK_GRAPH | LAUNCH_DEPENDENT_TASKS
  int num_triggers;      // how many producer tasks must signal before this fires
  TaskId first_task_id;  // range [first, last) of consumer tasks to dispatch
  TaskId last_task_id;
};

// ── ID Encoding ─────────────────────────────────────────────────────────────
// TaskId  (64-bit) = [iteration_num : 32 bits | position_index : 32 bits]
// EventId (64-bit) = [nvshmem_tag : 16 | gpu_id : 16 | event_pos : 32 bits]
//
// iteration_num allows distinguishing "step 0 embedding" from "step 1 embedding"
// nvshmem_tag flags cross-GPU events for multi-GPU all-reduce
typedef unsigned long long int TaskId;
typedef unsigned long long int EventId;

// ── RuntimeConfig ───────────────────────────────────────────────────────────
// The entire runtime state passed to the persistent kernel
struct RuntimeConfig {
  int num_workers, num_local_schedulers, num_remote_schedulers;
  int num_graphs;
  int num_gpus, my_gpu_id;
  int num_events;

  // Ring buffer management
  unsigned long long int per_worker_queue_len, per_sched_queue_len;
  unsigned long long int *worker_queue_last_ready_task_id;  // head pointer per worker
  unsigned long long int *sched_queue_last_ready_event_id; // head pointer per scheduler
  unsigned long long int *sched_queue_next_free_event_id;  // tail pointer per scheduler

  // Event counters (one per event)
  EventCounter *all_event_counters;
  int *all_event_num_triggers;

  // Task and event tables (static, computed at compile time)
  TaskDesc  *all_tasks;
  EventDesc *all_events;
  TaskId   **worker_queues;    // [num_workers][per_worker_queue_len] ring buffers
  EventId  **sched_queues;     // [num_schedulers][per_sched_queue_len] ring buffers
  TaskId    *first_tasks;      // initial tasks to kick off each iteration

  // LLM serving metadata (modified in-place by GPU each step)
  int *step;                          // current decode position per request
  long long *tokens;                  // full token sequence per request
  long long *input_tokens;            // current batch input tokens
  long long *output_tokens;           // current batch output tokens
  long long eos_token_id;
  int max_seq_length;
  int *new_token_nums;
  int *qo_indptr_buffer;              // paged attention: query/output indptrs
  int *paged_kv_indptr_buffer;        // paged attention: KV cache indptrs
  int *paged_kv_indices_buffer;       // paged attention: page indices
  int *paged_kv_last_page_len_buffer; // paged attention: last page fill

  void *profiler_buffer;
  cudaStream_t worker_stream, scheduler_stream;
};
```

### 6.2 TaskType Taxonomy

```cpp
enum TaskType {
  // ── Control ──────────────────────────────────────────────────────────────
  TASK_TERMINATE         = 0,
  TASK_BEGIN_TASK_GRAPH  = 10,   // sentinel: starts one decode iteration

  // ── Generic / Ampere (SM80) ──────────────────────────────────────────────
  TASK_EMBEDDING                    = 101,  // token_id → embedding vector
  TASK_RMS_NORM_LINEAR              = 102,  // fused RMSNorm + linear projection
  TASK_ATTENTION_1                  = 103,  // attention phase 1 (prefill)
  TASK_ATTENTION_2                  = 104,  // attention phase 2 (prefill)
  TASK_SILU_MUL_LINEAR_WITH_RESIDUAL= 105,  // FFN: SiLU gate + down proj + residual
  TASK_REDUCE                       = 107,  // reduction op
  TASK_LINEAR_WITH_RESIDUAL         = 108,  // linear + residual add
  TASK_ARGMAX_PARTIAL               = 110,  // per-block partial argmax over vocab
  TASK_ARGMAX_REDUCE                = 111,  // global argmax reduce
  TASK_FIND_NGRAM_PARTIAL           = 112,  // speculative decoding: ngram search
  TASK_FIND_NGRAM_GLOBAL            = 113,
  TASK_TARGET_VERIFY_GREEDY         = 114,  // speculative decoding: verify
  TASK_SINGLE_BATCH_EXTEND_ATTENTION= 115,  // extend attention for prefill
  TASK_PAGED_ATTENTION_1            = 116,  // paged KV cache attention phase 1
  TASK_PAGED_ATTENTION_2            = 117,  // paged KV cache attention phase 2
  TASK_SILU_MUL                     = 118,
  TASK_RMS_NORM                     = 119,
  TASK_LINEAR                       = 120,
  TASK_IDENTITY                     = 121,

  // ── Hopper (SM90) — uses WGMMA + TMA ────────────────────────────────────
  TASK_LINEAR_WITH_RESIDUAL_HOPPER      = 151,
  TASK_LINEAR_HOPPER                    = 152,
  TASK_PAGED_ATTENTION_HOPPER           = 153,
  TASK_RMS_NORM_HOPPER                  = 154,
  TASK_LINEAR_SWAPAB_HOPPER             = 155,
  TASK_LINEAR_SWAPAB_WITH_RESIDUAL_HOPPER = 156,
  TASK_LINEAR_CUTLASS_HOPPER            = 157,  // CUTLASS 3.x kernel
  TASK_LINEAR_CUTLASS_WITH_RESIDUAL_HOPPER = 158,
  TASK_SILU_MUL_HOPPER                  = 159,
  TASK_EMBEDDING_HOPPER                 = 160,
  TASK_MOE_W13_LINEAR_SM90              = 161,  // MoE gate+up proj
  TASK_MOE_W2_LINEAR_SM90               = 162,  // MoE down proj
  TASK_SPLITK_LINEAR_SWAPAB_HOPPER      = 163,  // split-K linear
  TASK_PAGED_ATTENTION_SPLIT_KV_HOPPER  = 164,  // split KV attention

  // ── Blackwell (SM100) ────────────────────────────────────────────────────
  TASK_SPLITK_LINEAR_SM100              = 251,
  TASK_LINEAR_WITH_RESIDUAL_SM100       = 252,
  TASK_LINEAR_SM100                     = 253,
  TASK_MOE_W13_LINEAR_SM100             = 254,
  TASK_MOE_W2_LINEAR_SM100              = 255,
  TASK_ATTN_SM100                       = 257,
  TASK_ARGMAX_REDUCE_SM100              = 258,
  TASK_ARGMAX_PARTIAL_SM100             = 259,
  TASK_MOE_TOPK_SOFTMAX_SM100           = 260,
  TASK_MOE_MUL_SUM_ADD_SM100            = 261,
  TASK_TENSOR_INIT                      = 262,
  TASK_PAGED_ATTENTION_SPLIT_KV_SM100   = 263,
  TASK_PAGED_ATTENTION_SPLIT_KV_MERGE_SM100 = 264,
  TASK_SAMPLING_SM100                   = 265,

  // ── Multi-GPU (NVSHMEM) ──────────────────────────────────────────────────
  TASK_NVSHMEM_ALLGATHER_STRIDED_PUT    = 301,
  TASK_NVSHMEM_TILE_ALLREDUCE           = 302,

  // ── Scheduler control ────────────────────────────────────────────────────
  TASK_SCHD_TASKS     = 200,
  TASK_SCHD_EVENTS    = 201,
  TASK_GET_EVENT      = 202,
  TASK_GET_NEXT_TASK  = 203,
};
```

### 6.3 Task Graph Generation Algorithm

**File**: `src/kernel/runtime.cc`, function `register_mugraph()`

```
INPUT:
  - KNGraph: ordered list of KNCustomizedOps (one per transformer op)
  - task_configs: map from KNOp → (num_inputs, num_outputs, TaskType, variant_id)
  - io_config: map from tensor guid → IODesc (name + device pointer)

OUTPUT:
  - all_tasks[]:  flat array of FullTaskDesc
  - all_events[]: flat array of EventDesc
  - first_tasks[]: task indices to enqueue at the start of each iteration

ALGORITHM:

1. Push sentinel:
   all_tasks.push_back(TASK_BEGIN_TASK_GRAPH)
   all_events.push_back(EVENT_LAUNCH_DEPENDENT_TASKS, triggers=1)

2. For each KNCustomizedOp in graph order:

   a. Read TBGraph: grid_dim, input_ops[], output_ops[]
      (TBInputOps define which DTensors are inputs/outputs and their imaps/omaps)

   b. CREATE TASKS — one per thread block:
      for bid.x in [0, grid_dim.x):
        for bid.y in [0, grid_dim.y):
          for bid.z in [0, grid_dim.z):
            task = FullTaskDesc(task_type, variant_id)
            task.task_metadata.request_id = bid.x   // for attention tasks
            task.task_metadata.expert_offset = bid.x // for MoE tasks
            task.task_metadata.kv_idx = bid.z        // for split-KV
            for each input_op in input_ops:
              task.inputs[i] = TensorDesc{
                base_ptr = io_config[input_op.dtensor.guid].torch_data_ptr,
                dim = stensor.dim[], stride = kn_input_op.input_strides[]
              }
            for each output_op in output_ops:
              task.outputs[i] = TensorDesc{...}
            tasks.push_back(task)

   c. WIRE EVENTS — create dependency between prev_op and cur_op:

      if first op:
        add all tasks directly to first_tasks[]

      else:
        // Find the shared tensor between prev_op outputs and cur_op inputs
        Find input_map (imap of cur_op's input that feeds from prev_op's output)
        Find output_map (omap of prev_op's output that feeds cur_op)

        // Determine partition granularity per tensor dimension
        for d in 0..MAX_TENSOR_DIMS:
          producer_partition[d] = prev_bgraph.grid_dim in direction d
          consumer_partition[d] = cur_bgraph.grid_dim in direction d
          event_dims[d] = gcd(producer_partition[d], consumer_partition[d])

        // Recursively create events (one per tile in event_dims product)
        dfs_create_events_add_tasks(depth=0, event_dims, ...):
          At leaf (depth == MAX_DIMS):
            EventDesc e;
            e.first/last_task_id = range of consumer tasks in this tile
            e.num_triggers = number of producer tasks in this tile
            Set each producer_task.trigger_event = this event's ID
            all_events.push_back(e)

3. Final op tasks → trigger EVENT_END_OF_TASK_GRAPH

4. PRE-LAUNCH OPTIMIZATION:
   all_events[1] (LAUNCH_DEPENDENT_TASKS) covers all tasks [2, N).
   All intermediate LAUNCH_TASKS events are converted to EMPTY.
   Each task instead has dependent_event set (waits before executing).
   → Workers check dependent_event, avoiding scheduler dispatch bottleneck.
```

### 6.4 GCD Partition Logic — Detailed Example

Consider two adjacent operations in a Qwen3-8B model:

**Op A**: `TASK_LINEAR_CUTLASS_HOPPER` (linear projection)
- Grid: `(8, 1, 1)` — 8 blocks along batch dimension
- Produces: `attn_in` tensor of shape `[8, 6144]`
- Output map: `omap = {x → dim0}` — block `bid.x` fills row `bid.x`

**Op B**: `TASK_PAGED_ATTENTION_HOPPER` (paged attention)
- Grid: `(8, 4, 1)` — 8 batch × 4 KV-cache chunks
- Consumes: `attn_in` with `imap = {x → dim0}` — block `bid.x` reads row `bid.x`

```
producer_partition = [8, 1, 1]   (A's grid_dim projected onto tensor dims)
consumer_partition = [8, 4, 1]   (B's grid_dim projected onto tensor dims)
event_dims         = [gcd(8,8), gcd(1,4), gcd(1,1)] = [8, 1, 1]

Total events created: 8 × 1 × 1 = 8 events

For event i (tile [i, 0, 0]):
  num_triggers   = 1   (1 producer block: A[i, 0, 0])
  consumer tasks = 4   (B[i, 0, 0], B[i, 1, 0], B[i, 2, 0], B[i, 3, 0])

Result: As soon as A block i completes, all 4 attention blocks for request i
        can begin — maximum pipeline overlap.
```

Without this GCD partitioning, you would need one global barrier between A and B (all 8 A blocks must finish before any B block starts). With it, each A block independently enables its 4 B blocks.

### 6.5 Variant System (TaskRegister)

`TaskRegister` (singleton, `src/kernel/task_register.cc`) maps each `(TaskType, configuration)` to a numeric `variant_id` and a code snippet string.

**Registration** (called during graph building):
```cpp
// register_rmsnorm_task(bgraph, params={}) → variant_id=0
code.e("kernel::rms_norm_impl<bfloat16, $, $>(", batch_size, hidden_dim);
code.e("    task_desc->input_ptrs[0],");   // hidden state
code.e("    task_desc->input_ptrs[1],");   // weight
code.e("    task_desc->output_ptrs[0]);"); // output
register_task_variant(TASK_RMS_NORM, code.to_string()) // → 0 (first seen)

// register_rmsnorm_task() called again with different hidden_dim → variant_id=1
// register_rmsnorm_task() called with same params → returns existing variant_id=0
```

**Dispatch** (in generated CUDA):
```cuda
__device__ void _execute_task(TaskDesc const *task_desc, RuntimeConfig const &config) {
  switch (task_desc->task_type) {
    case TASK_RMS_NORM_HOPPER:
      switch (task_desc->variant_id) {
        case 0: kernel::rms_norm_impl<bfloat16, 1, 4096>(
                    task_desc->input_ptrs[0],
                    task_desc->input_ptrs[1],
                    task_desc->output_ptrs[0]); break;
        case 1: kernel::rms_norm_impl<bfloat16, 1, 3072>(...); break;
      } break;
    case TASK_LINEAR_CUTLASS_HOPPER:
      switch (task_desc->variant_id) {
        case 0: cutlass_linear<bfloat16, 8, 4096, 6144>(...); break;
        // ...
      } break;
    // ... ~50 more task types
  }
}
```

### 6.6 GPU-Side Execution: Worker / Scheduler Model

The persistent kernel uses a **producer-consumer model** with dedicated SM roles:

```
Grid: (num_workers + ceil(num_schedulers/4), 1, 1)
Block: (256, 1, 1)  [Hopper]  or  (128, 1, 1)  [Ampere]
```

**Worker CTAs** (`blockIdx.x < num_workers`):

```cuda
__device__ void execute_worker(RuntimeConfig config) {
  int worker_id = blockIdx.x;

  while (true) {
    // Dequeue next task from my local queue
    TaskId task_id = dequeue_task(config.worker_queues[worker_id],
                                  config.worker_queue_last_ready_task_id[worker_id]);

    size_t pos = get_task_position_index(task_id);

    // Load TaskDesc from device memory to shared memory collectively
    TaskDesc task = load_task_desc(config.all_tasks[pos]);

    // Wait for dependent event (if set)
    if (task.dependent_event != EVENT_INVALID_ID) {
      size_t event_pos = get_event_position_index(task.dependent_event);
      while (ld_acquire_gpu_u64(&config.all_event_counters[event_pos]) == 0)
        ;  // spin
    }

    // Execute the task (giant switch on task_type + variant_id)
    _execute_task(&task, config);

    // Signal trigger event
    if (task.trigger_event != EVENT_INVALID_ID) {
      size_t event_pos = get_event_position_index(task.trigger_event);
      unsigned long long old = atom_add_release_gpu_u64(
          &config.all_event_counters[event_pos], 1);
      if (old + 1 == config.all_event_num_triggers[event_pos]) {
        // This was the last trigger — send event to scheduler
        enqueue_event(config, event_pos);
      }
    }
  }
}
```

**Scheduler CTAs** (`blockIdx.x >= num_workers`):

```cuda
__device__ void execute_scheduler(RuntimeConfig config) {
  int sched_id = (blockIdx.x - config.num_workers) * (blockDim.x / 32) + (threadIdx.x / 32);

  while (true) {
    // Dequeue next event from my scheduler queue
    EventId event_id = dequeue_event(config.sched_queues[sched_id], ...);

    size_t event_pos = get_event_position_index(event_id);
    EventDesc e = config.all_events[event_pos];

    if (e.event_type == EVENT_END_OF_TASK_GRAPH) {
      // One decode step done
      bool more = prepare_next_batch(config);  // update KV cache, select next tokens
      if (!more) {
        terminate_schedulers(config);
        return;  // done generating
      }
      // Re-prime for next step: send BEGIN_TASK_GRAPH event
      re_enqueue_iteration(config);

    } else if (e.event_type == EVENT_LAUNCH_TASKS ||
               e.event_type == EVENT_LAUNCH_MASSIVE_TASKS) {
      // Dispatch consumer tasks to worker queues
      for (TaskId t = e.first_task_id; t < e.last_task_id; t++) {
        int target_worker = hash(t) % config.num_workers;
        enqueue_task(config.worker_queues[target_worker], t);
      }

    } else if (e.event_type == EVENT_LAUNCH_DEPENDENT_TASKS) {
      // Initial dispatch: fire all tasks at once
      for (TaskId t = e.first_task_id; t < e.last_task_id; t++) {
        // Signal dependent_event counter → tasks will self-unblock
        size_t dep_pos = get_event_position_index(config.all_tasks[t].dependent_event);
        atom_add_release_gpu_u64(&config.all_event_counters[dep_pos], 0);
      }
    }
  }
}
```

**`prepare_next_batch()`** (runs entirely on GPU):
- Finalizes previous batch: moves `output_tokens[i]` to `tokens[request_id][step+i]`
- Increments `step[request_id]`
- Checks EOS condition: if `tokens[step] == eos_token_id` → marks request done
- Frees KV cache pages for completed requests (returns to page queue)
- Prepares next batch: fills `input_tokens`, updates `qo_indptr_buffer`, `paged_kv_*` buffers
- Returns `false` if all requests are done (triggers termination)

### 6.7 Low-Level Atomics

All inter-SM communication uses PTX-level atomics (`include/mirage/persistent_kernel/mpk_atoms.cuh`):

```cuda
// Signal: producer tells consumer "data is ready"
atom_add_release_gpu_u64(addr, val)
// → PTX: atom.add.release.gpu.u64

// Poll: consumer waits for producer
ld_acquire_gpu_u64(addr)
// → PTX: ld.acquire.gpu.u64

// CAS for queue tail update (scheduler sends to worker)
atom_cas_release_gpu_u64(addr, expected, new_val)
// → PTX: atom.cas.release.gpu.b64
```

The `release` / `acquire` semantics ensure memory ordering across SMs without expensive `__threadfence_system()`.

---

## 7. Key Task Implementations

### RMSNorm (Ampere)
**File**: `include/mirage/persistent_kernel/tasks/ampere/rmsnorm.cuh`

```cuda
template<typename T, int BATCH, int HIDDEN_DIM>
__device__ void rms_norm_impl(T *input, T *weight, T *output) {
  // Each CTA handles BATCH tokens, HIDDEN_DIM elements per token
  // Threads handle contiguous elements, warp-reduce for RMS
  float rms = warp_reduce_sum(x * x) / HIDDEN_DIM;
  float inv_rms = rsqrtf(rms + 1e-6f);
  output[i] = (T)((float)input[i] * inv_rms * (float)weight[i]);
}
```
Template instantiated per `(batch_size, hidden_dim)` — zero runtime overhead.

### Linear with CUTLASS (Hopper)
**File**: `include/mirage/persistent_kernel/tasks/hopper/linear_hopper.cuh`

Uses CUTLASS 3.x with:
- `SM90_64x128x16_F32BF16BF16_SS` MMA atom (WGMMA — warp-group matrix multiply)
- TMA (Tensor Memory Accelerator) for async global→shared copies
- Warp group specialization: producer warps issue TMA, consumer warps execute WGMMA

### Paged Attention (Hopper)
**File**: `include/mirage/persistent_kernel/tasks/hopper/multitoken_paged_attention_hopper.cuh`

Implements FlashAttention-2 with paged KV cache:
1. Load Q tiles for this request (batch row = `task_metadata.request_id`)
2. Iterate over KV pages via `paged_kv_indices_buffer`
3. Compute `score = Q × K^T / sqrt(head_dim)`, apply online softmax
4. Accumulate `output += softmax(score) × V`
5. Write output to `attn_out_tmp`

### Argmax (2-phase)
**File**: `include/mirage/persistent_kernel/tasks/ampere/argmax.cuh`

- **ARGMAX_PARTIAL**: each block finds argmax over its vocab shard → writes `(max_val, max_idx)` to partial buffer
- **ARGMAX_REDUCE**: single block reduces all partial results → writes final `output_tokens[i]`
- Dependency: all PARTIAL tasks trigger one event → REDUCE task waits for that event

---

## 8. Multi-GPU (NVSHMEM)

For tensor-parallel inference (`world_size > 1`):

```python
mpk = mi.PersistentKernel(world_size=4, mpi_rank=rank, ...)
# All-reduce after attention output:
mpk.register_task(allreduce_bgraph, "nvshmem_tile_allreduce")
```

**`TASK_NVSHMEM_TILE_ALLREDUCE`** executes:
1. Each GPU puts its shard to all other GPUs via `nvshmemx_putmem_signal_on_stream`
2. Waits for signals from all other GPUs (cross-GPU event)
3. Reduces received shards into local buffer

Cross-GPU events use `EVENT_NVSHMEM_TAG` in their EventId so the scheduler knows to wait for a remote signal rather than a local atomic counter.

**`TASK_NVSHMEM_ALLGATHER_STRIDED_PUT`** (all-gather):
- `get_num_subtasks(num_gpus, task_type)` returns `num_gpus - 1`
- Each block creates `num_gpus - 1` subtasks (one per target GPU)
- Each subtask does a strided put to the corresponding GPU's buffer

---

## 9. Profiling

```bash
# Generate trace:
python3 demo/qwen3/demo.py --use-mirage --profiling
# Outputs: ./profiling_results/mirage.perfetto-trace

# View at:
# https://ui.perfetto.dev/
# → Load file → see timeline of all tasks per worker SM
```

The profiler records `(start_cycle, end_cycle, task_type)` per task into a GPU buffer (`profiler_buffer`). Python post-processes this into Perfetto JSON format.

The trace shows:
- Which tasks ran on which worker SMs
- Task duration and overlap between layers
- GPU wave occupancy
- Scheduler latency (gap between task completion and next task dispatch)

---

## 10. Running Tests

```bash
source env_mirage.sh  # set env on GPU node

# Quick import check:
python3 -c 'import mirage; print("OK")'

# Unit tests:
cd $MIRAGE_HOME
pytest tests/python/test_tensor_program.py -v

# Qwen3 CI: baseline vs MPK, compare outputs
python3 demo/qwen3/demo.py --save-tokens
python3 demo/qwen3/demo.py --use-mirage --save-tokens
pytest -q tests/ci-tests/test_inference_output.py

# Or use the CI script:
bash tests/ci-tests/run_ci_tests_qwen3.sh

# Runtime tests (GPU-arch-specific):
python3 tests/runtime_python/test_argmax.py
# explore tests/runtime_python/ for more
```

---

*Generated from source: `amd-air/mirage/` branch `mpk` — February 2026*
