# Mirage Task Graph: Complete Teaching Guide

## Context

This document explains the Mirage task graph system from zero. Mirage is a GPU kernel superoptimizer / inference engine. It has two mostly-independent pipelines that both use the word "graph":

1. **KNGraph / Transpiler pipeline** — for *superoptimizing* arbitrary tensor programs (search + code-gen)
2. **MPK / Task Graph pipeline** — for *running* an LLM inference server with a persistent kernel (build + execute)

This guide covers **both**, in order, because they reference the same structs and concepts.

---

## Big Picture: Start → End

```
[User Python code]
       |
       v
  KNGraph / TBGraph          ← describe WHAT to compute
       |
       v
  (Optional) Superoptimize   ← search for fastest equivalent graph
       |
       v
  Transpiler (6 passes)      ← generate CUDA .cu source code
       |
       v
  nvcc compilation           ← compile to .so
       |
       v
  TaskGraph (for MPK)        ← describe HOW to schedule on GPU
       |
       v
  Persistent Kernel runtime  ← execute forever (serving loop)
```

---

## Part 1: The Two-Level IR (What the Graph Looks Like)

### Level 1: KNGraph (Kernel-level graph)

File: `include/mirage/kernel/graph.h`

Nodes are **KNOperators** — each represents one GPU kernel call using *device memory* tensors (`DTensor`).

```
KNGraph nodes (operators):
  KN_INPUT_OP       ← user input tensor
  KN_OUTPUT_OP      ← user output tensor
  KN_MATMUL_OP      ← device-level matmul (calls cuBLAS)
  KN_EXP_OP         ← elementwise exp
  KN_ADD_OP         ← elementwise add
  KN_REDUCTION_*_OP ← reduction along a dimension
  KN_CUSTOMIZED_OP  ← a fused threadblock kernel (contains a TBGraph)
```

Edges are **DTensors** (device memory tensors with shape/stride/dtype). A DTensor is both an output of one op and input to another, forming a DAG.

### Level 2: TBGraph (Threadblock-level graph, nested inside KN_CUSTOMIZED_OP)

File: `include/mirage/threadblock/graph.h`

Nodes are **TBOperators** — operations within a single CUDA threadblock using *shared memory* tensors (`STensor`).

```
TBGraph nodes:
  TB_INPUT_OP        ← load from device memory to shared memory
  TB_OUTPUT_OP       ← write shared memory back to device memory
  TB_MATMUL_OP       ← warp-level matrix multiply (ldmatrix + mma)
  TB_EXP_OP          ← elementwise exp
  TB_ADD_OP          ← elementwise add
  TB_REDUCTION_*_OP  ← reduce across threads
  TB_FORLOOP_ACCUM_* ← accumulate across loop iterations
```

**Concrete example — a fused linear layer:**
```
KNGraph:
  input[tokens, hidden]  ──►  KN_CUSTOMIZED_OP ──►  output[tokens, out_dim]
  weight[out_dim, hidden] ─►/

  Inside that KN_CUSTOMIZED_OP, the TBGraph is:
    TB_INPUT_OP(input slice)  ─►\
    TB_INPUT_OP(weight slice) ──► TB_MATMUL_OP ──► TB_FORLOOP_ACCUM_OP ──► TB_OUTPUT_OP
```

---

## Part 2: Building the Graph (Python → C++)

### Step 0: User writes Python

File: `python/mirage/mpk/persistent_kernel.py`

```python
# User calls high-level methods:
pk.linear_layer(input=x, weight=w, output=y, grid_dim=(128,1,1), block_dim=(128,1,1))
pk.rmsnorm_layer(input=x, weight=w_norm, output=y_norm, ...)
```

### Step 1: Python creates TBGraph + calls kn_graph.customized()

```python
def linear_layer(self, input, weight, output, grid_dim, block_dim):
    tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
    tb_graph.new_input(input,  (-1, -1, -1), 1, True)  # no partition
    tb_graph.new_input(weight, (0,  -1, -1), 1, True)  # split on grid.x
    tb_graph.new_input(output, (1,  -1, -1), -1, True) # split on grid.y
    self.kn_graph.customized([input, weight, output], tb_graph)
    self.kn_graph.register_task(tb_graph, "linear_sm100")  # tag task type
```

### Step 2: C++ register_task stores TaskType + variant_id

File: `src/kernel/graph.cc` lines 439–681

```cpp
// Maps name string → (num_inputs, num_outputs, TaskType enum, variant_id)
task_config[op] = make_tuple(2, 1, TASK_LINEAR_SM100, variant_id);
```

### Step 3: TaskRegister generates code variant

File: `src/kernel/task_register.cc`

```cpp
// Generates CUDA kernel invocation string, deduplicates, returns integer variant_id
code.e("kernel::linear_sm100_kernel<bfloat16, $, $>(task_desc->input_ptrs[0], ...)", M, N, K);
return register_task_variant(TASK_LINEAR_SM100, code.to_string());
```

At this point the graph is built. It is a DAG of KNOperators, each tagged with its TaskType.

---

## Part 3: Transpiler — 6 Passes (KNGraph → CUDA .cu)

This pipeline turns a KNGraph into runnable CUDA source code.

Entry point: `src/transpiler/transpile.cc`, function `transpile()`

### Pre-pass A: Online Softmax Rewrite
File: `transpile.cc` line 101

Detects naive softmax pattern and replaces it with numerically stable Flash-Attention variant:
```
BEFORE:  matmul → exp → {sum_accum, matmul → nored_accum}
AFTER:   matmul → max_reduction → sub → exp → {rescale_sum_accum, matmul → rescale_nored_accum}
```
Why: Prevents overflow in fp16/bf16 without changing math results.

### Pre-pass B: Forloop Accumulator Decomposition
File: `transpile.cc` lines 477–788

High-level semantic ops like `TB_FORLOOP_ACCUM_RED_LD_RMS_OP` are decomposed into primitives:
```
TB_FORLOOP_ACCUM_RED_LD_RMS_OP
  →  square → mul_scalar → forloop_accum → reduction → sqrt → div
```
After this pass only 3 accumulator types remain: `NO_RED`, `NO_RED_RESCALE`, `MAX`.

### Pass 1: Resolve DTensor Metadata
File: `src/transpiler/resolve_dtensor_meta.cc`

Labels every DTensor as input/output with an index. Needed so codegen knows which tensors are user-provided vs intermediate.

### Pass 2: Resolve Threadblock Fusion
File: `src/transpiler/resolve_tb_fusion.cc`

Decides which consecutive TB ops can be fused (run in the same warp without writing to shared memory in between):
```
Can fuse:  MATMUL → EXP → FORLOOP_ACCUM   (all registers, no smem round-trip)
Cannot:    INPUT → FORLOOP_ACCUM           (INPUT already lives in smem)
```
Output: `is_fused_with_prev[op]`, `fusion_chain[leading_op] = [list of ops]`

### Pass 3: Resolve Tensor Layout (Z3 optimizer)
File: `src/transpiler/resolve_tensor_layout.cc` lines 143–731

**This is the most important pass.** Instead of guessing which tensor dimension should be innermost (stride-1) and which should be swizzled, it formulates it as a **constraint optimization problem** solved by the Z3 SMT solver.

Decision variables (one per tensor per dimension):
- `di_x_y` — is dim y of DTensor x the innermost dim?
- `si_x_y` — is dim y of STensor x the innermost dim?
- `sw_x_y` — is dim y of STensor x swizzled?

Hardware cost penalties (higher = bad):
```
TB_INPUT_NO_WIDE_COPY   = 4,000   (can't do 128-bit cp.async load)
TB_INPUT_NO_CP_ASYNC    = 20,000  (can't use async copy at all)
TB_MATMUL_NO_LDMATRIX   = 10,000  (can't use ldmatrix instruction)
TB_OUTPUT_NO_WIDE_COPY  = 4,000
SMEM_FACTOR             = 1       (per byte of shared memory used)
SWIZZLE_DIM             = 1,000   (each swizzled dimension costs this)
```

Z3 minimizes total cost → globally optimal layout for all tensors simultaneously.

Output: strides for every DTensor and STensor (with 16-byte alignment padding).

### Pass 4: Plan DTensor Memory
File: `src/transpiler/plan_dtensor_memory.cc`

Simple bump allocator for intermediate device-memory buffers. 128-byte aligned. Input/output tensors already have user pointers, so only intermediates need allocation.

### Pass 5: Code Generation
File: `src/transpiler/transpiler_kn.cc` line 332

For each KN operator:
- `KN_MATMUL_OP` → emits `kn::gemm<>(...)` (cuBLAS call)
- `KN_EXP_OP` etc. → emits `kn::elementunary<>(...)` with CuTe layout strings
- `KN_CUSTOMIZED_OP` → calls arch-specific transpiler:
  - A100 (`sm_80`): `transpiler_tb.cc` — `cp.async` + `ldmatrix` + double buffering
  - H100 (`sm_90`): `transpiler_tb_hopper.cc` — TMA + warpgroup MMA + multi-stage pipeline
  - Blackwell (`sm_100`): `transpiler_tb_blackwell.cc` — TMA cluster + TMEM + mbarrier

Inside each custom op, before emitting code, it runs 3 sub-passes:
1. `get_threadblock_schedule()` — decides pre/loop/post partitioning, whether to pipeline inputs, whether accumulators live in registers
2. `get_threadblock_swizzle_plan()` — resolves XOR swizzle parameters per STensor
3. `get_threadblock_memory_plan()` — runs FirstFit, BestFit, WorstFit allocators, picks minimum peak shared-memory usage

**Output:** A `.cu` source string + `buf_size` (global buffer bytes needed).

---

## Part 4: Task Graph (MPK Runtime Scheduling)

This is a *separate* concept from the KNGraph. After all CUDA kernels are compiled, the Task Graph describes how to *schedule* them on the GPU during inference.

### The Data Structures

File: `include/mirage/persistent_kernel/runtime_header.h`

```cpp
// A single GPU kernel invocation to execute
struct FullTaskDesc {
    TaskType task_type;        // e.g., TASK_LINEAR_SM100 = 230
    unsigned variant_id;       // which shape variant
    EventId trigger_event;     // signal this event when I finish
    EventId dependent_event;   // wait for this event before I start
    TensorDesc inputs[7];      // pointers + shapes for up to 7 inputs
    TensorDesc outputs[3];     // pointers + shapes for up to 3 outputs
    TaskMetadata task_metadata;// extra info: expert_id, request_id, etc.
};

// A synchronization point between tasks
struct EventDesc {
    EventType event_type;      // LAUNCH_TASKS, EMPTY, END_OF_TASK_GRAPH, etc.
    int num_triggers;          // how many tasks must finish before this fires
    TaskId first_task_id;      // range of tasks to launch when it fires
    TaskId last_task_id;
};

// The full task graph
vector<FullTaskDesc> all_tasks;
vector<EventDesc>    all_events;
vector<TaskId>       first_tasks;   // tasks launched eagerly at start of iteration
```

**Analogy:** Think of `FullTaskDesc` as a row in a job queue. `EventDesc` is a semaphore. When N tasks signal an event, the event fires and launches the next batch of tasks.

### How the Task Graph is Built

File: `src/kernel/runtime.cc`, function `register_mugraph()` lines 222–481

Entry point: `Graph::generate_task_graph()` lines 1283–1317

**Step 1: Insert sentinel task**
```
all_tasks[0] = TASK_TERMINATE
all_tasks[1] = TASK_BEGIN_TASK_GRAPH  (fires event[1] to launch first real tasks)
all_events[0] = EVENT_TERMINATION
all_events[1] = EVENT_LAUNCH_DEPENDENT_TASKS
```

**Step 2: For each KNOperator, expand to one task per threadblock**
```
If linear_layer has grid_dim=(4,2,1):
  → creates 4×2=8 FullTaskDesc entries, one per (bid.x, bid.y) combination
  → each task gets a slice of the input/output tensor (based on partition map)
```

**Step 3: Compute dependency events between operators (GCD optimization)**

```
Producer grid_dim.x = 4, Consumer grid_dim.x = 2
→ GCD(4, 2) = 2
→ Only 2 events needed along this dimension (not 4)
→ Each event waits for 2 producer tasks before launching 1 consumer task
```

This reduces synchronization overhead by grouping producer completions.

**Step 4: Prelaunch optimization**

After building events, all `EVENT_LAUNCH_TASKS` events are converted to `EVENT_EMPTY` (no-op), and their tasks are moved to `first_tasks` — launched eagerly at the start of each inference iteration:

```
BEFORE: event fires → launches tasks
AFTER:  all tasks pre-queued in worker queues at iteration start
        each task checks: has my dependent_event counter reached 0?
        if yes → execute; if no → spin/yield
```

This maximizes parallelism: workers never wait for a central dispatcher.

**Step 5: Sanity check**
BFS simulation verifies all tasks reachable and exactly one `END_OF_TASK_GRAPH` event fires per iteration.

### Visualization

There is a built-in viewer: `scripts/display_task_graph.py`
- Reads the JSON output of `generate_task_graph()`
- Renders as a Graphviz DAG (tasks = boxes, events = diamonds)

### Example Mini Task Graph

```
Iteration start
     │
     ▼
[TASK_BEGIN_TASK_GRAPH]
     │ fires event[1]
     ▼
event[1]: EVENT_LAUNCH_DEPENDENT_TASKS
     │ launches tasks 2..9 (8 linear tasks, pre-queued)
     ├──► [TASK_LINEAR_SM100 bid=(0,0)] ─► trigger event[2]
     ├──► [TASK_LINEAR_SM100 bid=(1,0)] ─► trigger event[2]
     ├──► [TASK_LINEAR_SM100 bid=(2,0)] ─► trigger event[3]
     ├──► [TASK_LINEAR_SM100 bid=(3,0)] ─► trigger event[3]
     ├──► ... (4 more for y=1)
     │
event[2]: num_triggers=2 → fires after tasks bid=(0,0),(1,0) finish
     └──► [TASK_RMS_NORM bid=(0,0)]
event[3]: num_triggers=2 → fires after tasks bid=(2,0),(3,0) finish
     └──► [TASK_RMS_NORM bid=(1,0)]
     │
     ▼
[EVENT_END_OF_TASK_GRAPH] → loops back to start
```

---

## Part 5: Full End-to-End Flow Summary

```
START: no graph

1. User Python code
   pk.linear_layer() / pk.rmsnorm_layer() / pk.paged_attention_layer()
   File: python/mirage/mpk/persistent_kernel.py

2. Build KNGraph + TBGraphs
   Each method call → one KN_CUSTOMIZED_OP node with nested TBGraph
   + task_config[op] = (TaskType, variant_id)
   File: src/kernel/graph.cc

3. TaskRegister generates CUDA variant strings
   One variant_id per unique (task_type, shapes) combination
   File: src/kernel/task_register.cc

4. Transpiler: KNGraph → .cu source (6 passes)
   Pre-A: online softmax rewrite
   Pre-B: forloop accumulator decomposition
   Pass 1: DTensor metadata labeling
   Pass 2: threadblock fusion decisions
   Pass 3: Z3 tensor layout optimization (innermost dims + swizzle)
   Pass 4: global memory bump allocation
   Pass 5: per-op code generation (arch-specific: A100/H100/Blackwell)
   File: src/transpiler/transpile.cc

5. nvcc compilation → .so
   File: python/mirage/mpk/mpk.py, MPK.compile()

6. Task Graph generation: KNGraph → FullTaskDesc[] + EventDesc[]
   Expand each op to one task per threadblock
   Compute GCD-based synchronization events
   Prelaunch optimization: all tasks enqueued upfront
   File: src/kernel/runtime.cc, Graph::generate_task_graph()

7. Persistent kernel runtime: execute forever
   Workers: for each SM, loop { pick task from queue, check event, execute }
   File: src/persistent_kernel/ (CUDA runtime)

END: inference results returned
```

---

## Critical Files Reference

| File | What it does |
|------|-------------|
| `include/mirage/persistent_kernel/runtime_header.h` | All structs: `FullTaskDesc`, `EventDesc`, `TensorDesc`, `TaskType` enum |
| `include/mirage/kernel/graph.h` | `KNGraph` class definition |
| `include/mirage/threadblock/graph.h` | `TBGraph` class definition |
| `src/kernel/graph.cc` lines 439–681 | `Graph::register_task()` — maps name → TaskType |
| `src/kernel/task_register.cc` | `TaskRegister` — generates CUDA code variants |
| `src/kernel/runtime.cc` lines 222–1317 | `register_mugraph()`, `generate_task_graph()`, `print_task_graph()` |
| `src/transpiler/transpile.cc` | Entry point, pre-passes, orchestrates all 6 passes |
| `src/transpiler/resolve_tensor_layout.cc` | Z3 layout optimizer (Pass 3) |
| `src/transpiler/resolve_tb_fusion.cc` | Fusion decisions (Pass 2) |
| `src/transpiler/plan_stensor_memory.cc` | Shared memory allocator (FirstFit/BestFit/WorstFit) |
| `src/transpiler/sched_tb_graph.cc` | Threadblock schedule: pre/loop/post, pipelining, register accum |
| `src/transpiler/transpiler_kn.cc` | Final KN-level code generation |
| `src/transpiler/transpiler_tb.cc` | A100 threadblock code generation |
| `src/transpiler/transpiler_tb_hopper.cc` | H100 (TMA + warpgroup MMA) |
| `src/transpiler/transpiler_tb_blackwell.cc` | Blackwell (TMEM + cluster TMA) |
| `python/mirage/mpk/persistent_kernel.py` | High-level Python API: `linear_layer()`, etc. |
| `python/mirage/mpk/mpk.py` | Top-level `MPK` class: `build()`, `compile()`, `__call__()` |
| `scripts/display_task_graph.py` | Task graph visualizer (Graphviz) |
