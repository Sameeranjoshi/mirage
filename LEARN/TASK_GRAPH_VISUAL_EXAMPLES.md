# Task Graph Visual Examples & Diagrams

This document shows **ASCII diagrams and actual Graphviz representations** of task graphs at various levels.

---

## Example 1: Simple 2-Layer Linear (Original Example)

### ASCII Task Graph Diagram

```
                         BEGIN_TASK_GRAPH (T1)
                              │
                              v
                         event[1] fires
                         /            \
                        /              \
                       v                v
                  T2: LINEAR        T3: LINEAR
                  bid=(0,0,0)       bid=(1,0,0)
                  x=input           x=input
                  w=w1              w=w1
                  y=output1         y=output1
                       │                │
                       └────┬───────────┘
                            │
                            v
                    event[2] fires (num_triggers=2)
                         /         \
                        /           \
                       v             v
                  T4: LINEAR    T5: LINEAR
                  bid=(0,0,0)   bid=(1,0,0)
                  x=output1     x=output1
                  w=w2          w=w2
                  y=output2     y=output2
                       │            │
                       └─────┬──────┘
                             │
                             v
                    event[5] fires (END_OF_TG)
                             │
                             v
                       TERMINATE (T0)
```

### Actual Graphviz DOT Format

```dot
digraph TaskGraph {
  rankdir=TB;

  # Task nodes (boxes)
  task_0 [label="T0: TERMINATE", shape="box", style="filled", fillcolor="red"];
  task_1 [label="T1: BEGIN_TG\ntrigger_event=1", shape="box", style="filled", fillcolor="lightgreen"];
  task_2 [label="T2: LINEAR_SM100\nbid=(0,0,0)\ntrigger_event=2", shape="box", style="filled", fillcolor="lightblue"];
  task_3 [label="T3: LINEAR_SM100\nbid=(1,0,0)\ntrigger_event=2", shape="box", style="filled", fillcolor="lightblue"];
  task_4 [label="T4: LINEAR_SM100\nbid=(0,0,0)\ntrigger_event=3", shape="box", style="filled", fillcolor="lightblue"];
  task_5 [label="T5: LINEAR_SM100\nbid=(1,0,0)\ntrigger_event=4", shape="box", style="filled", fillcolor="lightblue"];

  # Event nodes (diamonds)
  event_0 [label="E0: TERMINATION\nnum_triggers=1", shape="diamond", style="filled", fillcolor="lightyellow"];
  event_1 [label="E1: LAUNCH_DEP\nnum_triggers=1", shape="diamond", style="filled", fillcolor="lightyellow"];
  event_2 [label="E2: EMPTY\nnum_triggers=2", shape="diamond", style="filled", fillcolor="lightyellow"];
  event_3 [label="E3: EMPTY\nnum_triggers=1", shape="diamond", style="filled", fillcolor="lightyellow"];
  event_4 [label="E4: EMPTY\nnum_triggers=1", shape="diamond", style="filled", fillcolor="lightyellow"];
  event_5 [label="E5: END_OF_TG\nnum_triggers=2", shape="diamond", style="filled", fillcolor="orange"];

  # Edges: triggers
  task_1 -> event_1 [label="triggers", color="green"];
  task_2 -> event_2 [label="triggers", color="green"];
  task_3 -> event_2 [label="triggers", color="green"];
  task_4 -> event_3 [label="triggers", color="green"];
  task_5 -> event_4 [label="triggers", color="green"];

  # Edges: waits_for
  event_1 -> task_2 [label="waits_for", color="blue", style="dashed"];
  event_1 -> task_3 [label="waits_for", color="blue", style="dashed"];
  event_2 -> task_4 [label="waits_for", color="blue", style="dashed"];
  event_2 -> task_5 [label="waits_for", color="blue", style="dashed"];

  # Edges: event chains
  event_2 -> event_5 [label="", color="purple"];
  event_3 -> event_5 [label="", color="purple"];
  event_4 -> event_5 [label="", color="purple"];
  event_5 -> task_0 [label="triggers", color="green"];
  event_0 -> task_0 [label="waits_for", color="blue", style="dashed"];
}
```

**When rendered (PNG/SVG)**:
```
┌─────────────────────┐
│  BEGIN_TG (T1)      │
│ green→event[1]      │
└──────────┬──────────┘
           │
           v
    ◇─────────────◇  event[1]
   /               \
  v                 v
┌─────────────┐  ┌─────────────┐
│ T2: LINEAR  │  │ T3: LINEAR  │  (parallel)
│ bid=(0,0,0) │  │ bid=(1,0,0) │
└─────────────┘  └─────────────┘
  │ triggers       │ triggers
  │ event[2]       │ event[2]
  └────────┬───────┘
           v
         ◇─────◇  event[2] (waits for 2 triggers)
         /     \
        v       v
   ┌───────┐  ┌───────┐
   │ T4    │  │ T5    │  (parallel)
   │LINEAR │  │LINEAR │
   └───────┘  └───────┘
       │          │
       v          v
     ◇──────────◇  event[5] (END_OF_TG, waits for 2 triggers)
       │
       v
    ┌──────────┐
    │ TERMINATE│  (T0)
    └──────────┘
```

---

## Example 2: Attention Layer (More Complex)

### Python Code
```python
mpk.paged_attention_layer(
    q=query_states,               # [batch, seq_len, hidden]
    k_cache=k_cache,              # [num_pages, page_size, head_dim]
    v_cache=v_cache,              # [num_pages, page_size, head_dim]
    page_table=page_table,        # [batch, max_pages_per_req]
    output=attn_output,           # [batch, seq_len, hidden]
    grid_dim=(32, 1, 1),          # 32 threadblocks for attention
    block_dim=(128, 1, 1),
)
```

### Task Graph Structure

**Grid dim (32, 1, 1) expands to 32 tasks per stage:**

```
event[N] (input ready, num_triggers=1)
  │
  ├─ T_att[0]: PAGED_ATTENTION_HOPPER, request_id=0, kv_idx=5, merge_task_offset=8
  ├─ T_att[1]: PAGED_ATTENTION_HOPPER, request_id=0, kv_idx=6, merge_task_offset=8
  ├─ ...
  └─ T_att[31]: PAGED_ATTENTION_HOPPER, request_id=0, kv_idx=36, merge_task_offset=8
                (each writes partial result at [offset + bid*size])
  │
  └─→ all 32 fire event[N+1]

event[N+1] (num_triggers=32)
  │
  ├─ T_merge[0]: PAGED_ATTENTION_MERGE
                 (reads from partial outputs [0:size])
                 (writes final [0:size])
  │
  └─→ fires event[N+2]

event[N+2] (END_OF_TG or next stage)
```

### ASCII Diagram

```
          event[N] (input ready)
                  │
    ┌─────────────┼─────────────┬─────────┐
    │             │             │         │
    v             v             v         v
  ◇────┐  ◇────┐  ◇────┐     ◇────┐
   ATT  │  ATT  │  ATT  │     ATT  │  ... 32 attention tasks (parallel)
   T0  │  T1  │  T2  │     T31 │    (each computes Q @ K_cache[:, page_indices[bid]])
       │      │      │         │
       └──────┴──────┴─────────┘
             │
             v
         event[N+1] (fired by all 32 ATT tasks, num_triggers=32)
             │
             v
          ◇────────◇
           MERGE
           (T32)
             │
             v
         event[N+2] (END_OF_TG)
```

### JSON Task Example

```json
{
  "task_type": 151,
  "variant_id": 2,
  "trigger_event": 42,
  "dependent_event": 41,
  "task_metadata": {
    "request_id": 0,
    "kv_idx": 10,
    "merge_task_offset": 32
  },
  "inputs": [
    {
      "base_ptr": "query_buffer",
      "offset": 0,
      "data_type": 941,
      "dims": [8, 32, 128],
      "strides": [4096, 128, 1]
    },
    {
      "base_ptr": "k_cache_buffer",
      "offset": 0,
      "data_type": 941,
      "dims": [1024, 16, 128],
      "strides": [2048, 128, 1]
    },
    {
      "base_ptr": "page_table",
      "offset": 0,
      "data_type": 965,
      "dims": [8, 64],
      "strides": [64, 1]
    }
  ],
  "outputs": [
    {
      "base_ptr": "attn_partial",
      "offset": 16384,
      "data_type": 941,
      "dims": [8, 32, 128],
      "strides": [4096, 128, 1]
    }
  ]
}
```

---

## Example 3: Gate MLP (Element-wise + Reduction)

### Python Code
```python
mpk.gate_mlp_layer(
    input=x,
    w_gate=w_g,
    w_up=w_u,
    output=y,
    grid_dim=(8, 1, 1),
)
```

### Operator Sequence (conceptual)

```
KNGraph operators:
  input  ─┬──► KN_MATMUL (gate) ──► KN_SILU ──┐
          │                                      ├─► KN_MATMUL (up) ──► KN_MUL ──► output
          └──► KN_MATMUL (up_proj) ─────────────┘

Task Graph tasks per threadblock:
  8 tasks for gate projection
  ↓ (sync)
  8 tasks for SILU + up projection (fused)
  ↓ (sync)
  8 tasks for element-wise multiply
  ↓ (sync)
  1 task for any final reduction (if needed)
```

### ASCII Diagram

```
event[M] (input_ready)
  │
  ├─── T_gate[0..7]: GATE_MLP_SM100 (partial)
  │    (computes Q, K, V projections)
  │
  └──→ event[M+1] (num_triggers=8)
       │
       ├─── T_up[0..7]: GATE_MLP_SM100 (up stage)
       │    (multiply + apply activation)
       │
       └──→ event[M+2]
            │
            └─── T_out: LINEAR_SM100 (output)
                 │
                 v
            event[M+3] (END_OF_TG or next)
```

---

## Example 4: Multi-GPU (NVSHMEM AllReduce)

### Python Code
```python
mpk.nvshmem_allreduce(
    input=local_grad,
    output=global_grad,
    grid_dim=(4, 1, 1),
    num_gpus=8,
)
```

### Task Graph with Multi-GPU

```
GPU 0:
  event[0] (input ready)
    │
    ├─ T_allred[0]: NVSHMEM_TILE_ALLREDUCE (write to shared memory)
    ├─ T_allred[1]: NVSHMEM_TILE_ALLREDUCE
    ├─ T_allred[2]: NVSHMEM_TILE_ALLREDUCE
    ├─ T_allred[3]: NVSHMEM_TILE_ALLREDUCE
    │
    └─→ event[1] (wait for all GPUs to reach barrier)
         │
         └─── T_allred_sync: NVSHMEM_TILE_ALLREDUCE (read from shared memory)
              │
              v
         event[2] (END_OF_TG)

GPU 1, 2, ..., 7: Similar structure, synchronized via NVSHMEM barriers
```

---

## Example 5: Task Dependency Chains

### Complex Model (Transformer Block)

```
Input
  │
  ├─► RMSNorm         (E1)
  ├─► Query, Key, Val projections (E2, E3, E4)
  ├─► Attention       (E5)
  ├─► Linear (output projection) (E6)
  ├─► Residual Add    (E7)
  │
  ├─► RMSNorm         (E8)
  ├─► Gate MLP        (E9, E10)
  ├─► Residual Add    (E11)
  │
  └─► Output
```

### Task Graph Flow

```
T1: BEGIN_TG
  │ event[1]
  v
T2..5: RMSNorm (4 tasks, grid=4)
  │ event[2]
  v
T6..9: QKV projection (4 tasks)
  │ event[3]
  v
T10..41: Attention (32 tasks)
  │ event[4]
  v
T42: Merge attention
  │ event[5]
  v
T43..46: Output projection (4 tasks)
  │ event[6]
  v
T47..50: Residual add (4 tasks)
  │ event[7]
  v
T51..54: RMSNorm 2 (4 tasks)
  │ event[8]
  v
T55..58: Gate MLP (4 tasks)
  │ event[9]
  v
T59..62: Up projection (4 tasks)
  │ event[10]
  v
T63..66: Residual add 2 (4 tasks)
  │ event[11] (END_OF_TG)
  v
T0: TERMINATE
```

---

## How the Display Script Renders This

```bash
$ python3 scripts/display_task_graph.py task_graph_0.json
```

**Steps**:

1. **Parse JSON**: Read all_tasks[], all_events[], first_tasks[]
2. **Create nodes**:
   - For each task: add box node with label T{id}: {task_type_name}
   - For each event: add diamond node with label E{id}: {event_type_name} (num_triggers={n})
3. **Create edges**:
   - For each task: draw edge task → event[trigger_event] (green)
   - For each task: draw edge event[dependent_event] → task (blue, dashed)
4. **Render**: Convert DOT to PNG/SVG and open in xdot viewer
5. **Save**: Store as {json_file}.dot

**Output files**:
- `task_graph_0.dot` — Graphviz DOT source
- `task_graph_0.png` (optional) — PNG image if you run `dot -Tpng task_graph_0.dot -o task_graph_0.png`

---

## Color Legend (When Rendered)

| Color | Meaning |
|-------|---------|
| Light Green | BEGIN_TASK_GRAPH task |
| Light Blue | Regular compute tasks |
| Red | TERMINATE task |
| Light Yellow | EMPTY or LAUNCH events |
| Orange | END_OF_TASK_GRAPH event |
| Green edge | Task triggers event |
| Blue dashed edge | Task waits for event |
| Purple edge | Event depends on other events |

---

## Reading a Real Task Graph

When you visualize a real task graph (from demo.py or a test), here's what to look for:

1. **Width of each stage**: Number of parallel tasks
   - Wide → high parallelism
   - Narrow → bottleneck

2. **Height of graph**: Number of sequential stages
   - Tall → long critical path
   - Short → pipelined well

3. **Merge points**: Tasks funneling into one
   - Attention merge (32 → 1)
   - Reduction (many → few)

4. **Branching points**: One task spawning many
   - Rare in forward pass
   - Common in multi-token scenarios

5. **Event fan-in**: How many triggers does an event need?
   - High = wait for many tasks before proceeding
   - Could indicate unbalanced load

6. **PreLaunch tasks**: Check `first_tasks[]` array
   - These are enqueued at iteration start
   - Should be most of the graph for good throughput
