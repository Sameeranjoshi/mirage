# Mirage Task Graph: Complete End-to-End Walkthrough

This document shows **actual task graph examples** with step-by-step explanations of how they're built and visualized.

---

## Part 1: Minimal Task Graph Example (Synthetic)

Let's start with the **simplest possible task graph**: two linear layers in sequence.

### Step 0: Starting State (No Task Graph)

User writes:
```python
mpk.linear_layer(input=x, weight=w1, output=y1, grid_dim=(2,1,1), block_dim=(128,1,1))
mpk.linear_layer(input=y1, weight=w2, output=y2, grid_dim=(2,1,1), block_dim=(128,1,1))
```

This creates a **KNGraph** with 2 operators (nodes):
```
KNGraph:
  x ─────────┐
  w1 ────────► KN_CUSTOMIZED_OP(linear) ──► y1
              └────────────────────────────────┐
                                               │
  y1 ────────┐                                 │
  w2 ────────► KN_CUSTOMIZED_OP(linear) ──────► y2
```

At this point, there is **NO task graph yet** — just a DAG of kernel operators.

---

### Step 1: Task Graph Generation Starts

Entry point: `Graph::generate_task_graph(num_gpus=1, my_gpu_id=0)`

File: `src/kernel/runtime.cc` line 1283

```
Input:    KNGraph with 2 operators
          Each operator configured with grid_dim=(2,1,1)

Output:   all_tasks[], all_events[], first_tasks[]
```

### Step 2: Insert Begin Sentinel

**Code** (line 235-242):
```cpp
all_events.push_back(EventDesc(EVENT_LAUNCH_DEPENDENT_TASKS, 1, 0, 0));
FullTaskDesc begin_task(TASK_BEGIN_TASK_GRAPH, 0);
begin_task.trigger_event = get_event_id(0, all_events.size(), false);  // triggers event[0]
all_tasks.push_back(begin_task);
all_events.push_back(EventDesc(EVENT_EMPTY, 1, 0, 0));
```

**Result so far**:
```
all_tasks[0]:     TASK_TERMINATE (always present, waits for termination event)
all_tasks[1]:     TASK_BEGIN_TASK_GRAPH (fires event[1])

all_events[0]:    EVENT_TERMINATION
all_events[1]:    EVENT_LAUNCH_DEPENDENT_TASKS (fired by task[1], triggers actual work)
```

### Step 3: Expand First Operator (linear_layer 1) to Per-Threadblock Tasks

The first linear layer has `grid_dim=(2,1,1)`, meaning **2 threadblocks along x-dimension**.

**Code** (line 367-422):
```cpp
for (bid.x = 0; bid.x < 2; bid.x++)  {
  for (bid.y = 0; bid.y < 1; bid.y++) {
    for (bid.z = 0; bid.z < 1; bid.z++) {
      FullTaskDesc task(TASK_LINEAR_SM100, variant_id=0);
      task.trigger_event = create_or_get_event(...);  // fires when done
      task.dependent_event = event[1];                // waits for event[1]
      task.inputs[0] = tensor_desc(x, slice_by_bid);  // slice x by bid.x
      task.inputs[1] = tensor_desc(w1, slice_by_bid);
      task.outputs[0] = tensor_desc(y1, slice_by_bid);
      all_tasks.push_back(task);
    }
  }
}
```

**Result**:
```
all_tasks[2]:     TASK_LINEAR_SM100, bid=(0,0,0), depends on event[1], fires event[2]
all_tasks[3]:     TASK_LINEAR_SM100, bid=(1,0,0), depends on event[1], fires event[2]

all_events[2]:    EVENT_EMPTY (num_triggers=2, waits for 2 linear tasks to finish)
```

Note: Both tasks fire the **same event** (event[2]) because they complete the same logical stage.

### Step 4: Expansion with GCD Synchronization Optimization

Now the **second linear layer** has `grid_dim=(2,1,1)` as well, same as the first.

Producer grid_dim: (2, 1, 1)
Consumer grid_dim: (2, 1, 1)
GCD: (gcd(2,2), gcd(1,1), gcd(1,1)) = **(2, 1, 1)** → **2 events** (same as grid size)

This means tasks are grouped by their block ID. Task[2] (bid=(0,0,0)) must complete before Task[4] (bid=(0,0,0)) starts.

**Code** (dfs_create_events_add_tasks, line 276):
```cpp
// Compute minimum synchronization needed
int event_dims[MAX_TENSOR_DIMS];
for (int d = 0; d < MAX_TENSOR_DIMS; d++) {
  event_dims[d] = std::gcd(producer_partition[d], consumer_partition[d]);
}
// Result: event_dims = (2, 1, 1) → create (2-1)*(1-1)*(1-1) + 1 = 2 events
```

**Result**:
```
all_tasks[4]:     TASK_LINEAR_SM100, bid=(0,0,0), depends on event[2], fires event[3]
all_tasks[5]:     TASK_LINEAR_SM100, bid=(1,0,0), depends on event[3], fires event[4]

all_events[3]:    EVENT_EMPTY (num_triggers=1, for bid=0)
all_events[4]:    EVENT_EMPTY (num_triggers=1, for bid=1)
```

### Step 5: Prelaunch Optimization

**Before prelaunch**:
- Events launch tasks when they fire
- Central dispatcher model (overhead)

**After prelaunch** (line 462-480):
```cpp
// Convert all EVENT_LAUNCH_TASKS to EVENT_EMPTY
// Move tasks to worker queues upfront
for (e in all_events) {
  if (e.event_type == EVENT_LAUNCH_TASKS) {
    e.event_type = EVENT_EMPTY;  // No-op
    // Tasks in this range now check: is my dependent_event counter == 0?
  }
}
// All tasks added to first_tasks list
```

**Result**:
```
first_tasks: [2, 3, 4, 5]   // All 4 linear tasks enqueued upfront
```

Workers at runtime:
```
for each SM:
  while true:
    task = pick_next_task_from_queue()
    while task.dependent_event_counter > 0:
      spin/yield  // Wait for event counter
    execute(task)
    decrement_event_counters_for_triggered_events(task.trigger_event)
```

### Step 6: Full Task Graph (Minimal Example)

```json
{
  "all_tasks": [
    {
      "task_type": 0,
      "variant_id": 0,
      "trigger_event": 0,
      "dependent_event": -1,
      "inputs": [],
      "outputs": []
    },
    {
      "task_type": 10,
      "variant_id": 0,
      "trigger_event": 1,
      "dependent_event": -1,
      "inputs": [],
      "outputs": []
    },
    {
      "task_type": 230,
      "variant_id": 0,
      "trigger_event": 2,
      "dependent_event": 1,
      "inputs": [
        {
          "base_ptr": "input_x",
          "offset": 0,
          "data_type": 941,
          "dims": [8, 2048],
          "strides": [2048, 1]
        },
        {
          "base_ptr": "weight_w1",
          "offset": 0,
          "data_type": 941,
          "dims": [4096, 2048],
          "strides": [2048, 1]
        }
      ],
      "outputs": [
        {
          "base_ptr": "output_y1",
          "offset": 0,
          "data_type": 941,
          "dims": [8, 4096],
          "strides": [4096, 1]
        }
      ]
    },
    {
      "task_type": 230,
      "variant_id": 0,
      "trigger_event": 2,
      "dependent_event": 1,
      "inputs": [
        {
          "base_ptr": "input_x",
          "offset": 4096,
          "data_type": 941,
          "dims": [8, 2048],
          "strides": [2048, 1]
        },
        {
          "base_ptr": "weight_w1",
          "offset": 4096,
          "data_type": 941,
          "dims": [4096, 2048],
          "strides": [2048, 1]
        }
      ],
      "outputs": [
        {
          "base_ptr": "output_y1",
          "offset": 4096,
          "data_type": 941,
          "dims": [8, 4096],
          "strides": [4096, 1]
        }
      ]
    },
    {
      "task_type": 230,
      "variant_id": 0,
      "trigger_event": 3,
      "dependent_event": 2,
      "inputs": [
        {
          "base_ptr": "output_y1",
          "offset": 0,
          "data_type": 941,
          "dims": [8, 4096],
          "strides": [4096, 1]
        },
        {
          "base_ptr": "weight_w2",
          "offset": 0,
          "data_type": 941,
          "dims": [8192, 4096],
          "strides": [4096, 1]
        }
      ],
      "outputs": [
        {
          "base_ptr": "output_y2",
          "offset": 0,
          "data_type": 941,
          "dims": [8, 8192],
          "strides": [8192, 1]
        }
      ]
    },
    {
      "task_type": 230,
      "variant_id": 0,
      "trigger_event": 4,
      "dependent_event": 3,
      "inputs": [
        {
          "base_ptr": "output_y1",
          "offset": 4096,
          "data_type": 941,
          "dims": [8, 4096],
          "strides": [4096, 1]
        },
        {
          "base_ptr": "weight_w2",
          "offset": 4096,
          "data_type": 941,
          "dims": [8192, 4096],
          "strides": [4096, 1]
        }
      ],
      "outputs": [
        {
          "base_ptr": "output_y2",
          "offset": 4096,
          "data_type": 941,
          "dims": [8, 8192],
          "strides": [8192, 1]
        }
      ]
    }
  ],
  "all_events": [
    {
      "event_type": 911,
      "num_triggers": 1,
      "first_task_id": 0,
      "last_task_id": 0
    },
    {
      "event_type": 903,
      "num_triggers": 1,
      "first_task_id": 1,
      "last_task_id": 1
    },
    {
      "event_type": 900,
      "num_triggers": 2,
      "first_task_id": -1,
      "last_task_id": -1
    },
    {
      "event_type": 900,
      "num_triggers": 1,
      "first_task_id": -1,
      "last_task_id": -1
    },
    {
      "event_type": 900,
      "num_triggers": 1,
      "first_task_id": -1,
      "last_task_id": -1
    },
    {
      "event_type": 910,
      "num_triggers": 2,
      "first_task_id": -1,
      "last_task_id": -1
    }
  ],
  "first_tasks": [2, 3, 4, 5]
}
```

---

## Part 2: Understanding the JSON Structure (Field Reference)

### Task Type Constants

File: `include/mirage/persistent_kernel/runtime_header.h` lines 81-151

```cpp
enum TaskType {
  TASK_TERMINATE = 0,
  TASK_BEGIN_TASK_GRAPH = 10,

  // Compute kernels (100-149)
  TASK_EMBEDDING = 100,
  TASK_RMS_NORM = 101,
  TASK_ATTENTION_1 = 102,
  TASK_ATTENTION_2 = 103,
  TASK_LINEAR = 104,
  TASK_SILU_MUL = 105,
  TASK_GATE_MLP = 106,
  ...

  // Hopper (H100) kernels (150-198)
  TASK_LINEAR_HOPPER = 150,
  TASK_PAGED_ATTENTION_HOPPER = 151,
  ...

  // SM100 (Blackwell) kernels (230-298)
  TASK_LINEAR_SM100 = 230,
  TASK_GATE_MLP_SM100 = 231,
  ...

  // Multi-GPU (300-349)
  TASK_NVSHMEM_ALLGATHER_STRIDED_PUT = 300,
  TASK_NVSHMEM_TILE_ALLREDUCE = 301,
  ...
};
```

### Event Type Constants

```cpp
enum EventType {
  EVENT_EMPTY = 900,                      // No-op (placeholder)
  EVENT_LAUNCH_TASKS = 901,               // Launch a range of tasks (rarely used after prelaunch)
  EVENT_LAUNCH_MASSIVE_TASKS = 902,       // Same but for 8+ tasks
  EVENT_LAUNCH_DEPENDENT_TASKS = 903,     // Launch tasks with dependencies
  EVENT_END_OF_TASK_GRAPH = 910,          // Marks one inference iteration done
  EVENT_TERMINATION = 911,                // Global termination signal
};
```

### Data Type Constants (from include/mirage/type.h)

```cpp
enum DataType {
  DT_float16 = 940,
  DT_bfloat16 = 941,
  DT_float32 = 950,
  DT_int64 = 965,
  ...
};
```

---

## Part 3: Graphviz Visualization

The `display_task_graph.py` script converts the JSON to a Graphviz DAG.

### Minimal Example Visualization

For the 2-layer linear example above:

```
graph_0.dot:

digraph TaskGraph {
  rankdir=TB;

  # Nodes (boxes for tasks, diamonds for events)
  task_0 [label="T0: TERMINATE\nid=0"];
  task_1 [label="T1: BEGIN_TG\nid=1"];
  task_2 [label="T2: LINEAR_SM100\nbid=(0,0)\nid=2"];
  task_3 [label="T3: LINEAR_SM100\nbid=(1,0)\nid=3"];
  task_4 [label="T4: LINEAR_SM100\nbid=(0,0)\nid=4"];
  task_5 [label="T5: LINEAR_SM100\nbid=(1,0)\nid=5"];

  event_0 [label="E0: TERMINATION", shape=diamond];
  event_1 [label="E1: LAUNCH_DEP", shape=diamond];
  event_2 [label="E2: EMPTY\nnum_triggers=2", shape=diamond];
  event_3 [label="E3: EMPTY\nnum_triggers=1", shape=diamond];
  event_4 [label="E4: EMPTY\nnum_triggers=1", shape=diamond];
  event_5 [label="E5: END_OF_TG\nnum_triggers=2", shape=diamond];

  # Edges (task depends on event)
  task_1 -> event_1 [label="triggers"];
  task_2 -> event_2 [label="triggers"];
  task_3 -> event_2 [label="triggers"];
  task_4 -> event_3 [label="triggers"];
  task_5 -> event_4 [label="triggers"];

  event_1 -> task_2 [label="waits"];
  event_1 -> task_3 [label="waits"];
  event_2 -> task_4 [label="waits"];
  event_3 -> task_5 [label="waits"];

  event_2 -> event_5 [label="contributes"];
  event_4 -> event_5 [label="contributes"];
  event_5 -> task_0 [label="triggers"];
  event_0 -> task_0 [label="waits"];
}
```

**Visual representation** (simplified):
```
                  task_1 (BEGIN)
                      |
                      v
                   event_1
                    /  \
                   /    \
              task_2   task_3 (parallel: wait for event_1)
                 |        |
                 v        v
              event_2 (waits for 2 tasks)
                |
                v
              task_4 or task_5 (proceed when event_2 fires)
                 |        |
                 v        v
              event_3  event_4
                 \      /
                  \    /
                   event_5 (END_OF_TG)
                      |
                      v
                   task_0 (TERMINATE)
```

### What the Display Script Does

File: `scripts/display_task_graph.py` lines 59-104

```python
def display_task_graph(json_path):
    # 1. Parse JSON
    with open(json_path) as f:
        task_graph = json.load(f)

    # 2. Create Graphviz DOT
    dot = Digraph("TaskGraph")

    # 3. Add task nodes
    for i, task in enumerate(task_graph['all_tasks']):
        label = f"T{i}: {task_type_to_name(task['task_type'])}"
        dot.node(f"task_{i}", label=label, shape="box")

    # 4. Add event nodes
    for i, event in enumerate(task_graph['all_events']):
        label = f"E{i}: {event_type_to_name(event['event_type'])}\nnum_triggers={event['num_triggers']}"
        dot.node(f"event_{i}", label=label, shape="diamond")

    # 5. Add edges (task → event triggered, event → task depended)
    for i, task in enumerate(task_graph['all_tasks']):
        trigger_event = task['trigger_event']
        if trigger_event >= 0:
            dot.edge(f"task_{i}", f"event_{trigger_event}", label="triggers")

    for i, task in enumerate(task_graph['all_tasks']):
        dep_event = task['dependent_event']
        if dep_event >= 0:
            dot.edge(f"event_{dep_event}", f"task_{i}", label="waits")

    # 6. Render to DOT file and open with xdot
    dot.render(json_path.replace('.json', '.dot'))
    subprocess.run(['xdot', json_path.replace('.json', '.dot')])
```

---

## Part 4: Real-World Example with Attention

Here's what happens when you add **paged attention** (more complex):

### Python Code
```python
mpk.paged_attention_layer(
    q=query, k_cache=k_cache, v_cache=v_cache,
    page_indices=page_indices,
    output=attn_out,
    grid_dim=(16, 1, 1),
    block_dim=(128, 1, 1),
)
```

### Task Graph Changes

**Grid dim is (16, 1, 1)** → 16 threadblocks

Each attention task stores extra metadata:

```json
{
  "task_type": 151,  // TASK_PAGED_ATTENTION_HOPPER
  "variant_id": 5,
  "task_metadata": {
    "request_id": 0,       // which request this task serves
    "kv_idx": 42,          // which KV cache block to use
    "merge_task_offset": 8 // which merge task collects partial results
  },
  "trigger_event": 10,
  "dependent_event": 7,
  "inputs": [...],
  "outputs": [...]
}
```

Then **merge tasks** aggregate partial results:

```json
{
  "task_type": 152,  // TASK_PAGED_ATTENTION_MERGE
  "variant_id": 0,
  "trigger_event": 11,
  "dependent_event": 10,
  "inputs": [
    // partial attention outputs from all 16 attention tasks
  ],
  "outputs": [
    // final attention output
  ]
}
```

**Task graph shape**:
```
event_N (fires when input ready)
  ↓
[16 attention tasks (bid=0..15), all wait for event_N]
  ↓ (each triggers event_N+1)
event_N+1 (num_triggers=16)
  ↓
[1 merge task]
  ↓
event_N+2 (END_OF_TG or next stage)
```

---

## Part 5: Optimization Examples

### 1. GCD Synchronization (Why Different Grid Dims Matter)

**Scenario A: Same grid dims**
```
Producer: grid_dim=(4, 2, 1)
Consumer: grid_dim=(4, 2, 1)
GCD: (4, 2, 1)
Events needed: 4 * 2 * 1 = 8 (one per threadblock)
```

**Scenario B: Different grid dims**
```
Producer: grid_dim=(4, 1, 1)  (4 tasks)
Consumer: grid_dim=(2, 1, 1)  (2 tasks)
GCD: (2, 1, 1)
Events needed: 2 (not 4!)

Grouping:
  Event_A: tasks 0,1 (producer) → fires → tasks 0,2 (consumer)
  Event_B: tasks 2,3 (producer) → fires → tasks 1,3 (consumer)
```

**Why this matters**: If producer=256 and consumer=1, you don't need 256 events. You only need 1 event (GCD=1).

### 2. Prelaunch Optimization

**Without prelaunch** (old):
```
Iteration 1:
  task_1 finishes → fires event_1 → dispatcher launches [task_2, task_3]
  task_2 finishes → fires event_2 → dispatcher launches [task_4, task_5]
  ...
  Cost: N events, N dispatcher invocations
```

**With prelaunch** (new):
```
Iteration 1:
  All tasks enqueued upfront: [task_2, task_3, task_4, task_5, ...]
  SM0: picks task_2, checks: is event_2 counter == 0? No (still 2). Yields.
  SM1: picks task_3, checks: is event_2 counter == 0? No (still 1). Yields.
  task_1 finishes → decrements event_2 counter to 0
  SM0: checks event_2 counter again. Yes! Executes task_2.

  Cost: 0 dispatcher invocations, just counter decrements
  Benefit: 10-100x lower latency between tasks
```

### 3. Variant ID Deduplication

If you write:
```python
for i in range(3):
    mpk.linear_layer(input=x[i], weight=w[i], output=y[i], grid_dim=(...), ...)
```

And all 3 have the **same shape**, they all get **variant_id=0**:
```
Task[2]: TASK_LINEAR_SM100, variant_id=0
Task[3]: TASK_LINEAR_SM100, variant_id=0
Task[4]: TASK_LINEAR_SM100, variant_id=0
```

Same CUDA kernel is invoked 3 times. **No code duplication.**

If one has different shape:
```python
mpk.linear_layer(input=x[0], weight=w[0], output=y[0], grid_dim=(2,1,1), ...)  # shape A
mpk.linear_layer(input=x[1], weight=w[1], output=y[1], grid_dim=(4,1,1), ...)  # shape B
mpk.linear_layer(input=x[2], weight=w[2], output=y[2], grid_dim=(2,1,1), ...)  # shape A again
```

```
Task[2]: TASK_LINEAR_SM100, variant_id=0  (shape A)
Task[3]: TASK_LINEAR_SM100, variant_id=1  (shape B, new CUDA code)
Task[4]: TASK_LINEAR_SM100, variant_id=0  (shape A, reuse existing)
```

---

## Part 6: Key Files for Debugging / Understanding

When you generate a task graph, here's where to look:

| Want to know | Look here |
|--------------|-----------|
| Task structure | `include/mirage/persistent_kernel/runtime_header.h` line 185 (`struct FullTaskDesc`) |
| Event structure | Same file, line 174 (`struct EventDesc`) |
| How tasks are created | `src/kernel/runtime.cc` line 367-422 (task expansion loop) |
| How events sync | Same file, line 276-344 (GCD computation) |
| Prelaunch opt | Same file, line 462-480 |
| JSON serialization | `src/kernel/runtime.cc` line 540-1281 (`print_task_graph()`) |
| Visualization | `scripts/display_task_graph.py` |
| Full build flow | `Graph::generate_task_graph()` line 1283 |

---

## Part 7: Summary Flowchart

```
User Python Code
  (mpk.linear_layer, mpk.attention_layer, etc.)

  ↓

KNGraph created (2 operators: input, compute, output)

  ↓

generate_task_graph(num_gpus, my_gpu_id)
  ├─ Step 1: Insert BEGIN_TASK_GRAPH sentinel
  ├─ Step 2: For each operator, expand per-threadblock
  │  └─ Create (grid.x * grid.y * grid.z) FullTaskDesc entries
  ├─ Step 3: Compute GCD-based sync events
  │  └─ Creates EventDesc[] for inter-operator synchronization
  ├─ Step 4: Prelaunch optimization
  │  └─ Move all launchable tasks to first_tasks[] array
  └─ Step 5: Sanity check & return

  ↓

JSON serialization: all_tasks[], all_events[], first_tasks[]

  ↓

Graphviz visualization (optional)

  ↓

Persistent kernel runtime execution
```

---

## Conclusion

The task graph is the **bridge** between:
- **What to compute** (KNGraph operators)
- **How to schedule it** (Tasks, events, threadblocks, queuing)

The key optimizations are:
1. **GCD synchronization**: Reduce events by grouping threadblocks
2. **Prelaunch**: Enqueue all tasks upfront, let them check event counters
3. **Variant deduplication**: One CUDA kernel per unique shape, reused across tasks

The JSON format is simple: arrays of tasks + events + first-tasks. Everything else follows from the dependencies.
