# Understanding Mirage Task Graphs: Complete Learning Path

This document provides a roadmap for understanding task graphs from zero knowledge to expert level.

---

## Quick Start (15 minutes)

**Goal**: Understand what a task graph is and how it differs from a KNGraph.

### Read These Files (In Order)

1. **[TASK_GRAPH_WALKTHROUGH.md](TASK_GRAPH_WALKTHROUGH.md) - Parts 1-2**
   - **Time**: 5 min
   - **What you learn**:
     - What a task graph is (vs KNGraph)
     - Basic JSON structure: `all_tasks[]`, `all_events[]`, `first_tasks[]`
     - Example: minimal 2-layer linear model

2. **[example_task_graph_minimal.json](example_task_graph_minimal.json)**
   - **Time**: 5 min
   - **What you learn**:
     - Actual JSON with comments
     - How each field connects to execution
     - What threadblock IDs and offsets mean

3. **[TASK_GRAPH_VISUAL_EXAMPLES.md](TASK_GRAPH_VISUAL_EXAMPLES.md) - Example 1**
   - **Time**: 5 min
   - **What you learn**:
     - ASCII diagram of task graph
     - How tasks and events are connected
     - What triggers and dependent_events mean

---

## Intermediate (1 hour)

**Goal**: Understand the build process, optimizations, and how to read visualizations.

### Continue Reading

4. **[TASK_GRAPH_WALKTHROUGH.md](TASK_GRAPH_WALKTHROUGH.md) - Parts 3-5**
   - **What you learn**:
     - 6 transpiler passes (KNGraph → CUDA)
     - Task graph generation in detail
     - Input/output flow (Python → JSON)
     - 3 key optimizations:
       1. GCD synchronization (reduce events)
       2. Prelaunch (enqueue tasks upfront)
       3. Variant deduplication (reuse kernels)

5. **[TASK_GRAPH_VISUAL_EXAMPLES.md](TASK_GRAPH_VISUAL_EXAMPLES.md) - Examples 2-5**
   - **What you learn**:
     - How attention layers expand to many tasks
     - How Gate MLPs create task chains
     - Multi-GPU task graphs
     - How to read real Graphviz visualizations

---

## Advanced (1.5 hours)

**Goal**: Understand internal details, build your own analysis tools, debug task graphs.

### Deep Dive

6. **[TASK_GRAPH_WALKTHROUGH.md](TASK_GRAPH_WALKTHROUGH.md) - Parts 6-7**
   - **What you learn**:
     - Key files and line numbers for each concept
     - Full end-to-end flow summary

7. **Source Code References**
   - `src/kernel/runtime.cc` line 1283: `Graph::generate_task_graph()`
   - `src/kernel/runtime.cc` line 222: `register_mugraph()` (core transformation)
   - `src/kernel/runtime.cc` line 276: `dfs_create_events_add_tasks()` (GCD sync)
   - `src/kernel/runtime.cc` line 462: Prelaunch optimization
   - `include/mirage/persistent_kernel/runtime_header.h` line 185: `FullTaskDesc` struct
   - `scripts/display_task_graph.py` line 59: Visualization script

8. **Hands-On: Generate & Visualize**
   - Goal: Run `demo/qwen3/demo.py --use-mirage` to generate actual task graphs
   - Expected output:
     - `task_graph_0.json` (the task graph)
     - `kernel_0.cu` (the CUDA kernel code)
     - `task_graph_0.dot` (Graphviz visualization)

---

## Learning Sequence: What Each File Teaches

| File | Duration | Key Concepts | Difficulty |
|------|----------|--------------|-----------|
| TASK_GRAPH_WALKTHROUGH.md (Part 1-2) | 5 min | Graph structure, JSON format | ⭐ Easy |
| example_task_graph_minimal.json | 5 min | Concrete JSON example | ⭐ Easy |
| TASK_GRAPH_VISUAL_EXAMPLES.md (Ex 1) | 5 min | ASCII diagrams, Graphviz | ⭐ Easy |
| TASK_GRAPH_WALKTHROUGH.md (Part 3-4) | 20 min | Build process, transpilation | ⭐⭐ Medium |
| TASK_GRAPH_VISUAL_EXAMPLES.md (Ex 2-5) | 25 min | Complex graphs, multi-GPU | ⭐⭐ Medium |
| TASK_GRAPH_WALKTHROUGH.md (Part 5-7) | 15 min | Optimizations, source code pointers | ⭐⭐⭐ Hard |
| Source code exploration | 30+ min | Internal implementation | ⭐⭐⭐ Hard |

---

## Test Your Understanding

### Easy (After Quick Start)
- [ ] What is the difference between KNGraph and Task Graph?
- [ ] What does `trigger_event` mean in a task?
- [ ] What does `dependent_event` mean?
- [ ] Name 2 fields in a `FullTaskDesc` struct

### Medium (After Intermediate)
- [ ] How many tasks are created for a linear layer with grid_dim=(8, 2, 1)?
- [ ] Why might a task graph have fewer events than tasks?
- [ ] What is the GCD synchronization optimization?
- [ ] What is the prelaunch optimization?

### Hard (After Advanced)
- [ ] Explain why a producer with grid_dim=4 and consumer with grid_dim=2 might only need 2 sync events, not 4.
- [ ] Trace through the code: how does `register_mugraph()` decide how many tasks to create?
- [ ] How does the JSON task graph connect to runtime execution?
- [ ] What would change in the task graph if you used grid_dim=(1, 1, 1) instead of (8, 1, 1)?

---

## Key Insights (Summary)

### What is a Task Graph?
A **task graph** is a DAG (directed acyclic graph) that describes:
- **Nodes**: GPU kernel invocations (`FullTaskDesc` tasks)
- **Edges**: Synchronization between tasks (`EventDesc` events)

It answers: **"In what order should these kernels run?"**

### Why Task Graphs Exist
- **KNGraph** answers "What kernels should I generate?"
- **Task Graph** answers "How do I schedule them on the GPU?"

### The Key Optimizations

| Optimization | Problem | Solution | Impact |
|--------------|---------|----------|--------|
| **GCD Sync** | Too many sync events | Group threadblocks by GCD | Fewer events, less overhead |
| **Prelaunch** | Central dispatcher latency | Enqueue all tasks upfront | 10-100x lower latency |
| **Variant Dedup** | Code bloat | One CUDA binary per unique shape | Smaller final kernel |

### The Minimal Model
```
Input: KNGraph (operators + shapes)
  ↓
Transpiler (6 passes)
  ↓
Output: CUDA kernels + Task Graph JSON
  ↓
Persistent Kernel Runtime (executes forever)
```

---

## Common Questions Answered

### Q: Why are there 2 events for 2 threadblocks, not 4?
**A:** GCD synchronization. If both producer and consumer have grid_dim=2, they're partitioned the same way. You only need events at the boundaries (2 events), not between every pair of threadblocks.

### Q: What does "prelaunch" mean?
**A:** All tasks are enqueued into worker queues at the start of each iteration. Workers check: "Is my `dependent_event` counter == 0?" If yes, execute. If no, yield/spin. This eliminates central dispatcher overhead.

### Q: Why does a task have both `trigger_event` and `dependent_event`?
**A:**
- `dependent_event`: "I wait for THIS event before I run"
- `trigger_event`: "When I finish, I signal THIS event (decrement its trigger counter)"

This allows flexible synchronization: many tasks can trigger one event, and one event can unblock many tasks.

### Q: How many CUDA kernels are in the final .so?
**A:** One per unique (task_type, variant_id) pair. E.g., if you have 100 linear tasks but only 3 unique shapes, there are only 3 CUDA kernels in memory (each called ~33 times).

### Q: Can I modify the task graph after generation?
**A:** Generally no. It's pre-computed at compile time. Runtime only reads and executes it.

---

## File Organization

```
/scratch/general/vast/u1418973/mirage/

# Documentation (newly created)
├─ README_TASK_GRAPH_LEARNING.md        ← YOU ARE HERE
├─ TASK_GRAPH_WALKTHROUGH.md             ← Main teaching guide (7 parts)
├─ TASK_GRAPH_VISUAL_EXAMPLES.md         ← ASCII diagrams + Graphviz examples
├─ example_task_graph_minimal.json       ← Concrete JSON with annotations
├─ TASK_GRAPH_LEARNING_PATH.md           ← This file
│
# Core implementation
├─ src/kernel/runtime.cc                 ← Task graph generation (register_mugraph, etc.)
├─ include/mirage/persistent_kernel/runtime_header.h ← FullTaskDesc, EventDesc structs
├─ include/mirage/kernel/graph.h         ← KNGraph class
├─ scripts/display_task_graph.py         ← Visualization script
│
# Demo to try yourself
├─ demo/qwen3/demo.py                    ← Run with --use-mirage to generate task graphs
│
# Tests
├─ tests/python/test_tensor_program.py   ← Smaller examples for testing
```

---

## Next Steps

### Option A: Understand Existing Code
1. Read TASK_GRAPH_WALKTHROUGH.md Part 6
2. Open `src/kernel/runtime.cc` at line 1283
3. Trace through `register_mugraph()` step by step
4. Check how tasks are expanded (line 367-422)

### Option B: Generate Real Task Graphs
1. Install Mirage: `python3 -m pip install -e .` (takes ~10 min first time)
2. Run: `python3 demo/qwen3/demo.py --use-mirage`
3. Outputs: `task_graph_0.json`, `kernel_0.cu`
4. Visualize: `python3 scripts/display_task_graph.py task_graph_0.json`
5. Read the JSON in detail, compare to `example_task_graph_minimal.json`

### Option C: Modify and Experiment
1. Create a simple model builder script
2. Generate task graphs for different grid_dims
3. Compare the JSON output
4. Visualize with Graphviz
5. Observe how GCD sync reduces events

---

## Glossary

| Term | Definition |
|------|-----------|
| **KNGraph** | Kernel-level graph; nodes are GPU kernels, edges are tensors |
| **TBGraph** | Threadblock-level graph; nodes are ops within a threadblock |
| **Task Graph** | Runtime scheduling graph; nodes are kernel invocations, edges are sync events |
| **FullTaskDesc** | C++ struct describing a single GPU kernel invocation (task) |
| **EventDesc** | C++ struct describing a synchronization point (event) |
| **GCD Sync** | Optimization: reduce sync events by computing GCD of grid dimensions |
| **Prelaunch** | Optimization: enqueue all tasks upfront, check event counters at runtime |
| **Variant ID** | Unique identifier for a CUDA kernel shape; multiple tasks can share one variant |
| **Threadblock** | A CUDA execution block (grid point); multiple per kernel invocation |
| **bid** | Block ID; (bid.x, bid.y, bid.z) is the threadblock index |

---

## Recommended Reading Order (Personalized)

**If you have 15 min:**
- TASK_GRAPH_WALKTHROUGH.md (Part 1-2)
- example_task_graph_minimal.json
- TASK_GRAPH_VISUAL_EXAMPLES.md (Example 1)

**If you have 1 hour:**
- All of TASK_GRAPH_WALKTHROUGH.md
- TASK_GRAPH_VISUAL_EXAMPLES.md (Examples 1-3)
- Skim `src/kernel/runtime.cc` lines 1283-1317

**If you have 2+ hours:**
- All files above
- Read `src/kernel/runtime.cc` lines 222-481 carefully
- Open `include/mirage/persistent_kernel/runtime_header.h` and study struct definitions
- Try to generate a real task graph (requires installation)

---

## Feedback & Questions

If something is unclear, you can:
1. Check the glossary above
2. Re-read the relevant section with fresh eyes
3. Look at example_task_graph_minimal.json for concrete examples
4. Trace through source code at the line numbers provided
5. Ask for clarification (the docs can be improved!)

---

**Last Updated**: March 2026
**Files Covered**: 4 markdown docs + 1 JSON example
**Total Learning Time**: 2-3 hours for full understanding
