"""
Preprocessing components for LLQM.

Preprocessing consists of the following steps:

1. Layout selection - Based on circuit and backend, select an ideal layout to maximize fidelity
2. QEM Technique selection - Based on circuit/workload, backend, and noise model, select the best QEM technique to maximize fidelity
3. Task decomposition - Decompose workload into quantum and classical subtasks that can be queued and executed via the executor
"""