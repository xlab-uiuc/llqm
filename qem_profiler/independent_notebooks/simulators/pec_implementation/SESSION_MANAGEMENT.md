# IBM Runtime Session Management for PEC

## Critical Information About Sessions and Costs

### The Problem with the Original Implementation

The initial implementation had a **critical cost issue**:

```python
# ❌ BAD: Creates a NEW session for EACH PEC sample
def executor(qc: QuantumCircuit) -> float:
    with Session(service=service, backend=backend) as session:
        estimator = Estimator(mode=session)
        job = estimator.run([(qc, observable)])
        return float(job.result()[0].data.evs)

# This gets called 50+ times by PEC!
mitigated = pec.execute_with_pec(circuit, executor, num_samples=50)
```

**Cost Impact**: If PEC uses 50 samples, this creates **50 separate sessions**, each with:
- Session initialization overhead
- Separate queue wait times
- Individual billing periods

### The Fixed Implementation

```python
# ✅ GOOD: ONE session for ALL PEC samples
with Session(service=service, backend=backend) as session:
    estimator = Estimator(mode=session)
    
    def executor(qc: QuantumCircuit) -> float:
        # Reuses the session from outer scope
        job = estimator.run([(qc, observable)])
        return float(job.result()[0].data.evs)
    
    # All executions use the same session
    unmitigated = executor(circuit)
    mitigated = pec.execute_with_pec(circuit, executor, num_samples=50)

# Session closes automatically here
```

**Cost Impact**: All 50+ PEC samples run in **one session**, resulting in:
- Single session initialization
- One queue wait
- Continuous billing period (much cheaper)

## IBM Runtime Billing Model

### What You're Charged For

1. **Session Time**: Total time the session is open
   - Starts when session is created
   - Ends when session closes or times out
   
2. **Execution Time**: Actual QPU usage within the session
   - Time circuits are running on the quantum processor
   - Does NOT include queue wait time within a session

### Cost Comparison Example

Assume:
- Each circuit takes 1 second to execute
- Session overhead is 10 seconds per session
- 50 PEC samples needed

**Bad Implementation (50 sessions)**:
```
Total time = 50 × (10s overhead + 1s execution) = 550 seconds
Cost = 550 × session_rate
```

**Good Implementation (1 session)**:
```
Total time = 10s overhead + 50 × 1s execution = 60 seconds
Cost = 60 × session_rate
```

**Savings**: ~90% reduction in billable time!

## Session Lifecycle

### Opening a Session

```python
session = Session(service=service, backend=backend)
# OR using context manager (recommended)
with Session(service=service, backend=backend) as session:
    # Your code here
```

### Session Duration

Sessions have a maximum duration (typically 8 hours). For PEC:
- Most PEC runs complete in minutes
- If you need longer, consider batching

### Closing a Session

**Automatic (Recommended)**:
```python
with Session(...) as session:
    # Do work
    pass
# Session closes here automatically
```

**Manual**:
```python
session = Session(...)
try:
    # Do work
finally:
    session.close()  # Ensure cleanup
```

## Best Practices for PEC

### 1. Use Context Managers

Always use `with` statements for automatic cleanup:

```python
with Session(service=service, backend=backend) as session:
    # All PEC work here
    pass
# Guaranteed cleanup
```

### 2. Batch Multiple Circuits

If running PEC on multiple circuits, use one session:

```python
with Session(service=service, backend=backend) as session:
    estimator = Estimator(mode=session)
    
    for circuit, observable in circuit_list:
        def executor(qc):
            job = estimator.run([(qc, observable)])
            return float(job.result()[0].data.evs)
        
        result = pec.execute_with_pec(circuit, executor, ...)
        results.append(result)
```

### 3. Monitor Session Time

For long-running jobs:

```python
import time

with Session(service=service, backend=backend) as session:
    start_time = time.time()
    
    # Your PEC work
    
    elapsed = time.time() - start_time
    print(f"Session duration: {elapsed:.1f} seconds")
```

### 4. Handle Errors Gracefully

```python
with Session(service=service, backend=backend) as session:
    try:
        # PEC work
        result = pec.execute_with_pec(...)
    except Exception as e:
        print(f"Error during PEC: {e}")
        # Session still closes properly
        raise
```

## Common Mistakes to Avoid

### ❌ Creating Sessions Inside Loops

```python
# BAD: Creates multiple sessions
for circuit in circuits:
    with Session(...) as session:
        result = run_pec(circuit, session)
```

### ✅ Create Session Outside Loop

```python
# GOOD: One session for all circuits
with Session(...) as session:
    for circuit in circuits:
        result = run_pec(circuit, session)
```

### ❌ Creating Sessions in Executor

```python
# BAD: Executor creates new session each call
def executor(qc):
    with Session(...) as session:
        return run_circuit(qc, session)
```

### ✅ Pass Session to Executor

```python
# GOOD: Executor uses existing session
with Session(...) as session:
    def executor(qc):
        return run_circuit(qc, session)
    
    pec.execute_with_pec(..., executor=executor)
```

## Monitoring Costs

### Check Your Usage

1. Log into IBM Quantum Platform
2. Go to "Account" → "Usage"
3. View session time and execution time

### Estimate Costs Before Running

```python
# Estimate PEC overhead
num_samples = 50
shots_per_sample = 4096
circuit_depth = len(transpiled_circuit)

# Rough estimate: 1-2 seconds per circuit execution
estimated_time = num_samples * 2  # seconds
print(f"Estimated session time: {estimated_time} seconds")
print(f"Estimated cost: ${estimated_time * hourly_rate / 3600:.2f}")
```

## Summary

**Key Takeaway**: Always create **ONE session** for all PEC samples by:
1. Opening the session with `with Session(...) as session:`
2. Creating the estimator inside the session
3. Defining the executor function that uses the session
4. Running all PEC work within the session context
5. Letting the session close automatically

This approach can reduce costs by **90% or more** compared to creating a new session for each PEC sample.