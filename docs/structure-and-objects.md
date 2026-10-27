# Structure and objects

This is a transcription of the handwritten WIP. Headings, lists, spelling, and punctuation have been normalized for readability; the design and its open questions are preserved. Page references follow the original. Square-bracketed notes identify transcription annotations, not proposed design changes.

## Initialization and Input from users:

LLQM Master Class/Object initializes all modules and opens the interface for the outside world.
The user input (from arbitrary frontend) needs to be converted into a LLQM quantum application, which can be executed on arbitrary frontends.

### LLQM Master Object / Class
[Handles all steps!]

- Controls all objects and exposes **interfaces** to connect to the outside world.
- Sets up the **Logging Object**.
- Builds a **Config Object**.
- Acts as a continuous listener for new requests (on the **interface**).
- Creates a **Job Context** on a new application request.
- The current [motivational-experiments-script](../qem_profiler/scripts/experiments/motivational_exp.py) serves as a early version of this.

### User interface
[Step 1]

The user gives an input application along with constraints (fidelity, resource), represented by an **Application Object**.

### Application Object
[Step 1 & 2]

- Type comes from the **Classifier** if the user does not provide the type.
- Frontend-agnostic object.
- Supported adapters: currently Qiskit and OpenQASM.
- After user input, use the classifier to populate:
  - Application type.
  - Ranked order of techniques, hardware, etc.
  - Any information that could be useful from circuit structure, application type, etc.

### Classifier Class/Object
[Step 2]

- Takes the inputs supplied by the user, and augments the application object with new information based on the circuit structure and any other information supplied.
- It can also provide a confidence level with a classification.
- The classification methods can be configurable.

### Job / JobContext Class/Object
[Handles all steps!]

- Created by LLQM Master once the application has been established.
- Each Job owns the application execution, constraints, selected plan, tasks, usage, attempts and final outcome.
- Also keeps track of what happened when that application was under certain conditions/constraints => helps running multiple iterations.
- Outcome => completed, failed, cancelled and infeasible.

---

## Backends Abstraction
[Intermediary step needed for Step 3]

Need a classical and quantum backend abstraction.
Classical backend doesn't need to be chosen at this instance but preferred quantum backend(s) is needed to make further pipeline decisions.

### Backend Class / Objects

- Classical backend: default is localhost.
- Quantum backend: default is Aer.
- There will be endpoint for fetch backend properties and other related information.
- A backend can be both classical and quantum if it has both hardware and handles both types of computations.
  - Workflow orchestrators (like QFw, Qiskit, Cirq) which handle task execution from their own side on real hardware handle both quantum and classical computation.
- Backend types will define configuration, with defaults.
- Each backend will have execution interface to submit a task (exposed to the outside world).
- It will create a separate thread to wait for the result (without blocking).
- Result return to the calling **Executor Class** handler.

---

## Decision Making
[Step 3]

Here the **Preprocessor Class** will be invoked to setup the computational tasks along with decision making tasks.
The initial preprocessor task is created by LLQM Master after establishing an application task. Subsequent tasks will be created as the computation proceeds and postprocessor gets intermediate outputs to proceed down the computation pipeline.

### Preprocessor Class / Object

- Creates execution tasks to add to the queue, going back and forth with handlers on output.
- Uses a **Task Abstraction / Class**.
- Decisions:
  - Quantum Hardware Layout selection
  - Mitigation / Algorithmic technique selection
  - Configuration selection (algorithmic variables, shot count etc.)
  - Independent typed-tasks decomposition for creating DAG of tasks.
  - Predicting and providing resource estimates for provisioning.
- Create a *layout-selection task* and push it to the classical backend queue.
  - Call back to the technique-configuration-selection handler.
- Can create a *selection task* if intensive.
  - The pipeline of the selected technique is invoked.
- Can create a *task-decompositon and resource-estimation task* by the algorithm's implementations depending on need, subjective to the algorithmic implementation.

The technique is selected from the supported techniques, once selected, its pipeline function is invoked as
the first task.

---

## Technique pipeline and Tasks
[Step 3]

The supported algorithms and techniques lie in the Technique Class and they can create an arbitrary type of computation task => hence need a **Task Abstraction**.

### Technique Class

- Supported techniques are fetched from config.
- Invoke the selected technique's pipeline.
- Each algorithmic phase will create its own set of independent tasks.
  - Tasks

The task / result flow shown in the notes is:

- Only ready tasks goes to the **Task Queue**.
- Independent tasks can run independently once its required inputs are available.
- The task graph can expand when intermediate results determine later work.
- The task executes and sends its result to the **Results Queue**.
- The **Post-Processor** collects the result and invokes the respective algorithmic handler.
- The handler creates a new task.

### Task Class / Object (Abstraction)

- The task contains its job, operation, required inputs, outputs, dependencies and resource requirements.
- Each created task, along with its resource requirement, goes to a hardware-specific task queue.
- The **Pre-Schedule Planner** polls these queues and sends the task for execution.
- Results after execution go into the results queue.
- The **Post-processor** picks and processes the results, then invokes the respective downstream task.

---

## Task queues, drift gate, planner
[Step 4, 5, 6]

### Task Queues (Objects)
[Step 4]

- Requirement-specific (hardware-specific) task queues.
- The **Pre-Schedule Planner** polls on the queues.
- A **Drift Gate** sits/polls on the QPU queue.

### Drift Gate Class
[Step 5]

- Continuously polls the QPU queue and looks for artifact validity (freshness).
- If the temporal validity is close to expiration, then sends invokes the **Pre-Processor** to refresh artifacts and try to minimize the decisions/artifacts to update.
- A layout change can invalidate a noise model and every task derived from it; refreshing only the queued circuit would leave inconsistent state.
- Retain valid independent work, and associate results with a plan version so late results from superseded work are not silently merged.
- Make drift handling a pluggable policy with bounded refresh/replan attempts and budget checks.

### Pre-schedule Planner Class / Object
[Step 6]

- Polls the task queues.
- Applies the policy, then invokes the respective backends.
- Policy note: polling and time-slicing policy.
- For scheduling, this can provide the guidelines for effective utilization like time-slicing etc, but actual scheduling policy will be decided later.

Note: The executor will apply the scheduling policy (for backends which don't do it) and sends the task for execution, with a callback handler. Some backends might have their own scheduling algorithms like QFw.

---

## Execution, Results and Post-processing
[Steps 7, 8]

### Executor Class
[Steps 7]

- The executor is invoked by the pre-schedule planner which supplies the tasks to execute along with task requirements and guidelines for scheduling for better utilization.
- Executor can control scheduling policy subjective to the backend supporting the same or not.
  - Invokes the backend specific functions here.
- On execution, returns to the callback handler, putting the task result with metadata in the postprocessor or **Results Queue**.

### Results Queue

- Each task result is placed in this queue for post-processing.
- The **Post-Processor** polls it.

### Post-Processor Class / Object
[Step 8]

- Collects the results from the queue, matches them by tasks/pipelines, and calls the corresponding next handler in the pipeline with the results - **Artifacts**.
- Keeps track of actual resource usage, telemetry and statistics, feeds all the task and related information back to the **Profiler**.

### Artifacts Class/Object

- Describe a `CalibrationSnapshot` and an `Artifact` record with identity, creation time, backend, relevant layout/configuration, and dependencies.
- Specify which component invalidates artifacts and replaces affected work.

---

## Fidelity Constraint Checker
[Step 9, 10, 11]

### Fidelity Checker Class

- Able to compute/estimate the fidelity of the obtained result
  - Currently only implemented for Mirror Circuits, need to add algorithms for general case.
- If fidelity is good, return the result back to the user.

(Will implement the run repetitions (step 10) later.)

---

## Continuous Profiling

### Profiler Class

- Contains the cost models and policies for different decision-making.
- These policies/models are continuously updated based on the results from the post-processor.
- Keep raw observations separate from predictions.
- A task record should connect resource usage and timing to its application, stage, technique *and implementation*, configuration, backend, layout, and calibration snapshot. Record queue wait separately from execution, and distinguish observed, estimated, and unavailable measurements.

---

## Initializers and continuous listeners

### Logging & Telemetry Object

First set up by the LLQM class.

### Config Builder

Built by the LLQM class before creating and starting interfaces. Includes:
- API keys.
- Supported backends.
- Access information.
- Backend configurations.
- Supported techniques.

### Continuous Listeners / Polls

- LLQM Master Class: user interface.
- Pre-schedule planner: polling on task queues.
- Drift gate: polling on QPU queues.
- Postprocessor: polling on the results queue.

---

## Additional Information

| Object                           | Proposed responsibility                                                                                                   |
| -------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| Pre-schedule planner             | Choose among ready tasks, suggest placement and allocations, and enforce fairness and resource limits.                     |
| Executor                         | Carry out a dispatch decision, track execution, and emit a result or failure. Scheduling policy for selected backends.     |
| Backend adapter                  | Implement provider-specific submission, status, cancellation where supported, result retrieval, and capability discovery. |
| Backend registry                 | Own configured backend instances and make their capabilities available to selection and execution.                        |

