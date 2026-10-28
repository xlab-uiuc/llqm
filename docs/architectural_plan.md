# Structure and objects

We'll first list out the classes/objects/abstractions building LLQM, then we'll talk about the Control Flow.

## Classes and Abstractions

### Initialization and Input from users:

LLQM Master Class initializes all modules and opens the interface for the outside world.
The user input (from arbitrary frontend) needs to be converted into a LLQM quantum application, which can be executed on supported backends.

#### LLQM Master Object / Class

[Owns all steps!]

- Controls all objects and exposes **interfaces** to accept incoming requests from users.
- Sets up the **Logging Object**.
- Builds the **Config Object**.
- Starts a continuous listener for new requests (the user **interface**).
- Creates a **Job Context** on a new application request.
- The current [motivational-experiments-script](../qem_profiler/scripts/experiments/motivational_exp.py) serves as an early version of this.

#### User interface

[Step 1]

- The user gives an input application along with constraints (fidelity, resource).
- Constructs an **Application Object** which is attached with a newly created **Job Context**.

#### Application Object

[Step 1 & 2]

- After user input, use the **Classifier** to populate:
  - Application type.
  - Ranked order of techniques, hardware, etc.
  - Any information that could be useful from circuit structure, application type, etc.
- Type comes from the classifier if the user does not provide the type.
- Frontend-agnostic object.
- Currently supported frontend adapters: Qiskit and OpenQASM.

#### Classifier Class/Object

[Step 2]

- Takes the inputs supplied by the user, and augments the application object with new information based on the circuit structure and any other information supplied.
- It can also provide a confidence level with a classification.
- The classification methods can be configurable.

#### Job / JobContext Class/Object

[Owns all subsequent steps!]

- Created by LLQM Master once the application has been established.
- Each Job owns the application execution, constraints, selected plan, tasks, usage, attempts and final outcome.
- Also keeps track of what happened when that application was under certain conditions/constraints => helps running multiple iterations.
- Outcome => completed, failed, cancelled and infeasible.

---

### Backends Abstraction

[Intermediary step needed for Step 3]

Need a classical and quantum backend abstraction.
Classical backend doesn't need to be chosen at this instance but list of preferred quantum backend(s) is needed to make further pipeline decisions (layout decided by **Pre-processor**).

#### Backend Class / Objects

- Classical backend: default is localhost.
- Quantum backend: default is Aer.
- There will be endpoint to fetch backend properties and other related information.
- A backend can be both classical and quantum if it has both hardware and handles both types of computations.
  - Workflow orchestrators (like QFw, Qiskit, Cirq) which handle task execution from their own side on real hardware handle both quantum and classical computation.
- Backend types will define configuration, with defaults.
- Backend Adapter:
  - Translates LLQM tasks into supported backend operations and exposes completion/status/capabilities.
- Backend Registry:
  - Owns configured adapter instances and supplies them for selection, drift checking, and execution.
- Each backend will have execution interface to submit a task (connects to the outside world).
- It will create a separate thread when submitting an execution task to wait for the result (without blocking).
- Result returns to the calling **Executor Class** handler.

---

### Decision Making

[Step 3]

Here the **Preprocessor Class** will be invoked to setup the computational tasks along with decision making tasks.
The **Job Context** is created by LLQM Master. After the application and job-context are established and classification is complete, LLQM Master invokes the preprocessor to create the initial decision task(s). Subsequent tasks will be created as the computation proceeds and postprocessor gets intermediate outputs to proceed down the computation pipeline.

#### Preprocessor Class / Object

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
- Can create a *task-decomposition and resource-estimation task* by the algorithm's implementations depending on need, subject to the algorithmic implementation.

The technique is selected from the supported techniques, once selected, its pipeline starts the first phase which creates tasks.

---

### Technique pipeline and Tasks

[Step 3]

The supported algorithms and techniques lie in the Technique Class and they can create an arbitrary type of computation task => hence need a **Task Abstraction**.

#### Technique Class

- Supported techniques are fetched from config.
- Invoke the selected technique's pipeline.
- Each algorithmic phase will create its own set of independent tasks.

The task / result flow shown in the notes is:

- Only ready tasks goes to the **Task Queue**.
- Independent tasks can run independently once its required inputs are available.
- The task graph can expand when intermediate results determine later work.
- The task executes and sends its result to the **Results Queue**.
- The **Post-Processor** collects the result and invokes the respective algorithmic handler.
- The handler invokes the next phase and the pipeline continues.

#### Task Class / Object (Abstraction)

- The task contains its job, operation, required inputs, outputs, dependencies and resource requirements.
- Each ready task, along with its resource requirement, goes to a hardware-specific task queue.
- The **Pre-Schedule Planner** polls these queues and sends the task for execution.
- Results after execution go into the results queue.
- The **Post-processor** picks and processes the results, then invokes the registered continuation callback, which advances the technique when its required artifacts are available.

---

### Task queues, drift gate, planner

[Step 4, 5, 6]

#### Task Queues (Objects)

[Step 4]

- Requirement-specific (hardware-specific) task queues.
- The **Pre-Schedule Planner** polls on the queues.
- A **Drift Gate** sits/polls on the QPU queue.

#### Drift Gate Class

[Step 5]

- Continuously polls the QPU queue and looks for artifact validity (freshness).
- If the temporal validity is close to expiration, then invokes the **Pre-Processor** to refresh artifacts and try to minimize the decisions/artifacts to update.
- Retain valid independent work and invalidate the tasks dependent on expired artifacts, and associate results with a plan version so late results from superseded work are not silently merged.
  - A layout change can invalidate a noise model and every task derived from it; refreshing only the queued circuit would leave inconsistent state.
  - Independent in execution does not mean independent in hardware state. If the downstream step requires its inputs to come from a single calibration snapshot (for example, ZNE extrapolation over the scaled circuits, or PEC estimation over the sampled circuits), all of its input tasks form one group: when any of them is invalidated, the whole group is recomputed, including tasks that already completed on the old snapshot. Completed work is retained only when the downstream step does not require its inputs to share a snapshot.
- Make drift handling a pluggable policy with bounded refresh/replan attempts and budget checks.

#### Pre-schedule Planner Class / Object

[Step 6]

- Polls the task queues.
- Considers ready work across jobs and issues dispatch decisions/guidelines within job constraints and resource limits.
- Applies the policy, then invokes executor to execute on selected backends.
- Policy note: polling and time-slicing policy.
- For scheduling, this can provide the guidelines for effective utilization like time-slicing etc, but actual scheduling policy will be decided later.

Note: The executor will apply the scheduling policy (for backends which don't do it) and sends the task for execution, with a callback handler. Some backends might have their own scheduling algorithms like QFw.

---

### Execution, Results and Post-processing

[Steps 7, 8]

#### Executor Class

[Steps 7]

- The executor is invoked by the pre-schedule planner which supplies the tasks to execute along with task requirements and guidelines for scheduling for better utilization.
- Applies local scheduling where required, or delegates scheduling through the selected adapter. It reports actual placement and execution outcomes.
- Each independent QPU task is submitted separately as its own backend job; the executor does not pack several tasks into one submission.
- Executor can control scheduling policy subject to the backend supporting the same or not.
  - Invokes the backend specific functions here.
- On execution, returns to the callback handler, putting the **Task Result** with metadata in the **Results Queue**.

#### Task Result Object

- **TaskResult record** containing correlation identities, status, output raw payloads, execution metadata, usage observations, and error information when applicable.
- It represents the outcome of an execution which might also fail.

#### Results Queue

- Each task result is placed in this queue for post-processing.
- The **Post-Processor** polls it.

#### Post-Processor Class / Object

[Step 8]

- Collects the results from the queue, matches them by tasks/pipelines, and calls the corresponding next handler in the pipeline with the results - **Artifacts**.
- Keeps track of actual resource usage, telemetry and statistics, feeds all the task and related information back to the **Profiler**.

#### Artifacts Class/Object

- Describe a `CalibrationSnapshot` and an `Artifact` record with identity, creation time, backend, relevant layout/configuration, and dependencies.
- The Drift Gate identifies invalid artifacts and affected tasks; the Preprocessor coordinates their refresh with the owning technique.

---

### Fidelity Constraint Checker

[Step 9, 10, 11]

#### Fidelity Checker Class

- Able to compute/estimate the fidelity of the obtained result
  - Currently only implemented for Mirror Circuits, need to add algorithms for general case.
- The fidelity verdict is returned to the job-context which returns the outcome to the user via LLQM Master interface.

(Will implement the run repetitions (step 10) later.)

---

### Continuous Profiling

#### Profiler Class

- Contains the cost models and policies for different decision-making.
- These policies/models are continuously updated based on the results from the post-processor.
- Keep raw observations separate from predictions.
- A task record should connect resource usage and timing to its application, stage, technique *and implementation*, configuration, backend, layout, and calibration snapshot. Record queue wait separately from execution, and distinguish observed, estimated, and unavailable measurements.

---

### Initializers and continuous listeners

#### Logging & Telemetry Object

First set up by the LLQM class.

#### Config Builder

Built by the LLQM class before creating and starting interfaces. Includes:

- API keys.
- Supported backends.
- Access information.
- Backend configurations.
- Supported techniques.

#### Continuous Listeners / Polls

- LLQM Master Class: user interface.
- Pre-schedule planner: polling on task queues.
- Drift gate: polling on QPU queues.
- Postprocessor: polling on the results queue.

---

### Additional Information

#### Execution Scheduling-policy responsibility division

| Object               | Proposed responsibility                                                                                                   |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| Pre-schedule planner | Choose among ready tasks, suggest placement and allocations, and enforce fairness and resource limits.                    |
| Executor             | Carry out a dispatch decision, track execution, and emit a result or failure. Scheduling policy for selected backends.    |
| Backend adapter      | Implement provider-specific submission, status, cancellation where supported, result retrieval, and capability discovery. |
| Backend registry     | Own configured backend instances and make their capabilities available to selection and execution.                        |

#### Callbacks

**Backend completion callback:** after execution completes, returns execution information to the Executor, which publishes to the Results Queue.
**Algorithmic continuation callback:** invoked by the Post-Processor once it creates the artifact from the results to send to the next pipeline phase; may combine using extrapolation/estimation to produce the final application result. It will never create more tasks, will just invoke next pipeline phase if more tasks are needed.

- A single task's completion is not necessarily a fan-in point. For example, three execution tasks may feed one extrapolation callback. The Post-Processor must know that the callback requires all three results, and must avoid invoking it three times or after only the first result. If the callback requires all three results to come from one calibration snapshot, invalidating one of them invalidates all three (see the **Drift Gate**).

A concrete ownership arrangement using the existing objects would be:

| Responsibility                                                                                                                                                                                                       | Owner                                                                   |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| Construct tasks, dependencies, and continuation input requirements; check readiness from available artifacts to proceed further (can transfer it to post-processor for final tasks like extrapolation or estimation) | Technique's internal phase/handler; Preprocessor for its decision tasks |
| Retain registered tasks, pending continuation inputs, results, and completion state                                                                                                                                  | JobContext                                                              |
| Match arriving results, check readiness (if required), and invoke each ready continuation once per attempt                                                                                                           | Post-Processor                                                          |
| Register new work and place only ready tasks into queues                                                                                                                                                             | A shared submission operation associated with JobContext                |

This leaves graph construction entirely inside the algorithm. The Post-Processor only interprets task identities, dependency information, and callback readiness (if required, usually for final tasks); it does not interpret phases. Readiness is usually maintained inside technique-owned handlers using the available artifacts supplied by the post-processor.

#### Execution Path

Task Queue → Pre-schedule Planner → Executor → Backend adapter → Executor → Results Queue → Post-Processor → algorithmic callback (or final result)

An Artifact represents reusable data produced for downstream pipeline tasks of the technique/algorithm. A TaskResult represents the outcome of an execution, which may fail without producing an artifact, and it is used by the Post-processor to create the artifact. Also the TaskResult is used to construct and report the profile back to the profiler.

---

## Control Flow

The following describes the proposed handoffs:

1. **Master** initializes shared services and opens the interface.
2. **Frontend conversion** produces an Application; Master creates its **JobContext** and invokes the **Classifier**.
3. **Preprocessor** consults the **Registry** and **Profiler**, creates layout/selection tasks as needed, and starts the **Technique** after layout selected from preferred list of backends.
4. Technique-owned phases/handlers register tasks and continuations with the job. Ready tasks enter the resource queues.
5. **Planner**, coordinated with the **Drift Gate**, dispatches eligible work to the **Executor**. Invalidated work returns to preprocessing/technique refresh.
6. **Executor** uses the **Backend Adapter** and puts execution outcomes into the single **Results Queue**.
7. **Post-Processor** updates job state, records observations with the **Profiler**, and invokes callbacks, can collect fan-in requirements for tasks if required (usually final tasks). Callbacks invoke the next technique phase when its required artifacts are available; that phase creates further tasks, repeating steps 4-7.
8. An explicit terminal result goes through the **Fidelity Checker**. The completion path finalizes **JobContext**, and **Master** makes the result/status available to the user. Failure and cancellation paths also finalize the job.

### Visualization

The flow is split into initialization and the recurring task/result path for readability. Solid arrows show control/data flow; dotted arrows show ownership, profiling exchanges, or queue monitoring.

#### Initialization and application setup

```mermaid
flowchart TD
    Master[LLQM Master] --> Logging[Logging Object]
    Master --> Config[Config Object]
    Master --> Interface[User interface / request listener]
    Interface --> Request[User request]
    Request --> Application[Application Object]
    Request --> Job[JobContext]
    Job -. owns .-> Application
    Application --> Classifier[Classifier]
    Classifier -->|Augment application| Application
    Classifier -. consults .-> Profiler[Profiler]
    Profiler -. models and policies .-> Classifier
    Job --> Preferred[Preferred quantum backends for the application]
    Application -. classification and constraints .-> Preferred
    Preferred --> Preprocessor[Preprocessor]
```

The Preprocessor starts layout selection in the next diagram. JobContext retains the tasks, artifacts, and execution state throughout the flow. The execution path is shared by layout-selection tasks, (technique, config)-selection tasks when needed, and technique-generated tasks.

#### Decisions, task execution, and continuation

##### Full overview

```mermaid
flowchart TD
    Preprocessor[Preprocessor] --> Layout[Create qubit layout-selection classical task]
    Layout --> Queues[Ready tasks in resource-specific Task Queues]

    Selection[Technique / algorithm and configuration selection]
    Selection -->|Selected locally| Technique[Invoke selected technique pipeline]
    Selection -->|If execution task needed| Queues
    Technique --> Phase[Technique-internal phase: task decomposition and resource estimation]
    Phase -->|Create ready tasks| Queues

    Queues --> Planner[Pre-schedule Planner]
    Planner --> Executor[Executor]
    Executor -->|Submit| Backend[Backend adapter]
    Backend -->|Completion callback| Executor
    Executor -->|TaskResult| Results[Single Results Queue]
    Results --> Post[Post-Processor: collect results, create/store artifacts, collect statistics]
    Post --> Callback[Algorithmic continuation callback / fan-in when required]
    Callback -->|Layout artifacts ready| Selection
    Callback -->|Technique/configuration selection complete| Technique
    Callback -->|Dependent artifacts ready: invoke next phase| Phase
    Callback -->|Pipeline complete| Fidelity[Fidelity Constraint Checker]

    Queues -. monitors QPU queue .-> Drift[Drift Gate]
    Drift -->|Expired layout/artifacts: refresh affected work| Preprocessor

    Profiler[Profiler] -. models and policies .-> Layout
    Profiler -. models and policies .-> Selection
    Profiler -. resource estimates .-> Phase
    Post -. resource usage, telemetry, and statistics .-> Profiler

    Fidelity --> Decision{More runs or return outcome?}
    Decision -->|More runs| More[Additional runs: deferred]
    Decision -->|Return outcome| Final[Finalize JobContext]
    Final --> Master[LLQM Master / user interface]
    Master --> User[Result and status to user]
```

The same flow is shown in four views to keep return arrows and feedback links from crossing the execution path. Tasks created in view 1 use view 2; their continuations in view 3 return to the named decision or phase in view 1. View 4 shows the drift and profiling connections.

##### 1. Decisions and task creation

```mermaid
flowchart TD
    Preprocessor["Preprocessor"] --> Layout["Create classical<br/>qubit layout-selection task"]
    Layout --> Queues["Ready tasks in resource-specific<br/>Task Queues — continue in view 2"]

    Selection["Technique / algorithm<br/>and configuration selection"]
    Selection -->|Selected locally| Technique["Invoke selected<br/>technique pipeline"]
    Selection -->|Selection task needed| Queues
    Technique --> Phase["Technique-internal phase<br/>Task decomposition and<br/>resource estimation"]
    Phase -->|Create ready tasks| Queues
```

Layout completion enters selection through the continuation in view 3. Selection can finish locally or use the shared task execution path before invoking the technique.

##### 2. Shared task execution

```mermaid
flowchart TD
    Queues["Ready Task Queues"] --> Planner["Pre-schedule Planner"]
    Planner --> Executor["Executor"]
    Executor -->|Submit| Backend["Backend adapter"]
    Backend -->|Completion callback| Executor
    Executor -->|TaskResult| Results["Single Results Queue"]
    Results --> Post["Post-Processor<br/>Collect results; create/store artifacts;<br/>collect statistics"]
    Post --> Callback["Algorithmic continuation callback<br/>Fan-in when required<br/>Continue in view 3"]
```

##### 3. Continuation and job completion

```mermaid
flowchart TD
    Callback["Algorithmic continuation callback<br/>Branch according to the completed task"]
    Callback -->|"Layout artifacts<br/>ready"| Selection["Technique and<br/>configuration selection<br/>View 1"]
    Callback -->|"Selection<br/>complete"| Technique["Invoke selected<br/>technique pipeline<br/>View 1"]
    Callback -->|"Dependent artifacts<br/>ready"| Phase["Invoke next<br/>technique phase<br/>View 1"]
    Callback -->|"Pipeline<br/>complete"| Fidelity["Fidelity Constraint<br/>Checker"]

    Fidelity --> Decision{"More runs or<br/>return outcome?"}
    Decision -->|More runs| More["Additional runs<br/>Deferred"]
    Decision -->|Return outcome| Final["Finalize JobContext"]
    Final --> Master["LLQM Master / user interface"]
    Master --> User["Result and status to user"]
```

The callback takes the branch registered for the completed task; it does not take every branch. The next technique phase proceeds once its required artifacts are available. That phase creates any further tasks and sends them through views 1–2 again.

The handwritten final decision to perform more runs is retained as a deferred branch; its re-entry path is left for later design.

##### 4. Drift and profiling feedback

```mermaid
flowchart TD
    subgraph DriftPath["Artifact validity"]
        direction TB
        Queues["QPU Task Queue"] -. monitored by .-> Drift["Drift Gate"]
        Drift -->|Expired layout/artifacts| Refresh["Preprocessor — view 1<br/>Refresh affected work"]
    end

    subgraph ProfilePath["Profiling feedback"]
        direction TB
        Post["Post-Processor — view 2"] -. usage, telemetry, statistics .-> Profiler["Profiler"]
        Profiler -. models and policies .-> Layout["Layout-selection task<br/>View 1"]
        Profiler -. models and policies .-> Selection["Technique/configuration<br/>selection — view 1"]
        Profiler -. resource estimates .-> Phase["Technique-internal phase<br/>View 1"]
    end

    style DriftPath fill:transparent,stroke:none
    style ProfilePath fill:transparent,stroke:none
```

The Drift Gate coordinates with the planner so invalidated tasks do not proceed to dispatch. Refresh returns to the Preprocessor while retaining valid independent work. Profiling informs layout selection, technique/configuration selection, and phase resource estimation without adding a separate execution path.
