# Structure and objects

Source: [Structure and objects.pdf](<Structure and objects.pdf>) (six handwritten pages).

This is a transcription of the handwritten WIP. Headings, lists, spelling, and punctuation have been normalized for readability; the design and its open questions are preserved. Page references follow the original. Square-bracketed notes identify transcription annotations, not proposed design changes.

## Page 1 — LLQM master, user interface, and application

### LLQM Master Object / Class

- Controls all objects and exposes interfaces to connect to the outside world.
- Sets up the logging object.
- Builds a config object.
- Acts as a continuous listener for new requests.
- Equivalent to the current motivational experiments script.

### User interface

The user gives an input application along with constraints (fidelity, resource), represented by an application object.

### Application Object

- Type comes from the classifier if the user does not provide the type.
- Frontend-agnostic object.
- Supported adapters: currently Qiskit and OpenQASM.
- After user input, use the classifier to populate:
  - Application type.
  - Ranked order of techniques, hardware, etc.
  - Any information that could be useful from circuit structure, application type, etc.

[The handwritten margin marks this section with circled **1** and **2**, matching the numbered items in the features document.]

## Page 2 — Backends and preprocessor

Need a classical / quantum backend abstraction.

### Backend Class / Objects

- Classical backend: default is localhost.
- Quantum backend: default is Aer.
- Backend types will define configuration, with defaults.

Select a preferred quantum backend, then pass to the preprocessor object.

### Preprocessor Class / Object

- Creates execution tasks to add to the queue, going back and forth with handlers on output.
- Uses a task abstraction / class.
- Create a layout-selection task and push it to the classical backend queue.
- Call back to the technique-selection handler.
- Can create a selection task if intensive.

[The last word of the final note appears to be “intensive”; its lower edge is clipped at the page boundary.]

## Page 3 — Technique pipeline and tasks

### Technique pipeline

- Supported techniques are fetched from config.
- Invoke the selected technique pipeline.
- Each phase will create its own set of independent tasks.
- Only preprocessor tasks here.

The task / result flow shown in the notes is:

1. Each task goes to the task queue.
2. The task executes and sends its result to the results queue.
3. The postprocessor collects the result and invokes the respective handler.
4. The handler creates a new task.

### Task Class / Object

- Each created task, along with its resource requirement, goes to a hardware-specific task queue.
- The scheduler picks and executes the task.
- Results go into the results queue.
- The postprocessor picks and processes the results, then invokes the respective downstream task.

## Page 4 — Task queues, drift gate, planner, and executor

### Task Queues (Objects)

- Requirement-specific (hardware-specific) task queues.
- The pre-schedule planner listens on the queues.
- A drift gate sits on the QPU queue.

### Drift Gate Class

Continuously polls the QPU queue and looks for artifact validity (freshness).

### Pre-schedule Planner Class / Object

- Polls the task queues.
- Applies the policy, then invokes the respective backends.
- Policy note: polling and time-slicing policy.

The executor applies the scheduling policy and sends the task for execution, with a callback handler.

### Executor Class / Object

On execution, returns to the callback handler, putting the task result with metadata in the postprocessor or results queue.

[“Or results queue” continues at the top of page 5.]

**Open question in the notes:** “Backend object can be within this??”

[This annotation appears at the top of page 5, immediately after the executor section.]

## Page 5 — Results and postprocessor

### Results Queue

- Each task result is placed in this queue for post-processing.
- The postprocessor polls it.

### Postprocessor Class / Object

Collects the results, matches them to a task, and calls the corresponding next handler in the pipeline.

### Techniques Class / Object

[Heading only in the handwritten document; no details supplied yet.]

## Page 6 — Initializers and continuous listeners

### Initializers

#### Logging & Telemetry Object

First set up by the LLQM class.

#### Config Builder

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
