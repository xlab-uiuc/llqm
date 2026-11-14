"""Pauli twirling of compiled circuits with samplomatic.

Twirling conjugates each boxed gate layer by random Paulis and compensates
them in the dressing single-qubit gates, so every randomization implements
the same unitary while the noise is tailored into Pauli noise. It is an
explicit preparation option: a technique asks for ``num_twirls``
randomizations with a recorded ``strategy`` and ``seed``, and decides how
to split its shots across them (``estimation.split_shots`` keeps the total).
"""

from typing import Any

import numpy as np

__all__ = ["twirl", "TWIRLING_STRATEGIES"]

TWIRLING_STRATEGIES = ("active", "active_accum", "active_circuit", "all")


def twirl(circuit: Any, *, num_twirls: int, strategy: str = "active",
          seed: int | None = None) -> tuple[list[Any], dict[str, Any]]:
    """Return ``num_twirls`` twirled randomizations of ``circuit`` and a description.

    The circuit must be compiled for its backend and unmeasured. A circuit
    with no layers to twirl is returned once, untwirled, and the description
    says so rather than reporting randomizations that never happened.
    """
    import samplomatic
    from samplomatic.transpiler import generate_boxing_pass_manager

    if num_twirls < 1:
        raise ValueError("num_twirls must be positive")
    if strategy not in TWIRLING_STRATEGIES:
        raise ValueError(f"unknown twirling strategy {strategy!r}; expected one of {TWIRLING_STRATEGIES}")
    boxed = generate_boxing_pass_manager(enable_gates=True, enable_measures=False,
                                         inject_noise_targets="none",
                                         twirling_strategy=strategy).run(circuit)
    template, samplex = samplomatic.build(boxed)
    description = {"enabled": True, "provider": "samplomatic", "strategy": strategy, "seed": seed,
                   "requested_twirls": num_twirls,
                   "num_boxed_layers": sum(1 for inst in boxed.data if inst.operation.name == "box")}
    if template.num_parameters == 0:
        return [circuit], {**description, "num_twirls": 0, "untwirled": True}
    samples = samplex.sample(samplex.inputs(), num_randomizations=num_twirls, rng=seed)
    values = np.asarray(samples["parameter_values"]).reshape(-1, template.num_parameters)
    circuits = [template.assign_parameters(row) for row in values]
    for twirled in circuits:
        twirled._layout = circuit.layout
    return circuits, {**description, "num_twirls": len(circuits), "untwirled": False}
