"""
Pauli twirling (randomized compiling) of a circuit's gate layers.

Twirling conjugates every entangling layer by a random Pauli, and compensates
that Pauli in the surrounding single-qubit gates, so each randomization
implements the same unitary as the original circuit. Averaged over the
randomizations the noise is tailored into stochastic Pauli noise, which is the
noise that the sparse Pauli-Lindblad models behind PEC and PNA describe.

Twirling is a circuit transformation, not a mitigation technique: it produces
circuits rather than a mitigated value. It can be combined with any technique,
so it is configured next to one via ``TechniqueConfig.twirling_config`` in the
same way REM is.

One provider backend:
  - Samplomatic: boxes the gate layers and samples the randomizations
"""

from __future__ import annotations

import logging

import numpy as np
import samplomatic
from qiskit.circuit import QuantumCircuit
from samplomatic.transpiler import generate_boxing_pass_manager

from qem_profiler.src.techniques.base import TwirlingTechniqueBase, TwirledCircuits
from qem_profiler.src.utils.config import TwirlingTechnique

logger = logging.getLogger(__name__)


class Twirling_Samplomatic(TwirlingTechniqueBase):
    """Pauli twirling via samplomatic (works with local backends / simulators).

    The circuit is first *boxed*: samplomatic stratifies it into entangling
    layers and wraps each one in a box. That boxed circuit is also the layer
    structure that will actually be executed, so techniques which model noise
    per layer should build their model from it rather than stratifying the
    circuit a second time themselves, which is why it is returned alongside the
    randomizations.
    """

    def run(
        self,
        circuit: QuantumCircuit,
    ) -> TwirledCircuits:

        # Required twirling
        assert(self.config.enabled == True)
        assert(self.config.technique == TwirlingTechnique.SAMPLOMATIC)

        if self.config.num_twirls <= 0:
            raise ValueError(
                f"Twirling is enabled but num_twirls={self.config.num_twirls}; "
                "set num_twirls > 0 or disable twirling."
            )

        boxed_circuit = self.box(circuit)
        template, samplex = samplomatic.build(boxed_circuit)

        if template.num_parameters == 0:
            logger.warning("Circuit has no layers to twirl, running it untwirled.")
            return TwirledCircuits(
                circuits=[circuit],
                boxed_circuit=boxed_circuit,
                technique=self.config.technique,
                metadata={"twirling": self.config.technique, "num_twirls": 0,
                          "strategy": self.config.strategy, "untwirled": True},
            )

        samples = samplex.sample(
            samplex.inputs(),
            num_randomizations=self.config.num_twirls,
            rng=self.config.seed,
        )
        parameter_values = np.asarray(samples["parameter_values"]).reshape(-1, template.num_parameters)
        circuits = [template.assign_parameters(values) for values in parameter_values]

        logger.info(
            "Twirled circuit into %d randomizations over %d boxed layers (strategy=%s)",
            len(circuits), sum(1 for i in boxed_circuit.data if i.name == "box"),
            self.config.strategy,
        )

        return TwirledCircuits(
            circuits=circuits,
            boxed_circuit=boxed_circuit,
            technique=self.config.technique,
            metadata={
                "twirling": self.config.technique,
                "num_twirls": len(circuits),
                "strategy": self.config.strategy,
                "seed": self.config.seed,
            },
        )

    def box(self, circuit: QuantumCircuit) -> QuantumCircuit:
        """Stratify the circuit into boxed entangling layers.

        Only the gates are boxed: the estimator measures the observable itself,
        so there is no measurement basis to twirl.

        No ``InjectNoise`` annotations are added. They exist so samplomatic can
        *inject* a Pauli-Lindblad channel into the executed circuit, and asking
        for them makes the sampler require a map per annotated box, which would
        put modelled noise into the very circuits we are trying to measure.

        Args:
            circuit: Transpiled circuit to stratify

        Returns:
            The boxed circuit
        """
        return generate_boxing_pass_manager(
            enable_gates=True,
            enable_measures=False,
            inject_noise_targets="none",
            twirling_strategy=self.config.strategy,
        ).run(circuit)
