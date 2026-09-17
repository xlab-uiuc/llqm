"""
CloudLab profile for the QEM motivational experiments.

Instantiate this profile and fill in the form to choose the disk image, the
node type, and which experiments `motivational_exp.py` should run. Everything
below "Experiment" is forwarded to that script as command-line arguments by
docker/cl_entry.sh, so changing an experiment does not require editing any
code on the node.

Wait for the instance to boot, then click the node in the topology and choose
the `shell` menu item. Startup output is tee'd to /tmp/startup.log.

Note: CloudLab executes this file on its own servers to build the parameter
form -- you do not need geni-lib installed locally. (A static rspec, such as
profile.xml, cannot present a parameter form at all.)
"""

import re

import geni.portal as portal
import geni.rspec.pg as pg

pc = portal.Context()

###
# Hardware
###

# The disk image to boot. ParameterType.IMAGE renders an image picker in the
# portal and validates that the value is an image URN. Snapshots are scoped to
# a project and a site: this one only exists at Utah under qemc-PG0, so the
# instance must be created there.
pc.defineParameter(
    "diskImage",
    "Disk image",
    portal.ParameterType.IMAGE,
    "urn:publicid:IDN+utah.cloudlab.us+image+qemc-PG0:llqm:5",
    longDescription="URN of the image to boot. Must be readable by your "
    "project and must exist at the site you instantiate at. "
    "Take a new snapshot and paste its URN here to pin an "
    "experiment to a known-good environment.",
)

# Supported node types: (type, site authority, description). All are Intel Xeon
# with at least 32GB of RAM, so the profiler takes its Intel paths: perf.py uses
# the generic (non-EPYC) cache events, PCM is the uncore collector, and
# cl_entry.sh's `modprobe msr` is the right module. The AMDuProf PATH export in
# cl_entry.sh is inert here. Specs are from https://docs.cloudlab.us/hardware.html.
# Types that need staff approval (d750, d760, d760-hbm) or are small GPU pools
# (c240g5, c4130) are left out.
_NODE_TYPES = [
    # CloudLab Utah
    ("xl170", "utah.cloudlab.us", "1x10-core Xeon E5-2640 v4 @ 2.4GHz, 64GB"),
    ("m510", "utah.cloudlab.us", "1x8-core Xeon D-1548 @ 2.0GHz, 64GB"),
    ("c6620", "utah.cloudlab.us", "1x28-core Xeon Gold 5512U @ 2.1GHz, 128GB"),
    # CloudLab Wisconsin
    ("c220g1", "wisc.cloudlab.us", "2x8-core Xeon E5-2630 v3 @ 2.4GHz, 128GB"),
    ("c220g2", "wisc.cloudlab.us", "2x10-core Xeon E5-2660 v3 @ 2.6GHz, 160GB"),
    ("c220g5", "wisc.cloudlab.us", "2x10-core Xeon Silver 4114 @ 2.2GHz, 192GB"),
    ("sm110p", "wisc.cloudlab.us", "1x16-core Xeon Silver 4314 @ 2.4GHz, 128GB"),
    ("sm220u", "wisc.cloudlab.us", "2x16-core Xeon Silver 4314 @ 2.4GHz, 256GB"),
    # CloudLab Clemson
    ("c8220", "clemson.cloudlab.us", "2x10-core Xeon E5-2660 v2 @ 2.2GHz, 256GB"),
    ("c6320", "clemson.cloudlab.us", "2x14-core Xeon E5-2683 v3 @ 2.0GHz, 256GB"),
    ("c6420", "clemson.cloudlab.us", "2x16-core Xeon Gold 6142 @ 2.6GHz, 384GB"),
    ("r650", "clemson.cloudlab.us", "2x36-core Xeon Platinum 8360Y @ 2.4GHz, 256GB"),
]
_SITE_NAMES = {
    "utah.cloudlab.us": "Utah",
    "wisc.cloudlab.us": "Wisconsin",
    "clemson.cloudlab.us": "Clemson",
}

pc.defineParameter(
    "nodeType",
    "Node type",
    portal.ParameterType.NODETYPE,
    "xl170",
    legalValues=[
        (name, "%s (%s, %s)" % (name, _SITE_NAMES[site], desc))
        for name, site, desc in _NODE_TYPES
    ],
    longDescription="Intel Xeon node types with at least 32GB of RAM. The disk "
    "image is site-scoped, so the node type must be at the same "
    "site as the image (the form reports an error otherwise). "
    "Add entries to _NODE_TYPES in the profile source to "
    "support other hardware.",
)

###
# Experiment: what motivational_exp.py runs
###

pc.defineParameter(
    "pathFile",
    "QASM program list",
    portal.ParameterType.STRING,
    "/local/llqm/qem_profiler/experiments/programs.txt",
    longDescription="Absolute path on the node to a text file listing QASM "
    "programs, one per line. Paths inside the file are "
    "resolved relative to the file's own directory.",
)

pc.defineParameter(
    "backend",
    "IBM backend",
    portal.ParameterType.STRING,
    "ibm_fez",
    legalValues=[
        ("ibm_fez", "ibm_fez"),
        ("ibm_kingston", "ibm_kingston"),
        ("ibm_marrakesh", "ibm_marrakesh"),
        ("", "all three (sequentially)"),
    ],
)

pc.defineParameter(
    "real",
    "Run on real QPUs",
    portal.ParameterType.BOOLEAN,
    False,
    longDescription="Unchecked runs against a local Aer simulator built from "
    "the backend's noise model. Note that the IBM (closed "
    "source) ZNE and PEC runs are silently skipped unless "
    "this is checked.",
)

###
# Techniques
###

pc.defineParameter(
    "unmitigated", "Unmitigated baseline", portal.ParameterType.BOOLEAN, True
)
pc.defineParameter(
    "measurementMitigated",
    "Readout mitigation (TREX)",
    portal.ParameterType.BOOLEAN,
    False,
)
pc.defineParameter("zneRuns", "ZNE", portal.ParameterType.BOOLEAN, False)
pc.defineParameter("pecRuns", "PEC", portal.ParameterType.BOOLEAN, False)
pc.defineParameter("pnaRuns", "PNA", portal.ParameterType.BOOLEAN, False)
pc.defineParameter("sqdRuns", "SQD", portal.ParameterType.BOOLEAN, False)

###
# Noise model: used by PEC (Mitiq) and PNA
###

pc.defineParameter(
    "noiseModel",
    "Noise model (PEC/PNA)",
    portal.ParameterType.STRING,
    "",
    legalValues=[
        ("", "config default"),
        ("local_depolarizing", "local_depolarizing"),
        ("pauli_lindblad", "pauli_lindblad"),
    ],
    longDescription="Noise model the Mitiq PEC and PNA runs build their "
    "mitigation from. 'config default' keeps each technique's "
    "default from PECConfig/PNAConfig. The IBM (closed source) "
    "PEC ignores this.",
)
pc.defineParameter(
    "noiseModelSource",
    "Pauli-Lindblad rate source",
    portal.ParameterType.STRING,
    "",
    legalValues=[
        ("", "config default"),
        ("calibration", "calibration (synthesized from reported gate errors)"),
        ("learned", "learned (NoiseLearner job, real backends)"),
        ("auto", "auto (learn on real hardware, synthesize otherwise)"),
    ],
    longDescription="Only used when the noise model is pauli_lindblad. Note the "
    "config defaults differ: PEC uses auto, PNA uses calibration.",
)

###
# Simulated noise channels: which errors the Aer simulator includes
###

pc.defineParameter(
    "thermalRelaxation",
    "Simulate thermal relaxation (T1/T2)",
    portal.ParameterType.BOOLEAN,
    True,
    longDescription="Ignored when 'Run on real QPUs' is checked.",
)
pc.defineParameter(
    "depolarizingError",
    "Simulate depolarizing gate error",
    portal.ParameterType.BOOLEAN,
    True,
    longDescription="Ignored when 'Run on real QPUs' is checked. Aer sizes the "
    "depolarizing channel so that, combined with thermal "
    "relaxation, it matches the device's reported gate error: "
    "disabling thermal relaxation alone makes depolarizing absorb "
    "the whole gate error rather than lowering it.",
)
pc.defineParameter(
    "readoutError",
    "Simulate readout error",
    portal.ParameterType.BOOLEAN,
    True,
    longDescription="Ignored when 'Run on real QPUs' is checked.",
)

###
# Implementations: which provider runs the techniques above
###

pc.defineParameter(
    "ibmRuns",
    "IBM implementations (closed source)",
    portal.ParameterType.BOOLEAN,
    False,
    longDescription="Required for SQD. ZNE and PEC additionally require "
    "'Run on real QPUs'.",
)
pc.defineParameter(
    "mitiqRuns",
    "Mitiq implementations (open source), unprofiled",
    portal.ParameterType.BOOLEAN,
    False,
)
pc.defineParameter(
    "profilerRuns",
    "Mitiq/Qiskit implementations, with the resource profiler",
    portal.ParameterType.BOOLEAN,
    True,
)

###
# Advanced
###

pc.defineParameter(
    "enablePinning",
    "Enable CPU core pinning",
    portal.ParameterType.BOOLEAN,
    False,
    advanced=True,
)
pc.defineParameter(
    "verbose", "Verbose logging", portal.ParameterType.BOOLEAN, False, advanced=True
)
pc.defineParameter(
    "extraArgs",
    "Extra arguments",
    portal.ParameterType.STRING,
    "",
    advanced=True,
    longDescription="Appended verbatim to the motivational_exp.py command "
    "line. Escape hatch for flags that do not have a field "
    "yet. Shell metacharacters are rejected.",
)

params = pc.bindParameters()

###
# Validation
###

# extraArgs is spliced into a bash command line on the node, so restrict it to
# characters that cannot start a new command or a quoting context.
if params.extraArgs and not re.match(r"^[-A-Za-z0-9_./=,:+ ]*$", params.extraArgs):
    pc.reportError(
        portal.ParameterError(
            "Extra arguments may only contain letters, digits, spaces and the "
            "characters - _ . / = , : +",
            ["extraArgs"],
        )
    )

if not params.pathFile.startswith("/"):
    pc.reportError(
        portal.ParameterError(
            "QASM program list must be an absolute path on the node.", ["pathFile"]
        )
    )

techniques = [
    params.unmitigated,
    params.measurementMitigated,
    params.zneRuns,
    params.pecRuns,
    params.pnaRuns,
    params.sqdRuns,
]
if not any(techniques):
    pc.reportError(
        portal.ParameterError(
            "Select at least one technique, or the run will do nothing.",
            ["unmitigated", "zneRuns", "pecRuns", "pnaRuns", "sqdRuns"],
        )
    )

# ZNE/PEC/PNA are all gated on an implementation flag; without one, the script
# walks every program and produces no output at all.
needsImpl = params.zneRuns or params.pecRuns or params.pnaRuns
if needsImpl and not (params.ibmRuns or params.mitiqRuns or params.profilerRuns):
    pc.reportError(
        portal.ParameterError(
            "ZNE, PEC and PNA each need at least one implementation selected "
            "(IBM, Mitiq, or profiler).",
            ["ibmRuns", "mitiqRuns", "profilerRuns"],
        )
    )

if params.sqdRuns and not params.ibmRuns:
    pc.reportError(
        portal.ParameterError(
            "SQD only has an IBM implementation; select 'IBM implementations'.",
            ["sqdRuns", "ibmRuns"],
        )
    )

# A snapshot lives at one site, so the node type has to be a type that site
# actually has, or the mapping will fail with no matching resources.
_TYPE_SITES = {name: site for name, site, _ in _NODE_TYPES}
_imageSite = None
_m = re.match(r"^urn:publicid:IDN\+([^+]+)\+image\+", params.diskImage.strip())
if _m:
    _imageSite = _m.group(1)
_typeSite = _TYPE_SITES.get(params.nodeType)
if _imageSite and _typeSite and _imageSite != _typeSite:
    pc.reportError(
        portal.ParameterError(
            "Node type %s is a %s type but the image lives at %s. Images are "
            "site-scoped: either pick a node type at %s or copy the snapshot to "
            "%s." % (params.nodeType, _typeSite, _imageSite, _imageSite, _typeSite),
            ["nodeType", "diskImage"],
        )
    )

if params.ibmRuns and not params.real and (params.zneRuns or params.pecRuns):
    pc.reportWarning(
        portal.ParameterError(
            "IBM ZNE and PEC runs are skipped on a simulator; they will produce "
            "no output unless 'Run on real QPUs' is checked.",
            ["real"],
        )
    )

if params.noiseModelSource == "learned" and not params.real:
    pc.reportWarning(
        portal.ParameterError(
            "Learned Pauli-Lindblad rates need a NoiseLearner job on real "
            "hardware; check 'Run on real QPUs' or pick another rate source.",
            ["noiseModelSource", "real"],
        )
    )

if params.noiseModelSource and params.noiseModel != "pauli_lindblad":
    pc.reportWarning(
        portal.ParameterError(
            "The Pauli-Lindblad rate source only applies when the noise model "
            "is pauli_lindblad.",
            ["noiseModelSource", "noiseModel"],
        )
    )

if params.real and not (
    params.thermalRelaxation and params.depolarizingError and params.readoutError
):
    pc.reportWarning(
        portal.ParameterError(
            "Simulated noise channels only apply to the Aer simulator and are "
            "ignored on real QPUs.",
            ["thermalRelaxation", "depolarizingError", "readoutError", "real"],
        )
    )

pc.verifyParameters()

###
# Build the argument list for motivational_exp.py
###

args = ["--path-file", params.pathFile]

if params.backend:
    args += ["--backend-name", params.backend]

if params.noiseModel:
    args += ["--noise-model", params.noiseModel]

if params.noiseModelSource:
    args += ["--noise-model-source", params.noiseModelSource]

flags = [
    (params.real, "--real"),
    (params.unmitigated, "--unmitigated"),
    (params.measurementMitigated, "--measurement-mitigated"),
    (params.zneRuns, "--zne-runs"),
    (params.pecRuns, "--pec-runs"),
    (params.pnaRuns, "--pna-runs"),
    (params.sqdRuns, "--sqd-runs"),
    (params.ibmRuns, "--ibm-runs"),
    (params.mitiqRuns, "--mitiq-runs"),
    (params.profilerRuns, "--profiler-runs"),
    (params.enablePinning, "--enable-pinning"),
    (params.verbose, "--verbose"),
    (not params.thermalRelaxation, "--no-thermal-relaxation"),
    (not params.depolarizingError, "--no-depolarizing"),
    (not params.readoutError, "--no-readout-error"),
]
args += [flag for enabled, flag in flags if enabled]

if params.extraArgs:
    args += params.extraArgs.split()

###
# Request
###

request = pc.makeRequestRSpec()

node = request.RawPC("node")
node.disk_image = params.diskImage.strip()
node.hardware_type = params.nodeType

# cl_entry.sh forwards "$@" to motivational_exp.py and supplies the output and
# API-key paths itself.
command = (
    "cd /local/llqm/qem_profiler && bash ./docker/cl_entry.sh %s 2>&1 | tee /tmp/startup.log"
    % " ".join(args)
)
node.addService(pg.Execute(shell="bash", command=command))

pc.printRequestRSpec(request)
