"""Executed active MACs under the paper's inference counting boundary.

Prepare models, descriptors and optimized projection caches BEFORE counting.
Pass a zero-argument frozen forward for a single trial. For binary datasets,
the reference must reuse A/M features (the CSE-normalized reference graph),
not the raw wrapper which evaluates those features twice. This module observes
the supplied graph; it never substitutes a graph or an expected total.

Included: convolution, linear and direct einsum/matmul/bmm contractions.
Excluded: preprocessing, pooling, normalization, scalar nonlinearities,
FFT/DCT, covariance formation and matrix functions. Excluded contractions
remain in the ledger. Consumer linear projections inside a matrix-function
routine remain active. One multiply accumulated into an output is one MAC;
bias adds are not MACs. No FLOP conversion or batch-size normalization occurs.

The scoped PyTorch mode also observes imported functional aliases and tensor
methods, without replacing global torch functions. Use eager inference: a
compiled graph or opaque custom kernel is outside this observer's contract.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from contextvars import ContextVar
import inspect
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode

__all__ = ["ActiveMacCounter", "count_parameters", "count_profile", "count_graphs",
           "cse_reference_components", "exclude_ops"]

_OPERATIONS = {
    F.conv1d: "conv1d", F.conv2d: "conv2d", F.conv3d: "conv3d",
    F.linear: "linear", torch.einsum: "einsum",
    torch.matmul: "matmul", torch.Tensor.__matmul__: "matmul",
    torch.Tensor.matmul: "matmul", torch.mm: "matmul", torch.Tensor.mm: "matmul",
    torch.bmm: "bmm", torch.Tensor.bmm: "bmm",
}
_SCOPES = frozenset({"covariance_formation", "matrix_function", "spectral_transform", "preprocessing"})
_EXCLUSIONS: ContextVar[tuple] = ContextVar("trace_profile_exclusions", default=())


@contextmanager
def exclude_ops(scope: str, *, operations: Iterable[str] | None = None):
    """Exclude selected contractions in a mathematical scope, retaining records.

    Example: ``with exclude_ops('matrix_function', operations=('matmul', 'bmm'))``
    around a recurrence excludes its matrix products but keeps consumer linears.
    An inner matching context wins. This is optional when the portable function
    identifiers below are preserved by the math implementation.
    """
    scope = scope.removeprefix("excluded_")
    if scope not in _SCOPES:
        raise ValueError(f"unknown exclusion scope: {scope!r}")
    if isinstance(operations, str):
        raise TypeError("operations must be an iterable of operator names, not a string")
    selected = None if operations is None else frozenset(operations)
    if selected is not None and (not selected or not selected <= set(_OPERATIONS.values())):
        raise ValueError(f"unknown or empty operations: {selected}")
    token = _EXCLUSIONS.set((*_EXCLUSIONS.get(), (f"excluded_{scope}", selected)))
    try:
        yield
    finally:
        _EXCLUSIONS.reset(token)


def _matmul_macs(left: torch.Tensor, right: torch.Tensor) -> int:
    if left.ndim == 1 and right.ndim == 1:
        return int(left.shape[0])
    if left.ndim == 1:
        return math.prod(right.shape[:-2]) * int(right.shape[-2]) * int(right.shape[-1])
    if right.ndim == 1:
        return math.prod(left.shape[:-2]) * int(left.shape[-2]) * int(left.shape[-1])
    batch = torch.broadcast_shapes(left.shape[:-2], right.shape[:-2])
    return math.prod(batch) * int(left.shape[-2]) * int(left.shape[-1]) * int(right.shape[-1])


def _einsum_macs(equation: str, operands: tuple, output: torch.Tensor) -> int:
    # Match the manuscript's explicit contraction formula; fail loudly rather
    # than silently assigning zero to an unsupported expression.
    compact = equation.replace(" ", "")
    if "..." in compact or "->" not in compact:
        raise ValueError(f"profiling requires explicit einsum labels without ellipsis: {equation!r}")
    inputs, outputs = compact.split("->")
    labels = inputs.split(",")
    if len(labels) != len(operands):
        raise ValueError("einsum equation/operand count mismatch")
    dimensions: dict[str, int] = {}
    for names, operand in zip(labels, operands):
        if len(names) != operand.ndim:
            raise ValueError("einsum label/rank mismatch")
        for name, extent in zip(names, operand.shape):
            extent = int(extent)
            if name in dimensions and dimensions[name] not in (1, extent) and extent != 1:
                raise ValueError(f"inconsistent einsum dimension {name!r}")
            dimensions[name] = max(dimensions.get(name, 1), extent)
    contracted = set("".join(labels)) - set(outputs)
    return int(output.numel()) * math.prod(dimensions[name] for name in contracted) if contracted else 0


def _callsite() -> dict:
    frame = inspect.currentframe()
    try:
        frame = frame.f_back
        while frame is not None:
            module = frame.f_globals.get("__name__", "")
            if module != __name__ and module != "torch" and not module.startswith("torch."):
                code = frame.f_code
                return {"module": module, "function": code.co_name,
                        "qualname": getattr(code, "co_qualname", code.co_name), "line": frame.f_lineno}
            frame = frame.f_back
    finally:
        del frame
    return {"module": "unknown", "function": "unknown", "qualname": "unknown", "line": 0}


def _scope(operation: str, site: dict, function_exclusions: bool) -> tuple[str, str]:
    for scope, selected in reversed(_EXCLUSIONS.get()):
        if selected is None or operation in selected:
            return scope, "context"
    if function_exclusions:
        function = site["function"]
        if function == "parseval_roles":
            return "excluded_covariance_formation", "function"
        # Live reference forwards may construct descriptors instead of taking
        # precomputed ones as in the original audit. These helpers perform
        # preprocessing only; projection heads execute in separate functions.
        contractions = {"matmul", "bmm", "einsum"}
        if function == "logcov_descriptors" and operation in contractions:
            # This helper combines covariance formation and EVD reconstruction.
            return "excluded_preprocessing", "function"
        if function in {"joint_descriptors", "joint_descriptors_single_evd",
                        "joint_descriptors_2b", "topology_logcov_descriptors"} and operation in contractions:
            return "excluded_covariance_formation", "function"
        if function == "_log_descriptor" and operation in {"matmul", "bmm"}:
            return "excluded_matrix_function", "function"
        if function in {"projected", "projected_series"} and operation in {"matmul", "bmm"}:
            return "excluded_matrix_function", "function"
        if function in {"gain", "outside_outputs"} and operation == "einsum":
            return "excluded_spectral_transform", "function"
    return "active", "default"


class ActiveMacCounter(TorchFunctionMode):
    """Scoped operator observer; ``summary()`` returns JSON-compatible records.

    Function-name exclusions mirror the original math identifiers without any
    dependency on module paths or historical filenames. Set
    ``function_exclusions=False`` to use explicit exclusion contexts only.
    No tensors or absolute source paths are retained by the ledger.
    """

    def __init__(self, *, function_exclusions: bool = True):
        super().__init__()
        self.function_exclusions = function_exclusions
        self.records: list[dict] = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        output = func(*args, **kwargs)
        operation = _OPERATIONS.get(func)
        if operation is None:
            return output

        def argument(index, *names):
            if len(args) > index:
                return args[index]
            for name in names:
                if name in kwargs:
                    return kwargs[name]
            raise TypeError(f"cannot locate argument {index} for {operation}")

        if operation.startswith("conv") or operation == "linear":
            values, weight = argument(0, "input"), argument(1, "weight")
            width = weight.shape[-1] if operation == "linear" else weight[0].numel()
            macs = int(output.numel()) * int(width)
            operands = (values, weight)
        elif operation in {"matmul", "bmm"}:
            operands = (argument(0, "input"), argument(1, "other", "mat2"))
            macs = _matmul_macs(*operands)
        else:
            if not args or not isinstance(args[0], str):
                raise ValueError("profiling requires the string-equation einsum API")
            operands = tuple(args[1:])
            if len(operands) == 1 and isinstance(operands[0], (tuple, list)):
                operands = tuple(operands[0])
            macs = _einsum_macs(args[0], operands, output)
        if macs:
            site = _callsite()
            scope, origin = _scope(operation, site, self.function_exclusions)
            self.records.append({"scope": scope, "scope_origin": origin, "operation": operation,
                                 "macs": int(macs), **site,
                                 "shapes": [*[list(value.shape) for value in operands], list(output.shape)]})
        return output

    def summary(self) -> dict:
        scopes, operations, sources = defaultdict(int), defaultdict(int), defaultdict(int)
        for record in self.records:
            scopes[record["scope"]] += record["macs"]
            if record["scope"] == "active":
                operations[record["operation"]] += record["macs"]
                source = f'{record["module"]}:{record["qualname"]}:{record["line"]}'
                sources[source] += record["macs"]
        return {"active_macs": scopes["active"],
                "active_macs_by_operation": dict(sorted(operations.items())),
                "active_macs_by_source": dict(sorted(sources.items())),
                "excluded_macs_by_scope": {key: value for key, value in sorted(scopes.items()) if key != "active"},
                "records": [dict(record) for record in self.records]}


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return total and trainable registered parameters, counting shared tensors once.

    Includes unused registered parameters; excludes buffers and unregistered
    prepared constants, matching the paper's model.parameters() convention.
    """
    return (sum(p.numel() for p in model.parameters()),
            sum(p.numel() for p in model.parameters() if p.requires_grad))


def cse_reference_components(model: nn.Module, x: torch.Tensor, dataset: str) -> dict:
    """Use the math owner's shared-feature reference for profiling only.

    Delegates to trace_eeg.optimized.reference_components; no graph is copied.
    Supply normalized EEG and an unprepared reference model. Prediction and
    precision evaluation can keep the runtime's original reference wrapper.
    Returns A/E/M/T/C/R plus final_logits. Use result['final_logits'] for LOSO;
    for cross-session compose only the six routes with frozen external gains.
    Never sum result.values(), which would include final_logits a second time.
    """
    from trace_eeg.optimized import reference_components

    return reference_components(model, x, dataset)


def count_profile(model: nn.Module, forward_callable: Callable[[], object], *,
                  function_exclusions: bool = True) -> dict:
    """Execute a supplied frozen forward once and return MACs and parameter counts.

    Runs in evaluation/inference mode, restoring all original module training
    flags even on failure. The caller owns inputs, caches and graph semantics.
    For paper per-trial counts the caller must supply batch size one.
    """
    total, trainable = count_parameters(model)
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.inference_mode(), ActiveMacCounter(function_exclusions=function_exclusions) as counter:
            forward_callable()
        return {**counter.summary(), "parameters_total": total, "parameters_trainable": trainable}
    finally:
        for module, training in modes:
            module.training = training


def count_graphs(reference_model: nn.Module, reference_forward: Callable[[], object],
                 optimized_model: nn.Module, optimized_forward: Callable[[], object], *,
                 function_exclusions: bool = True) -> dict:
    """Count both live graphs; the binary reference callable must share A/M features."""
    reference = count_profile(reference_model, reference_forward, function_exclusions=function_exclusions)
    optimized = count_profile(optimized_model, optimized_forward, function_exclusions=function_exclusions)
    baseline = reference["active_macs"]
    return {"reference": reference, "optimized": optimized,
            "reduction_percent": 100.0 * (1.0 - optimized["active_macs"] / baseline) if baseline else None}
