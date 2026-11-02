"""CPU, batch-size-1 projection benchmark for the two selected Ridge heads.

Launch with VECLIB_MAXIMUM_THREADS=OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=4.
Training and feature preparation are outside the projection measurements.
"""

import argparse
import contextlib
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import resource
import time

import numpy as np
import scipy
import sklearn
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_info

from dataset_utils import load_dataset, split_masks


GROUPS = (48, 4, 8, 12, 1)
THREAD_ENV = ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")


def project(x, weights, bias):
    return x @ weights.T + bias


def dispatch_control(x, weights, bias):
    """Lower-bound loop/dispatch control, not an estimate of pure BLAS overhead."""
    return bias


def projection_plan(weights, bias, group):
    """Basic row slices share parameters; no copied/repacked projection heads."""
    if weights.shape[0] != 48 * 128 or bias.shape != (48 * 128,):
        raise ValueError("Expected 48 layers with 128 expert scores each")
    return [(weights[start * 128:(start + group) * 128],
             bias[start * 128:(start + group) * 128])
            for start in range(0, 48, group)]


def timed_sequence(x, plan, operation=project):
    start = time.perf_counter_ns()
    outputs = []
    for index, (weights, bias) in enumerate(plan):
        outputs.append(operation(x, weights, bias))
        if index == 0:
            first_ns = time.perf_counter_ns() - start
    total_ns = time.perf_counter_ns() - start
    # No concatenation: each score block is available independently on return.
    return total_ns, first_ns, outputs


def distribution(values):
    values = np.asarray(values, dtype=np.float64)
    return {"n": len(values), "mean_us": float(values.mean() / 1000),
            "median_us": float(np.median(values) / 1000),
            "std_us": float(values.std(ddof=1) / 1000) if len(values) > 1 else 0.,
            "p05_us": float(np.percentile(values, 5) / 1000),
            "p95_us": float(np.percentile(values, 95) / 1000),
            "p99_us": float(np.percentile(values, 99) / 1000),
            "min_us": float(values.min() / 1000)}


def build_features(draft, history, predictor):
    draft = draft.astype(np.float32).reshape(1, 4096)
    if predictor == "draft":
        return draft
    return np.concatenate([draft, history.astype(np.float32).reshape(1, 6144)], axis=1)


def validation_samples(data, rng):
    """Four prompts/category, four spread-out passes/prompt; validation only."""
    selected = []
    mask = data["splits"] == "validation"
    for category in sorted(set(data["categories"][mask])):
        prompts = np.unique(data["prompt_ids"][mask & (data["categories"] == category)])
        for prompt in rng.permutation(prompts)[:4]:
            indices = np.flatnonzero(mask & (data["prompt_ids"] == prompt))
            selected.extend(indices[np.unique(np.linspace(0, len(indices) - 1,
                                                          min(4, len(indices)), dtype=int))])
    return np.asarray(selected, dtype=np.int64)


def benchmark(args):
    rng = np.random.default_rng(args.seed)
    data = load_dataset(args.dataset)
    train, validation = split_masks(data, "validation")
    indices = validation_samples(data, rng)
    assert validation[indices].all()
    raw_draft = data["X"][indices].copy()
    raw_history = data["history"][indices].copy()
    samples = [{"row_index": int(i), "prompt_id": str(data["prompt_ids"][i]),
                "category": str(data["categories"][i]),
                "pass_index": int(data["pass_indices"][i])} for i in indices]
    x_train = data["X"][train].astype(np.float32).reshape(-1, 4096)
    if args.predictor == "combined":
        history_train = data["history"][train].astype(np.float32).reshape(-1, 6144)
        x_train = np.concatenate([x_train, history_train], axis=1)
        del history_train
    y_train = data["Y"][train].astype(np.float32).reshape(int(train.sum()), -1)
    workload_hash = str(data["workload_sha256"])
    train_count, validation_count = int(train.sum()), int(validation.sum())
    del data, train, validation
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    alpha = {"draft": 10000., "combined": 30000.}[args.predictor]
    model = Ridge(alpha=alpha, solver="cholesky")
    fit_start = time.perf_counter()
    model.fit(x_train, y_train)
    fit_seconds = time.perf_counter() - fit_start
    del x_train, y_train
    gc.collect()
    print(f"Fit {args.predictor}, alpha={alpha:g}, seconds={fit_seconds:.3f}", flush=True)

    inputs = [scaler.transform(build_features(d, h, args.predictor))
              for d, h in zip(raw_draft, raw_history)]
    plans = {g: projection_plan(model.coef_, model.intercept_, g) for g in GROUPS}
    equivalence = {}
    for group, plan in plans.items():
        max_abs = 0.
        for x in inputs:
            reference = model.predict(x)
            actual = np.concatenate([project(x, w, b) for w, b in plan], axis=1)
            max_abs = max(max_abs, float(np.max(np.abs(reference - actual))))
            np.testing.assert_allclose(actual, reference, rtol=1e-5, atol=1e-5)
        equivalence[str(group)] = {"max_abs_difference": max_abs, "rtol": 1e-5, "atol": 1e-5,
                                   "samples": len(inputs), "passed": True}

    for _ in range(args.warmups):
        x = inputs[int(rng.integers(len(inputs)))]
        for group in rng.permutation(GROUPS):
            timed_sequence(x, plans[int(group)])
    times = {g: {"total": [], "first": [], "calls": [], "call_positions": []}
             for g in GROUPS}
    primary_start, cpu_start = time.perf_counter(), time.process_time()
    for _ in range(args.repeats):
        x = inputs[int(rng.integers(len(inputs)))]
        for group in rng.permutation(GROUPS):
            total, first, outputs = timed_sequence(x, plans[int(group)])
            times[int(group)]["total"].append(total)
            times[int(group)]["first"].append(first)
            del outputs
    primary_wall = time.perf_counter() - primary_start
    primary_cpu = time.process_time() - cpu_start

    # Separate pass so per-call timers do not inflate the primary total timings.
    for _ in range(args.call_repeats):
        x = inputs[int(rng.integers(len(inputs)))]
        for group in rng.permutation(GROUPS):
            for position, (weights, bias) in enumerate(plans[int(group)]):
                start = time.perf_counter_ns()
                output = project(x, weights, bias)
                elapsed = time.perf_counter_ns() - start
                times[int(group)]["calls"].append(elapsed)
                times[int(group)]["call_positions"].append(position)
                del output

    preprocessing = {"feature_construction": [], "standardization": [], "end_to_end": []}
    public_predict, clock_control = [], []
    dispatch = {g: [] for g in GROUPS}
    for _ in range(args.repeats):
        i = int(rng.integers(len(inputs)))
        features = build_features(raw_draft[i], raw_history[i], args.predictor)
        # Interleave with the public prediction call and randomize order to avoid
        # always measuring standardization cold and end-to-end preparation warm.
        for operation in rng.permutation(["feature_construction", "standardization",
                                          "end_to_end", "public_predict"]):
            start = time.perf_counter_ns()
            if operation == "feature_construction":
                output = build_features(raw_draft[i], raw_history[i], args.predictor)
            elif operation == "standardization":
                output = scaler.transform(features)
            elif operation == "end_to_end":
                output = scaler.transform(build_features(raw_draft[i], raw_history[i], args.predictor))
            else:
                output = model.predict(inputs[i])
            elapsed = time.perf_counter_ns() - start
            if operation == "public_predict":
                public_predict.append(elapsed)
            else:
                preprocessing[str(operation)].append(elapsed)
            del output
        for group in rng.permutation(GROUPS):
            elapsed, _, outputs = timed_sequence(inputs[i], plans[int(group)], dispatch_control)
            dispatch[int(group)].append(elapsed)
        start = time.perf_counter_ns()
        clock_control.append(time.perf_counter_ns() - start)

    weights, bias = model.coef_, model.intercept_
    buffers = {"coefficients": weights.nbytes, "intercepts": bias.nbytes,
               "scaler_mean": scaler.mean_.nbytes, "scaler_scale": scaler.scale_.nbytes,
               "scaler_variance": scaler.var_.nbytes}
    results = {}
    for group, timing in times.items():
        plan = plans[group]
        shares = all(np.shares_memory(w, weights) and np.shares_memory(b, bias) for w, b in plan)
        assert shares
        results[str(group)] = {"layers_per_call": group, "calls_per_pass": len(plan),
                              "total": distribution(timing["total"]),
                              "first_layer_available": distribution(timing["first"]),
                              "per_call": distribution(timing["calls"]),
                              "dispatch_control_total": distribution(dispatch[group]),
                              "dispatch_control_median_us_per_call": float(np.median(dispatch[group]) / len(plan) / 1000),
                              "parameter_views_share_memory": shares}
    raw = {}
    for group, timing in times.items():
        for name, values in timing.items():
            raw[f"group{group}_{name}"] = np.asarray(values, dtype=np.int64)
    np.savez_compressed(args.output_dir / "timings.npz", **raw,
                        **{f"preprocess_{k}": np.asarray(v) for k, v in preprocessing.items()},
                        public_predict_ns=np.asarray(public_predict))
    result = {"predictor": args.predictor, "alpha": alpha, "solver": "cholesky", "dtype": str(weights.dtype),
              "batch_size": 1, "fit_intercept": True, "fit_seconds_excluded": fit_seconds,
              "train_passes": train_count, "validation_passes": validation_count,
              "test_evaluated": False, "samples": samples, "seed": args.seed,
              "warmups_per_strategy": args.warmups, "repeats_per_strategy": args.repeats,
              "call_repeats_per_strategy": args.call_repeats,
              "preprocessing_measurement_order": "randomized including public predict",
              "thread_environment": {k: os.environ.get(k) for k in THREAD_ENV},
              "threadpools": threadpool_info(), "platform": platform.platform(),
              "versions": {"numpy": np.__version__, "scipy": scipy.__version__,
                           "scikit_learn": sklearn.__version__, "python": platform.python_version()},
              "clock_resolution_seconds": time.get_clock_info("perf_counter").resolution,
              "clock_pair_control": distribution(clock_control),
              "primary_phase_wall_seconds": primary_wall,
              "primary_phase_cpu_seconds": primary_cpu,
              "parameters_bytes": buffers, "head_parameters_bytes": weights.nbytes + bias.nbytes,
              "parameter_shape": list(weights.shape), "coefficient_strides": list(weights.strides),
              "coefficient_c_contiguous": bool(weights.flags.c_contiguous),
              "equivalence": equivalence, "strategies": results,
              "preprocessing": {k: distribution(v) for k, v in preprocessing.items()},
              "public_sklearn_predict_all": distribution(public_predict),
              "workload_sha256": workload_hash,
              "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    configuration = io.StringIO()
    with contextlib.redirect_stdout(configuration):
        np.show_config()
    result["numpy_build_configuration"] = configuration.getvalue()
    result["benchmark_source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with (args.output_dir / "results.json").open("x") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    print(f"Completed {args.predictor}: {len(inputs)} single-pass inputs; all strategies equivalent", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--predictor", choices=["draft", "combined"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2430)
    parser.add_argument("--warmups", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=500)
    parser.add_argument("--call-repeats", type=int, default=100)
    args = parser.parse_args()
    if any(os.environ.get(k) != "4" for k in THREAD_ENV):
        parser.error("Launch with all three documented thread limits set to 4")
    if min(args.warmups, args.repeats, args.call_repeats) < 1:
        parser.error("Warmup and repetition counts must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    benchmark(args)


if __name__ == "__main__":
    main()
