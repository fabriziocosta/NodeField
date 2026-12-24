"""Compare current inference against a historical checkout using identical weights.

Current and baseline run in separate Python processes, so their modules cannot
shadow each other. Git supplies the historical source; artifacts remain in
the current checkout. This is an optional regression, not a runtime legacy
switch. The ordinary CI smoke test needs no external artifacts.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import io

import numpy as np
import torch

CURRENT = "nodefield.experiments"


def capture(prefix: str, output: Path, count: int):
    a_prefix = prefix + ".artificial" if prefix == CURRENT else prefix
    m_prefix = prefix + ".molecular" if prefix == CURRENT else prefix
    artificial = importlib.import_module(a_prefix + ".artificial_joint_set_generator")
    molecular = importlib.import_module(m_prefix + ".molecular_size_scaling_pipeline")
    generic = importlib.import_module(
        a_prefix + ".artificial_joint_set_reconstruction"
    ).solve_generic
    chemical = importlib.import_module(
        m_prefix + ".run_molecular_nsppk_conditioning"
    ).solve_typed_graph
    torch.set_num_threads(1)

    r = Path(".artifacts/artificial_joint_set/factorial_reverse")
    with np.load(r / "fresh.npz") as data:
        q = np.unique(data["q"], axis=0)[:count]
    net, head = artificial.load_models(
        r / "node_condition_auxiliary", "aux_0.005", head_variant="generic_head_aux_adapted"
    )
    a = artificial.predict_conditions(net, head, q, draw_seed=914)

    with (molecular.ROOT / "throughput_100k_model/proposal-packets.pkl").open("rb") as stream:
        if prefix == "scripts":
            from joblib.externals.cloudpickle import load
        else:
            from nodefield.utils.artifact_io import load_trusted_artifact as load
        requests = load(stream)
    q = np.stack([p["q"] for p, _, _ in requests["tasks"][:count]])
    pipe = molecular.load_pipeline(molecular.ROOT / "packed_100k_model", "joint_set_realizable.pt")
    b, _, _ = molecular.infer_queries(pipe, q, "active_batch")
    result = {}
    for i, p in enumerate(a):
        result[f"a{i}_z"] = p["z"]
        result[f"a{i}_p"] = p["prob"]
        result[f"a{i}_a"] = generic(p["prob"], p["degree"], p["e"])[0]
    for i, p in enumerate(b):
        result[f"m{i}_z"] = p["z"]
        result[f"m{i}_p"] = p["prob"]
        result[f"m{i}_a"] = chemical(
            p["atoms"],
            p["prob"],
            p["degree"],
            p["required_edges"],
            required_edge_count=p["required_edges"],
            bond_count_prior=p["bonds"],
        )[1]
    if any(v is None for v in result.values()):
        raise RuntimeError("A fixed replay request could not be decoded")
    np.savez(output, **result)


def compare(before: Path, after: Path):
    result = {}
    with np.load(before) as a, np.load(after) as b:
        if set(a.files) != set(b.files):
            raise ValueError("Replay query counts differ")
        for f, name in (("a", "artificial"), ("m", "molecular")):
            result[name] = {}
            for kind, metric in (
                ("z", "node_embeddings"),
                ("p", "typed_edge_probabilities"),
                ("a", "decoded_typed_adjacency"),
            ):
                keys = [k for k in a.files if k.startswith(f) and k.endswith("_" + kind)]
                result[name][metric] = dict(
                    requests=len(keys),
                    bitwise_equal=sum(bool(np.array_equal(a[k], b[k])) for k in keys),
                    max_abs_difference=float(max(np.max(np.abs(a[k] - b[k])) for k in keys)),
                )
    return result


def run(baseline="f05538b", count=8):
    if count < 1:
        raise ValueError("Count must be positive")
    root = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip())
    with tempfile.TemporaryDirectory(prefix="nodefield-replay-") as directory:
        tmp = Path(directory)
        archive = subprocess.check_output(["git", "archive", baseline], cwd=root)
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(tmp, filter="data")
        before, after = tmp / "before.npz", tmp / "after.npz"
        # The historical interpreter can use the current module as a driver,
        # but imports the older algorithm and classes from the archived tree.
        driver = Path(__file__).resolve()
        previous = os.environ.get("PYTHONPATH", "")
        env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(tmp), previous)))
        subprocess.run(
            [
                sys.executable,
                str(driver),
                "--capture",
                "scripts",
                "--output",
                str(before),
                "--count",
                str(count),
            ],
            cwd=root,
            env=env,
            check=True,
        )
        capture(CURRENT, after, count)
        result = compare(before, after)
    print(json.dumps(result, indent=2))
    if any(x["requests"] != x["bitwise_equal"] for r in result.values() for x in r.values()):
        raise RuntimeError("Refactor replay is not bitwise identical")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default="f05538b")
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--capture", choices=("scripts", CURRENT))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.capture:
        capture(args.capture, args.output, args.count)
    else:
        run(args.baseline, args.count)
