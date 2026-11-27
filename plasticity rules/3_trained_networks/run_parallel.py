"""Run the conditions of notebook 3.2 or 3.3 in parallel processes.

A plastic run is bound by snnlab's per-step work on one 803k-synapse projection
(about 11-13 ms per step), which uses few cores. Several runs side by side
therefore finish sooner than one after another. Each condition is saved exactly
where the notebook looks for it, under the same settings key, so the notebook
then loads every result instead of simulating it. Use the same stream, preset
and options as in the notebook; a mismatch is harmless: the notebook then
simulates the condition itself.

Order: the frozen runs (they give the homeostasis goals), the trained networks'
accuracy, then every plastic condition with its accuracy, in parallel.

From the repository root:

    caffeinate -i uv run python "plasticity rules/3_trained_networks/run_parallel.py" --stream one_digit
    caffeinate -i uv run python "plasticity rules/3_trained_networks/run_parallel.py" --stream ten_digits

Options: --preset smoke|full, --workers N (default 3), --threads T (torch threads
per worker; default: cores // workers), --networks ping coba, --conditions ...,
--digit 2, --different-images, --per-class 5, --rerun.

To add conditions to a stream that has already run, name them; everything saved
before (frozen runs, accuracies, other conditions) is loaded, not simulated:

    caffeinate -i uv run python "plasticity rules/3_trained_networks/run_parallel.py" --stream one_digit --conditions additive_network vr_paper_speed
"""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))

import torch  # noqa: E402

import trained_networks as tn  # noqa: E402


def _options(args):
    return dict(
        digit=args.digit, same_image=not args.different_images, per_class=args.per_class
    )


def _work(job):
    """One condition of one network in a fresh process: simulate, then accuracy."""
    stream, preset, networks, options, network, condition, threads, rerun = job
    torch.set_num_threads(threads)
    exp = tn.setup(stream, preset, tuple(networks), **options)
    result, loaded, seconds = tn.run_condition(exp, network, condition, rerun=rerun)
    tick = time.perf_counter()
    tn.accuracy_for(exp, network, condition, result, rerun=rerun)
    return dict(
        network=network,
        condition=condition,
        loaded=loaded,
        minutes=seconds / 60,
        accuracy_minutes=(time.perf_counter() - tick) / 60,
        ms_per_step=float(result["ms_per_step"]),
    )


def _run(jobs, workers):
    done = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_work, job): job for job in jobs}
        for future in as_completed(futures):
            row = future.result()
            done.append(row)
            print(
                f"  {row['network']:5s} {row['condition']:12s} "
                f"{'loaded' if row['loaded'] else 'simulated'} in {row['minutes']:6.1f} min "
                f"({row['ms_per_step']:5.2f} ms/step), accuracy {row['accuracy_minutes']:4.1f} min",
                flush=True,
            )
    return done


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--stream", choices=list(tn.STREAMS), required=True)
    parser.add_argument("--preset", choices=list(tn.PRESETS), default="full")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--networks", nargs="+", default=["ping", "coba"])
    parser.add_argument("--conditions", nargs="+", default=list(tn.CONDITIONS))
    parser.add_argument("--digit", type=int, default=2)
    parser.add_argument("--different-images", action="store_true")
    parser.add_argument("--per-class", type=int, default=5)
    parser.add_argument("--rerun", action="store_true")
    args = parser.parse_args()
    threads = args.threads or max(1, (os.cpu_count() or 1) // args.workers)
    options = _options(args)
    started = time.perf_counter()
    print(
        f"{args.stream}, preset {args.preset}: {args.workers} workers x {threads} threads",
        flush=True,
    )

    exp = tn.setup(args.stream, args.preset, tuple(args.networks), **options)
    print(f"results -> {exp.out}", flush=True)

    def jobs(conditions):
        return [
            (
                args.stream,
                args.preset,
                args.networks,
                options,
                n,
                c,
                threads,
                args.rerun,
            )
            for n in args.networks
            for c in conditions
        ]

    print("frozen runs:", flush=True)
    _run(jobs(["frozen"]), min(args.workers, len(args.networks)))
    print("trained accuracy:", flush=True)
    for n in args.networks:
        tick = time.perf_counter()
        tn.trained_predictions(exp, n, rerun=args.rerun)
        print(f"  {n}: {(time.perf_counter() - tick) / 60:.1f} min", flush=True)
    plastic = [c for c in args.conditions if c != "frozen"]
    print(f"plastic runs ({len(plastic) * len(args.networks)}):", flush=True)
    _run(jobs(plastic), args.workers)
    print(f"all done in {(time.perf_counter() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
