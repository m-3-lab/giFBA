"""Checkpointing, run selection and provenance for the dFBA benchmark cluster scripts.

`VACC_Benchmark_AH_BI.py` and `VACC_Benchmark_dfba_N_orgs.py` import this module from
the same folder. Each benchmark run is one JSON log named `<run_id>.json`. A fresh run
samples its parameters and takes the SLURM job ID as its run ID. A rerun reads an
existing log, keeps its sampled parameters and models, and re-runs the giFBA stage, the
dFBA stage or both, writing back under the same run ID.

Run as a script to print run IDs that match a status, for use as a `--run-list` file:

    python benchmark_checkpoint.py Benchmark_AH_BI_OCfix_12152026 --status failed dfba_stale > reruns.txt
"""

import argparse
import inspect
import json
import logging
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

STAGES = ("all", "gifba", "dfba")

#: Log key that marks a log written with checkpoint support. Older logs lack the
#: derived base medium and (for AH_BI) list model names out of load order, so they
#: cannot be resumed reproducibly.
HISTORY_KEY = "stage_history"


# Command line and run selection
def parse_args(default_output_dir: str, description: str | None = None) -> argparse.Namespace:
    """
    Parse the benchmark script's command line.

    Args:
        default_output_dir (str): Results folder used when `--output-dir` is not given.
        description (str, optional): Help text, usually the script's docstring.

    Returns:
        argparse.Namespace: `stage`, `run_id`, `run_list`, `source_dir` and `output_dir`.
            `source_dir` falls back to `output_dir`.

    Raises:
        SystemExit: If `--stage gifba` or `--stage dfba` is given without a run to resume,
            or both `--run-id` and `--run-list` are given.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--stage", choices=STAGES, default="all",
        help="Which simulations to run. 'gifba' or 'dfba' re-run one stage of an existing run "
             "and need --run-id or --run-list. Default: all.",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--run-id", help="Resume this run: reads <source-dir>/<run-id>.json.")
    selection.add_argument(
        "--run-list",
        help="File with one run ID per line (blank lines and #-comments skipped). Array task "
             "N (SLURM_ARRAY_TASK_ID, counted from 1) resumes the N-th ID.",
    )
    parser.add_argument("--source-dir", help="Folder holding the logs to resume. Default: --output-dir.")
    parser.add_argument("--output-dir", default=default_output_dir,
                        help=f"Folder results are written to. Default: {default_output_dir}.")
    args = parser.parse_args()

    if args.stage != "all" and args.run_id is None and args.run_list is None:
        parser.error(f"--stage {args.stage} re-runs part of an existing run; give --run-id or --run-list.")
    args.source_dir = args.source_dir or args.output_dir
    return args


def select_run_id(args: argparse.Namespace) -> str | None:
    """
    Pick the run to resume, or None for a fresh run.

    Args:
        args (argparse.Namespace): Parsed arguments from `parse_args()`.

    Returns:
        str | None: The run ID from `--run-id`, the line of `--run-list` matching this array
            task, or None when neither is given.

    Raises:
        RuntimeError: If `--run-list` is used outside a SLURM array task, or the task number
            is past the end of the list.
    """
    if args.run_id is not None:
        return args.run_id
    if args.run_list is None:
        return None

    # read the run list, skipping blanks and comments
    with open(args.run_list) as f:
        run_ids = [line.strip() for line in f if line.strip() and not line.lstrip().startswith("#")]

    # array task N (from 1) takes the N-th run ID
    task_id = os.environ.get("SLURM_ARRAY_TASK_ID")
    if task_id is None:
        raise RuntimeError("--run-list needs a SLURM array task (SLURM_ARRAY_TASK_ID is not set).")
    position = int(task_id)
    if not 1 <= position <= len(run_ids):
        raise RuntimeError(
            f"Array task {position} is outside {args.run_list}, which lists {len(run_ids)} runs. "
            f"Submit with --array=1-{len(run_ids)}."
        )
    return run_ids[position - 1]


def new_job_id() -> str:
    """Return `<array job>_<task>` for a SLURM array task, or `local_run` outside SLURM."""
    array_job_id = os.environ.get("SLURM_ARRAY_JOB_ID")
    task_id = os.environ.get("SLURM_ARRAY_TASK_ID")
    return f"{array_job_id}_{task_id}" if array_job_id else "local_run"


# Checkpoint files
def load_run_log(source_dir: str, run_id: str) -> dict:
    """
    Read an existing run log so one of its stages can be re-run.

    Args:
        source_dir (str): Folder holding the log.
        run_id (str): Run ID, the log's file name without `.json`.

    Returns:
        dict: The log, as written by `write_log()`.

    Raises:
        FileNotFoundError: If `<source_dir>/<run_id>.json` does not exist.
        ValueError: If the log was written before checkpoint support (no `stage_history`).
    """
    path = Path(source_dir) / f"{run_id}.json"
    with path.open() as f:
        logs = json.load(f)
    if HISTORY_KEY not in logs:
        raise ValueError(
            f"{path} was written before checkpoint support: it has no derived base medium, and "
            "AH_BI logs list model names out of load order. Start a fresh run instead."
        )
    return logs


def backup_run_log(output_dir: str, run_id: str) -> Path | None:
    """
    Copy an existing log to `<output_dir>/replaced/` before a rerun overwrites it.

    The analysis reads only `<output_dir>/*.json`, so backups in the subfolder are ignored.

    Args:
        output_dir (str): Results folder the rerun writes to.
        run_id (str): Run ID of the log.

    Returns:
        Path | None: The backup's path, or None if there was nothing to back up.
    """
    current = Path(output_dir) / f"{run_id}.json"
    if not current.exists():
        return None
    # microseconds keep two reruns started within the same second from sharing a backup name
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    backup = Path(output_dir) / "replaced" / f"{run_id}_{stamp}.json"
    backup.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(current, backup)
    return backup


def write_log(logs: dict, output_file: str) -> None:
    """
    Write the log atomically, so a job killed mid-write never leaves a truncated JSON.

    Args:
        logs (dict): The run log.
        output_file (str): Destination path.
    """
    # write to a temporary file, then swap it in with an atomic rename
    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
    tmp_file = f"{output_file}.tmp"
    with open(tmp_file, "w") as f:
        json.dump(logs, f, indent=4)
    os.replace(tmp_file, output_file)
    return


def start_stage(logs: dict, stage: str, job_id: str) -> dict:
    """
    Append an entry for this job to the log's stage history.

    Args:
        logs (dict): The run log, modified in place.
        stage (str): "all", "gifba" or "dfba".
        job_id (str): SLURM job running this stage, from `new_job_id()`.

    Returns:
        dict: The new history entry; pass it to `finish_stage()`.
    """
    entry = {
        "stage": stage,
        "job_id": job_id,
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "finished": None,
        "status": "running",
        **gifba_provenance(),
    }
    logs.setdefault(HISTORY_KEY, []).append(entry)
    return entry


def finish_stage(entry: dict, status: str) -> None:
    """Stamp a stage-history entry with its end time and final status."""
    entry["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    entry["status"] = status
    return


def setup_logging() -> logging.Logger:
    """Log timestamped progress to stdout, which SLURM writes to the job's .out file."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
    )
    return logging.getLogger("dfba_benchmark")


# giFBA provenance and overconsumption diagnostics
def check_gifba_has_oc_fix(gifba_object_class: type) -> None:
    """
    Stop the run if this node's gifba predates the current overconsumption correction.

    The version number has stayed at 0.3.0 through these changes, so check for what each one
    changed instead:

    - the overconsumption fix added `_apply_oc_action`;
    - removing the brentq cap method dropped `_optim_method_x`, so every run uses the Newton cap
      with lazy minimum-viable-uptake LPs and `gifba_pfba_calls` is comparable across runs;
    - the minimum-viable-uptake LP keeps an existing floor on the objective reaction
      (`max(objective.lower_bound, GROWTH_MIN_OBJ)`).

    Args:
        gifba_object_class (type): `gifba.gifbaObject`.

    Raises:
        RuntimeError: If any of the three changes is missing.
    """
    missing = []
    if not hasattr(gifba_object_class, "_apply_oc_action"):
        missing.append("the overconsumption fix (_apply_oc_action)")
    if hasattr(gifba_object_class, "_optim_method_x"):
        missing.append("removal of the optim cap method (_optim_method_x still present)")
    try:
        mvu_source = inspect.getsource(gifba_object_class._min_viable_uptake)
    except (AttributeError, OSError, TypeError):
        mvu_source = ""
    if "max(objective.lower_bound" not in mvu_source:
        missing.append("the minimum-viable-uptake floor fix in _min_viable_uptake")
    if missing:
        raise RuntimeError(
            "gifba on this node is out of date; it lacks " + "; ".join(missing) + ". "
            "Reinstall gifba from the current main branch before running the benchmark."
        )
    return


def gifba_provenance() -> dict[str, str | None]:
    """
    Record which gifba build is installed.

    pip stores the source of a VCS or editable install in `direct_url.json`. A VCS install
    records the commit there; for an editable install the commit is read from the
    checkout with `git rev-parse`.

    Returns:
        dict[str, str | None]: `gifba_version`, `gifba_source` (install URL, or None for a
            plain index install) and `gifba_commit` (None when it cannot be determined).
    """
    try:
        dist = metadata.distribution("gifba")
    except metadata.PackageNotFoundError:
        return {"gifba_version": None, "gifba_source": None, "gifba_commit": None}
    info = {"gifba_version": dist.version, "gifba_source": None, "gifba_commit": None}

    # read the install source pip recorded, if any
    direct_url = dist.read_text("direct_url.json")
    if direct_url is None:
        return info
    url_info = json.loads(direct_url)
    info["gifba_source"] = url_info.get("url")
    info["gifba_commit"] = url_info.get("vcs_info", {}).get("commit_id")

    # editable install: ask the local checkout for its commit
    if info["gifba_commit"] is None and str(info["gifba_source"]).startswith("file://"):
        checkout = info["gifba_source"][len("file://"):]
        try:
            info["gifba_commit"] = subprocess.run(
                ["git", "-C", checkout, "rev-parse", "HEAD"],
                capture_output=True, text=True, check=True,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    return info


def summarize_oc(community: object) -> dict:
    """
    Collect the overconsumption corrections giFBA made, for the JSON log.

    Args:
        community (gifba.gifbaObject): A community after `run_gifba()`.

    Returns:
        dict: `gifba_oc_caps`, `gifba_oc_lifts` and `gifba_oc_refills` (counts over all
            iterations), `gifba_oc_unresolved` (metabolites that hit `oc_max_reruns`, as
            `{"iteration", "exchange", "ratio"}`), `gifba_oc_max_reruns`, `gifba_oc_rounding`
            and `gifba_growth_min_obj` (the settings the run used, since their defaults may
            change) and `gifba_oc_log` (every correction, see `gifbaObject.oc_log`).
    """
    from gifba.config import GROWTH_MIN_OBJ

    actions = [entry["action"] for entry in community.oc_log]
    return {
        "gifba_oc_caps": actions.count("cap"),
        "gifba_oc_lifts": actions.count("lift"),
        "gifba_oc_refills": actions.count("refill"),
        "gifba_oc_unresolved": community.oc_unresolved,
        "gifba_oc_max_reruns": community.oc_max_reruns,
        "gifba_oc_rounding": community.oc_rounding,
        "gifba_growth_min_obj": GROWTH_MIN_OBJ,
        "gifba_oc_log": community.oc_log,
    }


def same_base_media(old: dict[str, float] | None, new: dict[str, float], tol: float = 1e-9) -> bool:
    """
    Check whether a rerun of giFBA derived the same base medium the stored dFBA used.

    Args:
        old (dict[str, float] | None): `base_env_fluxes` from the log before the rerun.
        new (dict[str, float]): `base_env_fluxes` from the rerun.
        tol (float, optional): Largest allowed absolute difference. Defaults to 1e-9.

    Returns:
        bool: True if both cover the same exchanges with values within `tol`.
    """
    if old is None or set(old) != set(new):
        return False
    return all(abs(old[ex_id] - new[ex_id]) <= tol for ex_id in new)


# Run lists
def main() -> None:
    """Print the run IDs in a results folder whose status matches, or count runs per status."""
    parser = argparse.ArgumentParser(description="List benchmark run IDs by status.")
    parser.add_argument("results_dir", help="Folder of <run_id>.json logs.")
    parser.add_argument(
        "--status", nargs="+",
        help="Statuses to select, e.g. failed dfba_stale. A value ending in '*' matches as a "
             "prefix (dfba_in_progress_*). Without it, print how many runs have each status.",
    )
    args = parser.parse_args()

    # read every run's status
    statuses = {}
    for path in sorted(Path(args.results_dir).glob("*.json")):
        with path.open() as f:
            statuses[path.stem] = str(json.load(f).get("status"))

    # no filter: summarize, grouping in-progress dFBA checkpoints together
    if not args.status:
        counts = {}
        for status in statuses.values():
            key = "dfba_in_progress_*" if status.startswith("dfba_in_progress_") else status
            counts[key] = counts.get(key, 0) + 1
        for key, count in sorted(counts.items()):
            print(f"{key}: {count}")
        print(f"total: {len(statuses)}")
        return

    for run_id, status in statuses.items():
        for wanted in args.status:
            matches = status.startswith(wanted[:-1]) if wanted.endswith("*") else status == wanted
            if matches:
                print(run_id)
                break
    return


if __name__ == "__main__":
    main()
