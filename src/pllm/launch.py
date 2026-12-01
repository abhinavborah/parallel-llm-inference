"""Start this laptop's processes: one command, the same on macOS and Windows.

Each role runs through its own entry point, and a stage runs under its supervisor. With no
--roles every process starts on this laptop (single-host mode). Addresses come only from the
hosts file, so moving to another network never changes this command.
"""

import argparse
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterable, Sequence

import psutil

from pllm import batching, config, faults, netcheck, runrecord
from pllm.models import MODELS_DIR, PINNED

log = logging.getLogger("pllm.launch")

STOP_SECONDS = 40.0  # longer than the supervisor's own 30 s stop
if sys.platform == "win32":
    # A signal reaches a child on Windows only through its own process group.
    STOP_SIGNAL = signal.CTRL_BREAK_EVENT
    GROUP = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
else:
    STOP_SIGNAL = signal.SIGINT
    GROUP = {"start_new_session": True}


def default_threads(roles: Iterable[str], cores: int | None = None) -> int:
    """Physical cores shared by this laptop's stages, so on one host each gets half (R8.9)."""
    cores = cores or psutil.cpu_count(logical=False) or os.cpu_count() or 1
    stages = sum(role != "gateway" for role in roles)
    return max(1, cores // max(1, stages))


def commands(
    model: str,
    roles: Iterable[str],
    threads: int,
    dashboard: bool = False,
    hop_delay_control: bool = False,
    heartbeat_timeout: float | None = None,
    gateway_args: Sequence[str] = (),
    split_point: int | None = None,
    no_kv_admission: bool = False,
) -> dict[str, list[str]]:
    """The command of each role in start order: the stages register with the gateway. With
    dashboard, the gateway also serves the live page. With hop_delay_control, the gateway
    and Stage 1 take the X4 hop delay from runs/hop_delay_ms (pllm.x4). heartbeat_timeout
    goes to the gateway, which checks its range. split_point, if given, goes to the
    gateway and to every stage in place of the hosts file's (split sweeps). no_kv_admission
    turns the gateway's Host B KV admission off (R5.3). gateway_args are added to the
    gateway's command."""
    wanted = set(roles)
    out = {}
    for role in config.ROLES:
        if role not in wanted:
            continue
        if role == "gateway":
            out[role] = [sys.executable, "-m", "pllm.gateway", model]
            if dashboard:
                out[role].append("--dashboard")
            if hop_delay_control:
                out[role].append("--hop-delay-control")
            if heartbeat_timeout is not None:
                out[role] += ["--heartbeat-timeout", str(heartbeat_timeout)]
            if no_kv_admission:
                out[role].append("--no-kv-admission")
            out[role] += gateway_args
        else:
            stage = role.removeprefix("stage")
            out[role] = [
                sys.executable,
                "-m",
                "pllm.supervisor",
                model,
                "--stage",
                stage,
                "--threads",
                str(threads),
            ]
            if hop_delay_control and stage == "1":
                out[role].append("--hop-delay-control")
        if split_point is not None:
            out[role] += ["--split-point", str(split_point)]
    return out


def this_laptop() -> set[str]:
    return {a.address for addrs in psutil.net_if_addrs().values() for a in addrs}


def elsewhere(hosts: config.HostConfig, roles: Iterable[str], local: set[str]) -> list[str]:
    """Roles whose address in the hosts file is not this laptop's, with that address."""

    def is_local(host: str) -> bool:
        try:
            return socket.gethostbyname(host) in local
        except OSError:
            return False

    return [
        f"{role} ({getattr(hosts, role).host})"
        for role in roles
        if not is_local(getattr(hosts, role).host)
    ]


def _stop(children: dict[str, subprocess.Popen]) -> None:
    order = list(reversed(children.items()))
    for _, child in order:
        try:
            child.send_signal(STOP_SIGNAL)
        except OSError:  # it exited just now; the others must still be stopped
            pass
    deadline = time.monotonic() + STOP_SECONDS
    for role, child in order:
        try:
            child.wait(max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            log.warning("%s did not stop; killing its process tree", role)
            faults.kill(child.pid)
            child.wait()


def run(to_start: dict[str, list[str]], done: threading.Event, poll: float = 0.2) -> int:
    """Start each command in order and stop them all when done is set or any one exits.

    A process that exits by itself ends the run: a supervisor never exits on its worker's
    behalf, so this means a real failure. Returns 0 for a requested stop, otherwise 1.
    """
    children: dict[str, subprocess.Popen] = {}
    try:
        for role, command in to_start.items():
            children[role] = subprocess.Popen(command, cwd=config.REPO_ROOT, **GROUP)
            log.info("started %s, pid %d", role, children[role].pid)
        while not done.wait(poll):  # a timeout, so a signal handler can run while this waits
            for role, child in children.items():
                if child.poll() is not None:
                    log.error("%s exited with code %s; stopping", role, child.returncode)
                    return 1
        return 0
    finally:
        _stop(children)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Start this laptop's processes.")
    parser.add_argument("model", choices=sorted(PINNED))
    parser.add_argument(
        "--roles",
        nargs="+",
        choices=config.ROLES,
        default=list(config.ROLES),
        help="what runs on this laptop (default: everything, single-host mode)",
    )
    parser.add_argument("--threads", type=int, help="torch threads per stage")
    parser.add_argument("--admission-queue", metavar="N|off", help="passed to the gateway")
    parser.add_argument("--credits", type=int, help="passed to the gateway")
    parser.add_argument(
        "--split-point",
        type=int,
        metavar="K",
        help="X9: run this split instead of the committed one; give both laptops the same K",
    )
    parser.add_argument(
        "--dashboard",
        action="store_true",
        help="the gateway also serves the live dashboard (it can kill and freeze workers)",
    )
    parser.add_argument(
        "--hop-delay-control",
        action="store_true",
        help="X4: the gateway and Stage 1 take their hop delay from runs/hop_delay_ms",
    )
    parser.add_argument(
        "--heartbeat-timeout",
        type=float,
        metavar="SECONDS",
        help="passed to the gateway: no Beat for this long declares a stage dead",
    )
    parser.add_argument(
        "--no-kv-admission",
        action="store_true",
        help="passed to the gateway: admit requests without checking Host B's KV budget",
    )
    parser.add_argument(
        "--max-batch",
        metavar="B",
        help="passed to the gateway: decode steps a stage may run in one call (default 1)",
    )
    parser.add_argument(
        "--batch-window-ms",
        metavar="W",
        help="passed to the gateway: how long a stage waits to fill a batch (default 0)",
    )
    parser.add_argument(
        "--batch-control",
        action="store_true",
        help="X8: the gateway takes its micro-batch setting from runs/batch (pllm.x8)",
    )
    args = parser.parse_args(argv)
    if args.threads is not None and args.threads < 1:
        parser.error("--threads must be at least 1")
    if args.hop_delay_control and not {"gateway", "stage1"} <= set(args.roles):
        parser.error("--hop-delay-control needs the gateway and stage1 roles on this laptop")
    if args.dashboard and "gateway" not in args.roles:
        parser.error("--dashboard needs the gateway role on this laptop")
    if args.heartbeat_timeout is not None and "gateway" not in args.roles:
        parser.error("--heartbeat-timeout needs the gateway role on this laptop")
    if args.no_kv_admission and "gateway" not in args.roles:
        parser.error("--no-kv-admission needs the gateway role on this laptop")
    if args.heartbeat_timeout is not None and not 0 < args.heartbeat_timeout < float("inf"):
        parser.error("--heartbeat-timeout must be a positive number of seconds")
    gateway_args = []  # the gateway checks the values
    if args.admission_queue is not None:
        gateway_args += ["--admission-queue", args.admission_queue]
    if args.credits is not None:
        gateway_args += ["--credits", str(args.credits)]
    if gateway_args and "gateway" not in args.roles:
        parser.error("--admission-queue and --credits need the gateway role on this laptop")
    batch_args = []
    if args.max_batch is not None:
        batch_args += ["--max-batch", args.max_batch]
    if args.batch_window_ms is not None:
        batch_args += ["--batch-window-ms", args.batch_window_ms]
    if args.batch_control:
        batch_args.append("--batch-control")
    if batch_args and "gateway" not in args.roles:
        parser.error("the micro-batch flags need the gateway role on this laptop")
    gateway_args += batch_args
    try:
        hosts = config.load()
        split = config.split_point(args.model) if args.split_point is None else args.split_point
    except (ValueError, OSError) as err:
        parser.error(str(err))
    wrong = elsewhere(hosts, args.roles, this_laptop())
    if wrong:
        parser.error(f"the hosts file does not place these on this laptop: {', '.join(wrong)}")
    # A stage that cannot load is restarted for ever by its supervisor, so refuse here.
    missing = [f for f in PINNED[args.model].files if not (MODELS_DIR / args.model / f).is_file()]
    if missing:
        parser.error(
            f"model files missing ({', '.join(sorted(missing))}): "
            f"uv run python -m pllm.models {args.model}"
        )

    if args.split_point is not None:
        # refused here, since a supervisor would restart a stage with a bad k for ever;
        # read as JSON so the launcher does not import torch
        text = (MODELS_DIR / args.model / "config.json").read_text(encoding="utf-8")
        layers = json.loads(text)["num_hidden_layers"]
        if not 1 <= args.split_point <= layers - 1:
            parser.error(f"--split-point must be from 1 to {layers - 1}")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    threads = args.threads or default_threads(args.roles)
    done = threading.Event()
    # SIGBREAK exists on Windows only. SIGHUP is a closed terminal: the children are in their
    # own sessions, so without this they would outlive the launcher and keep their ports.
    for name in ("SIGINT", "SIGTERM", "SIGBREAK", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), lambda *_: done.set())

    with runrecord.record(
        "launch",
        model=args.model,
        revision=PINNED[args.model].revision,
        split=split,
        threads=threads,
    ) as rec:
        rec["roles"] = list(args.roles)
        rec["hop_delay_control"] = args.hop_delay_control
        if args.hop_delay_control:  # start at 0 ms: a file left by an earlier run is removed
            control = faults.HOP_DELAY_FILE
            held = [faults.held_path(control, name) for name in faults.CONTROLLED]
            for path in (control, *faults.ack_paths(control), *held):
                path.unlink(missing_ok=True)
        if args.batch_control:  # start unbatched: a file left by an earlier run is removed
            batching.BATCH_FILE.unlink(missing_ok=True)
            faults.ack_path(batching.BATCH_FILE, "gateway").unlink(missing_ok=True)
        power = rec["power"]
        log.info(
            "network %s, available memory %.2f GiB, power %s",
            rec["network"],
            rec["available_memory_bytes"] / 1024**3,
            power,
        )
        if power is not None and not power["plugged_in"]:
            log.warning("on battery: use the same power state for every run")
        rec["heartbeat_timeout_s"] = args.heartbeat_timeout
        # Preset, so the record's keys do not change while the probe thread fills them.
        rec["probe"] = None
        other = {r: getattr(hosts, r) for r in config.ROLES if r not in args.roles}
        prober = threading.Thread(target=_probe_other_laptop, args=(rec, other, done))
        if other:
            prober.start()
        to_start = commands(
            args.model,
            args.roles,
            threads,
            args.dashboard,
            hop_delay_control=args.hop_delay_control,
            heartbeat_timeout=args.heartbeat_timeout,
            gateway_args=gateway_args,
            split_point=args.split_point,
            no_kv_admission=args.no_kv_admission,
        )
        try:
            code = run(to_start, done)
        finally:
            done.set()
            if other:
                prober.join()
        if code:
            raise SystemExit(code)


def _probe_other_laptop(rec: dict, endpoints: dict, done: threading.Event) -> None:
    """Record a short round trip to the other laptop's ports once they answer."""
    result = netcheck.short_probe(endpoints, done)
    for role, r in result["roles"].items():
        if "error" in r:
            log.warning("no round trip to %s at %s: %s", role, r["address"], r["error"])
        else:
            log.info("round trip to %s at %s: median %.2f ms", role, r["address"], r["median_ms"])
    rec["probe"], rec["rtt_ms"] = result, result["rtt_ms"]


if __name__ == "__main__":
    main()
