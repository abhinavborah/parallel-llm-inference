"""Set up this laptop for a two-laptop run, once per session.

It asks which roles this laptop runs (the other laptop gets the rest) and the other
laptop's IP; every answer also has a flag. For the usual layout, Host A with the gateway,
Stage 1 and the dashboard, and Host B with Stage 0:

    uv run python -m pllm.setup --role a --peer <Host B IP>
    uv run python -m pllm.setup --role b --peer <Host A IP>

It writes config/hosts.local.toml from config/hosts.toml with both laptops' addresses,
downloads the model weights if they are missing, prints the Windows firewall rule, runs or
prints the two-way network probe, and prints the PLLM_CONFIG line and the launch command.
It never changes firewall rules.
"""

import argparse
import ipaddress
import json
import os
import re
import socket
import sys
import threading
import tomllib
from pathlib import Path

from pllm import config, launch, models, netcheck

LOCAL_PATH = config.REPO_ROOT / "config" / "hosts.local.toml"
PRESETS = {"a": ["gateway", "stage1"], "b": ["stage0"]}
# The role whose laptop each table's host is on: each supervisor goes with its stage.
# [dashboard] stays at 127.0.0.1: it has no authentication, so it is opened on the
# gateway's laptop only.
TABLES = {
    "gateway": "gateway",
    "stage0": "stage0",
    "stage1": "stage1",
    "supervisor0": "stage0",
    "supervisor1": "stage1",
}
STAGES = {"0": ["stage0"], "1": ["stage1"], "both": ["stage0", "stage1"], "none": []}
DEFAULT_MODEL = "smollm2-135m"
PROBE_WAIT_SECONDS = 300


def ordered(roles) -> list[str]:
    """The roles in the order pllm.launch lists them, without repeats."""
    return [role for role in config.ROLES if role in roles]


def others(roles) -> list[str]:
    return [role for role in config.ROLES if role not in roles]


def parse_ip(text: str, own: set[str]) -> str:
    """An IPv4 address of a laptop on the LAN: not loopback, not 0.0.0.0, not in own."""
    try:
        ip = ipaddress.IPv4Address(text.strip())
    except ValueError:
        raise ValueError(f"{text!r} is not an IPv4 address") from None
    if ip.is_loopback or ip.is_unspecified or ip.is_multicast:
        raise ValueError(f"{ip} is not a LAN address of the other laptop")
    if str(ip) in own:
        raise ValueError(f"{ip} is this laptop's own address; give the other laptop's")
    return str(ip)


def own_ip(peer: str) -> str:
    """This laptop's IPv4 address on the interface that routes to peer.

    Connecting a UDP socket only picks the route; it sends no packet.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.connect((peer, 9))
        return sock.getsockname()[0]


def hosts_text(template: str, mine: list[str], own: str, peer: str, network: str) -> str:
    """The committed hosts file with each host set to the laptop that runs it, and network set.

    The roles in mine are on own, the rest on peer. Ports, limits, split points and
    comments stay as they are, so both laptops get the same file.
    """
    ips = {role: own if role in mine else peer for role in config.ROLES}
    out, section, done = [], None, set()
    for line in template.splitlines(keepends=True):
        if m := re.match(r"\[(\w+)\]\s*$", line):
            section = m[1]
        elif section is None and re.match(r"network\s*=", line):
            line = f"network = {json.dumps(network)}\n"
            done.add("network")
        elif section in TABLES and re.match(r"host\s*=", line):
            line = f'host = "{ips[TABLES[section]]}"\n'
            done.add(section)
        out.append(line)
    missing = {"network", *TABLES} - done
    if missing:
        raise ValueError(f"config/hosts.toml has no line to set for {', '.join(sorted(missing))}")
    return "".join(out)


def layout(text: str) -> str:
    """One line naming the roles on each address, the same on both laptops."""
    data = tomllib.loads(text)
    groups: dict[str, list[str]] = {}
    for role in config.ROLES:
        groups.setdefault(data[role]["host"], []).append(role)
    return "; ".join(f"{', '.join(roles)} on {host}" for host, roles in groups.items())


def host_changes(old: str | None, new: str) -> list[str]:
    """One line per table host: '  name host' when unchanged, else '- old' and '+ new'."""
    try:
        before = tomllib.loads(old) if old is not None else {}
    except tomllib.TOMLDecodeError:  # a hand-edited file that no longer parses
        before = {}
    after = tomllib.loads(new)
    lines = []
    for key in ("network", *TABLES, "dashboard"):
        b, a = before.get(key), after.get(key)
        if isinstance(a, dict):
            b, a = (b or {}).get("host"), a.get("host")
        if b == a:
            lines.append(f"  {key} {a}")
        else:
            if b is not None:
                lines.append(f"- {key} {b}")
            lines.append(f"+ {key} {a}")
    return lines


def write_hosts(path: Path, text: str, force: bool) -> None:
    """Write the hosts file; refuse to replace a different file unless force is set."""
    old = path.read_text(encoding="utf-8") if path.exists() else None
    print(f"{path.name}:")
    for line in host_changes(old, text):
        print(line)
    if old == text:
        print("unchanged")
        return
    if old is not None and not force:
        raise SystemExit(f"{path} exists and differs; pass --force to replace it")
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    try:
        config.load(tmp)  # fail here, not at launch, and keep the old file
    except ValueError:
        tmp.unlink()
        raise
    os.replace(tmp, path)
    print(f"wrote {path}")


def ensure_model(name: str) -> None:
    """Download the model unless every pinned file is present and verified."""
    target = models.MODELS_DIR / name
    try:
        for filename, expected in models.PINNED[name].files.items():
            models.verify(target / filename, expected)
    except (OSError, models.ChecksumError):
        models.main([name])
        return
    print(f"{name}: all files present and verified, no download")


def stage0_fits(name: str) -> bool:
    """Whether the model's Stage 0 weights leave room for KV cache in Host B's budget, the
    check the gateway makes at start (R5.3)."""
    from pllm import gateway, split  # these import torch, so only when needed

    k = config.split_point(name)
    weights = split.stage_weight_bytes(models.MODELS_DIR / name, 0, k)
    try:
        gateway.kv_budget_of(config.host_b_budget(), weights, k, False)
    except ValueError:
        return False
    return True


def launch_command(name: str, mine: list[str], no_kv_admission: bool) -> str | None:
    """The pllm.launch line for this laptop's roles, or None when it runs none."""
    if not mine:
        return None
    command = f"uv run python -m pllm.launch {name} --roles {' '.join(mine)}"
    if "gateway" in mine:
        command += " --dashboard --heartbeat-timeout 5"
        if no_kv_admission:
            command += " --no-kv-admission"
    return command


def firewall_rules(
    programs: list[str], name: str, ports: list[int], peer: str, profile: str
) -> list[str]:
    """The inbound rule under "Windows setup" in running.md, once per python.exe path."""
    local = ",".join(str(p) for p in ports)
    return [
        f'New-NetFirewallRule -DisplayName "{name}" -Direction Inbound -Protocol TCP '
        f'-LocalPort {local} -Program "{program}" -RemoteAddress {peer} -Profile {profile} '
        "-Action Allow"
        for program in programs
    ]


def firewall_step(mine: list[str], peer: str) -> None:
    if not mine:
        print("Firewall: this laptop runs no role, so it needs no rule.")
        return
    if sys.platform != "win32":
        print("Firewall: no rule needed on macOS; allow incoming connections for Python")
        print("  when it asks, the first time a process listens.")
        return
    wanted = netcheck.wanted_ports(mine)
    ports = [port for protocol, port in wanted if protocol == "TCP"]
    profile = "<profile in use>"
    try:
        report = netcheck.firewall(wanted)
        if report["allowed"]:
            profile = ",".join(report["allowed"])
        off = [p for p in report["allowed"] if report["firewall_on"].get(p) is False]
        if off:
            print(f"Firewall: off on {', '.join(off)}, so no rule is needed there.")
    except (OSError, RuntimeError, ValueError) as err:
        print(f"could not read the network profile ({err}); fill it in below")
    print("Firewall on (college Wi-Fi): add this inbound rule from an administrator PowerShell.")
    print("  This script does not change firewall rules. Add every line shown, one per path:")
    name = f"pllm {' '.join(mine)}"
    for line in firewall_rules(netcheck.interpreters(), name, ports, peer, profile):
        print(f"  {line}")
    print(f"  Check with: uv run python -m pllm.netcheck firewall --roles {' '.join(mine)}")


def probe(mine: list[str], theirs: list[str]) -> None:
    """This laptop's half of the two-way TCP probe: serve, wait for the other laptop, probe."""
    hosts = config.load()
    stop = threading.Event()
    threads = []
    try:
        for name in mine:
            port = getattr(hosts, name).port
            try:
                server = netcheck.listen(port)
            except OSError as err:
                msg = f"cannot listen on port {port} ({err}); stop the launcher first"
                raise SystemExit(msg) from None
            threads.append(threading.Thread(target=netcheck.serve_forever, args=(server, stop)))
            threads[-1].start()
            print(f"echoing for {name} on port {port}")
        print("Now run this script with --probe on the other laptop.")
        failed = None
        if theirs:
            print("Waiting for its ports.")
            wait = threading.Timer(PROBE_WAIT_SECONDS, stop.set)
            wait.daemon = True  # so Ctrl+C does not leave it holding the process
            wait.start()
            peer = {name: getattr(hosts, name) for name in theirs}
            reached = netcheck.short_probe(peer, stop, count=1)
            wait.cancel()
            if any("error" in r for r in reached["roles"].values()):
                raise SystemExit(f"the other laptop's ports did not answer: {reached['roles']}")
            try:
                netcheck.main(["probe", "--roles", *theirs])
            except SystemExit as err:
                failed = err
        if mine:
            input("Press Enter once the other laptop has finished its probe. ")
        if failed is not None:
            raise failed
    finally:
        stop.set()
        for t in threads:
            t.join()


def need_terminal(name: str) -> None:
    if not sys.stdin.isatty():
        raise SystemExit(f"{name} is required when not run from a terminal")


def choose(prompt: str, options: list[str], default: str | None = None) -> str:
    """Ask until the answer is one of options; an empty answer takes the default."""
    while True:
        answer = input(prompt).strip().lower() or default
        if answer in options:
            return answer
        print(f"answer one of: {', '.join(options)}")


def ask_roles(args) -> list[str]:
    if args.role:
        return PRESETS[args.role]
    if args.roles is not None:
        return ordered(args.roles)
    need_terminal("--roles or --role")
    gateway = choose("Will this laptop host the gateway (and dashboard)? [y/n] ", ["y", "n"])
    stage = choose("Which stage does this laptop run: 0, 1, both or none? ", list(STAGES))
    return ordered((["gateway"] if gateway == "y" else []) + STAGES[stage])


def ask_peer(args) -> str:
    if args.peer:
        return args.peer
    need_terminal("--peer")
    return input("Other laptop's IP: ").strip()


def ask_model(args) -> str:
    if args.model or not sys.stdin.isatty():
        return args.model or DEFAULT_MODEL
    names = sorted(models.PINNED)
    prompt = f"Which model to download? {', '.join(names)} [{DEFAULT_MODEL}] "
    return choose(prompt, names, DEFAULT_MODEL)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--role", choices=sorted(PRESETS), help="a: gateway stage1; b: stage0")
    which.add_argument(
        "--roles",
        nargs="*",
        choices=config.ROLES,
        help="this laptop's roles; the other gets the rest",
    )
    parser.add_argument("--peer", help="the other laptop's IPv4 address")
    parser.add_argument("--self", dest="own", help="this laptop's address (default: detected)")
    parser.add_argument("--network", default="lan", help="network name for the run records")
    parser.add_argument("--model", choices=sorted(models.PINNED), help=f"default {DEFAULT_MODEL}")
    parser.add_argument("--force", action="store_true", help="replace a different hosts file")
    parser.add_argument("--probe", action="store_true", help="run the two-way TCP probe")
    args = parser.parse_args(argv)

    if not args.network.strip():
        parser.error("--network must not be empty")
    mine = ask_roles(args)
    theirs = others(mine)  # the complement, so no role, and no stage, is on both laptops
    local = launch.this_laptop()
    try:
        peer = parse_ip(ask_peer(args), local)
        try:
            own = args.own or own_ip(peer)
        except OSError as err:
            raise SystemExit(f"no route to {peer} ({err}); pass --self") from None
        own = parse_ip(own, set())
        if own not in local:
            raise ValueError(f"{own} is not an address of this laptop")
        if own == peer:
            raise ValueError(f"{own} is this laptop's own address; give the other laptop's")
    except ValueError as err:
        parser.error(str(err))
    if args.probe and not sys.stdin.isatty():
        parser.error("--probe needs a terminal")
    model = ask_model(args)

    template = config.DEFAULT_PATH.read_text(encoding="utf-8")
    text = hosts_text(template, mine, own, peer, args.network)
    write_hosts(LOCAL_PATH, text, args.force)
    print(f"Layout: {layout(text)}")
    print("  Check that the other laptop prints the same line.")
    if not mine:
        print("This laptop runs no role; the other laptop runs all of them.")
    # Every later step, and netcheck below, reads the file just written.
    os.environ["PLLM_CONFIG"] = str(LOCAL_PATH)

    ensure_model(model)
    no_kv_admission = False
    if {"gateway", "stage0"} & set(mine) and not stage0_fits(model):
        gib = config.host_b_budget().worker_bytes / 2**30
        print(
            f"Warning: the {model} Stage 0 weights leave no room for KV cache in the {gib:.1f} "
            "GiB Host B budget, so the gateway needs --no-kv-admission (see running.md)."
        )
        no_kv_admission = "gateway" in mine
    firewall_step(mine, peer)

    if args.probe:
        probe(mine, theirs)
    else:
        print("Network probe, with PLLM_CONFIG set as below (or run this script with --probe):")
        if mine:
            print(f"  uv run python -m pllm.netcheck serve --roles {' '.join(mine)}")
            print("  (leave it running while the other laptop probes, then Ctrl+C)")
        if theirs:
            print(f"  uv run python -m pllm.netcheck probe --roles {' '.join(theirs)}")

    rel = "config/hosts.local.toml"
    print("In each new terminal, from the repository folder:")
    if sys.platform == "win32":
        print(f'  $env:PLLM_CONFIG = "{rel}"')
    else:
        print(f"  export PLLM_CONFIG={rel}")
    command = launch_command(model, mine, no_kv_admission)
    print(f"  {command}" if command else "  (nothing to launch on this laptop)")


if __name__ == "__main__":
    main()
