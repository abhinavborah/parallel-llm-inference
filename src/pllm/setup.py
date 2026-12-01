"""Set up this laptop for a two-laptop run, once per session.

Host A runs the gateway, Stage 1 and the dashboard; Host B runs Stage 0. On each laptop:

    uv run python -m pllm.setup --role a --peer <Host B IP>
    uv run python -m pllm.setup --role b --peer <Host A IP>

It writes config/hosts.local.toml from config/hosts.toml with both laptops' addresses,
downloads the model weights if they are missing, prints the Windows firewall rule for
Host B, runs or prints the two-way network probe, and prints the PLLM_CONFIG line and the
launch command. It never changes firewall rules.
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
# Which laptop each table's host is on. [dashboard] stays at 127.0.0.1: it has no
# authentication, so it is opened on Host A only.
HOST_OF = {"gateway": "a", "stage0": "b", "stage1": "a", "supervisor0": "b", "supervisor1": "a"}
ROLES = {"a": ["stage1", "gateway"], "b": ["stage0"]}
LAUNCH = {
    "a": "--roles gateway stage1 --dashboard --heartbeat-timeout 5",
    "b": "--roles stage0",
}
PROBE_WAIT_SECONDS = 300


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


def hosts_text(template: str, a_ip: str, b_ip: str, network: str) -> str:
    """The committed hosts file with each host set for the role layout and network set.

    Ports, limits, split points and comments stay as they are, so both laptops get the
    same file.
    """
    ips = {"a": a_ip, "b": b_ip}
    out, section, done = [], None, set()
    for line in template.splitlines(keepends=True):
        if m := re.match(r"\[(\w+)\]\s*$", line):
            section = m[1]
        elif section is None and re.match(r"network\s*=", line):
            line = f"network = {json.dumps(network)}\n"
            done.add("network")
        elif section in HOST_OF and re.match(r"host\s*=", line):
            line = f'host = "{ips[HOST_OF[section]]}"\n'
            done.add(section)
        out.append(line)
    missing = {"network", *HOST_OF} - done
    if missing:
        raise ValueError(f"config/hosts.toml has no line to set for {', '.join(sorted(missing))}")
    return "".join(out)


def host_changes(old: str | None, new: str) -> list[str]:
    """One line per table host: '  name host' when unchanged, else '- old' and '+ new'."""
    try:
        before = tomllib.loads(old) if old is not None else {}
    except tomllib.TOMLDecodeError:  # a hand-edited file that no longer parses
        before = {}
    after = tomllib.loads(new)
    lines = []
    for key in ("network", *HOST_OF, "dashboard"):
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


def firewall_rules(programs: list[str], ports: list[int], peer: str, profile: str) -> list[str]:
    """The inbound rule under "Windows setup" in running.md, once per python.exe path."""
    local = ",".join(str(p) for p in ports)
    return [
        f'New-NetFirewallRule -DisplayName "pllm stage0" -Direction Inbound -Protocol TCP '
        f'-LocalPort {local} -Program "{program}" -RemoteAddress {peer} -Profile {profile} '
        "-Action Allow"
        for program in programs
    ]


def firewall_step(role: str, peer: str, path: Path) -> None:
    if sys.platform != "win32":
        print("Firewall: no rule needed on macOS; allow incoming connections for Python")
        print("  when it asks, the first time a process listens.")
        return
    if role != "b":
        print("Firewall: this script prints a rule for Host B only.")
        return
    hosts = config.load(path)
    ports = [hosts.stage0.port, config.supervisor_endpoint(0, path).port]
    profile = "<profile in use>"
    try:
        report = netcheck.firewall(netcheck.wanted_ports(["stage0"]))
        if report["allowed"]:
            profile = ",".join(report["allowed"])
        off = [p for p in report["allowed"] if report["firewall_on"].get(p) is False]
        if off:
            print(f"Firewall: off on {', '.join(off)}, so no rule is needed there.")
    except (OSError, RuntimeError, ValueError) as err:
        print(f"could not read the network profile ({err}); fill it in below")
    print("Firewall on (college Wi-Fi): add this inbound rule from an administrator PowerShell.")
    print("  This script does not change firewall rules. Add every line shown, one per path:")
    for line in firewall_rules(netcheck.interpreters(), ports, peer, profile):
        print(f"  {line}")
    print("  Check with: uv run python -m pllm.netcheck firewall --roles stage0")


def probe(role: str) -> None:
    """This laptop's half of the two-way TCP probe: serve, wait for the other laptop, probe."""
    mine = ROLES[role]
    theirs = ROLES["b" if role == "a" else "a"]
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
        print("Now run this script with --probe on the other laptop. Waiting for its ports.")
        wait = threading.Timer(PROBE_WAIT_SECONDS, stop.set)
        wait.daemon = True  # so Ctrl+C does not leave it holding the process
        wait.start()
        peer = {name: getattr(hosts, name) for name in theirs}
        reached = netcheck.short_probe(peer, stop, count=1)
        wait.cancel()
        if reached["rtt_ms"] is None or any("error" in r for r in reached["roles"].values()):
            raise SystemExit(f"the other laptop's ports did not answer: {reached['roles']}")
        failed = None
        try:
            netcheck.main(["probe", "--roles", *theirs])
        except SystemExit as err:
            failed = err
        input("Press Enter once the other laptop has finished its probe. ")
        if failed is not None:
            raise failed
    finally:
        stop.set()
        for t in threads:
            t.join()


def ask(value: str | None, prompt: str, name: str) -> str:
    if value:
        return value
    if not sys.stdin.isatty():
        raise SystemExit(f"{name} is required when not run from a terminal")
    return input(prompt).strip()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--role", choices=["a", "b"], help="a: gateway and Stage 1; b: Stage 0")
    parser.add_argument("--peer", help="the other laptop's IPv4 address")
    parser.add_argument("--self", dest="own", help="this laptop's address (default: detected)")
    parser.add_argument("--network", default="lan", help="network name for the run records")
    parser.add_argument("--model", default="smollm2-135m", choices=sorted(models.PINNED))
    parser.add_argument("--force", action="store_true", help="replace a different hosts file")
    parser.add_argument("--probe", action="store_true", help="run the two-way TCP probe")
    args = parser.parse_args(argv)

    role = ask(args.role, "Role, a (gateway and Stage 1) or b (Stage 0): ", "--role").lower()
    if role not in ROLES:
        parser.error(f"role must be a or b, got {role!r}")
    if not args.network.strip():
        parser.error("--network must not be empty")
    local = launch.this_laptop()
    try:
        peer = parse_ip(ask(args.peer, "Other laptop's IP: ", "--peer"), local)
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

    a_ip, b_ip = (own, peer) if role == "a" else (peer, own)
    template = config.DEFAULT_PATH.read_text(encoding="utf-8")
    write_hosts(LOCAL_PATH, hosts_text(template, a_ip, b_ip, args.network), args.force)
    # Every later step, and netcheck below, reads the file just written.
    os.environ["PLLM_CONFIG"] = str(LOCAL_PATH)

    ensure_model(args.model)
    firewall_step(role, peer, LOCAL_PATH)

    if args.probe:
        probe(role)
    else:
        mine, theirs = " ".join(ROLES[role]), " ".join(ROLES["b" if role == "a" else "a"])
        print("Network probe, with PLLM_CONFIG set as below (or run this script with --probe):")
        print(f"  uv run python -m pllm.netcheck serve --roles {mine}")
        print("  (leave it running while the other laptop probes, then Ctrl+C)")
        print(f"  uv run python -m pllm.netcheck probe --roles {theirs}")

    rel = "config/hosts.local.toml"
    print("In each new terminal, from the repository folder:")
    if sys.platform == "win32":
        print(f'  $env:PLLM_CONFIG = "{rel}"')
    else:
        print(f"  export PLLM_CONFIG={rel}")
    print(f"  uv run python -m pllm.launch {args.model} {LAUNCH[role]}")


if __name__ == "__main__":
    main()
