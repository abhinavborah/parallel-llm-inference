import io
import json
import socket
import threading

import pytest

from pllm import config, launch, netcheck, runrecord, setup

A_IP, B_IP = "192.168.1.10", "192.168.1.20"
TEMPLATE = config.DEFAULT_PATH.read_text(encoding="utf-8")


def write(tmp_path, mine=("gateway", "stage1"), network="college-wifi"):
    path = tmp_path / "hosts.local.toml"
    setup.write_hosts(path, setup.hosts_text(TEMPLATE, mine, A_IP, B_IP, network), force=False)
    return path


def test_hosts_file_follows_the_role_layout(tmp_path):
    path = write(tmp_path)
    hosts = config.load(path)
    committed = config.load(config.DEFAULT_PATH)
    assert hosts.network == "college-wifi"
    assert (hosts.gateway.host, hosts.stage1.host, hosts.stage0.host) == (A_IP, A_IP, B_IP)
    for role in config.ROLES:
        assert getattr(hosts, role).port == getattr(committed, role).port
    # What the demo needs: each supervisor with its stage, the dashboard on 127.0.0.1.
    assert config.supervisor_endpoint(0, path) == config.Endpoint(B_IP, 50061)
    assert config.supervisor_endpoint(1, path) == config.Endpoint(A_IP, 50062)
    assert config.dashboard_endpoint(path) == config.Endpoint("127.0.0.1", 50080)


def test_only_host_and_network_lines_change():
    text = setup.hosts_text(TEMPLATE, ["gateway", "stage1"], A_IP, B_IP, "lan")
    keep = ("host =", "network =")
    assert [line for line in text.splitlines() if not line.startswith(keep)] == [
        line for line in TEMPLATE.splitlines() if not line.startswith(keep)
    ]
    assert text.count('host = "127.0.0.1"') == 1  # the dashboard


@pytest.mark.parametrize(
    "mine",
    [[], ["gateway"], ["stage0"], ["stage1"], ["gateway", "stage0"], ["stage0", "stage1"]],
)
def test_the_other_laptop_gets_the_rest_and_writes_the_same_file(mine):
    theirs = setup.others(mine)
    assert sorted(mine + theirs) == sorted(config.ROLES)
    here = setup.hosts_text(TEMPLATE, mine, A_IP, B_IP, "lan")
    there = setup.hosts_text(TEMPLATE, theirs, B_IP, A_IP, "lan")
    assert here == there
    assert setup.layout(here) == setup.layout(there)


def test_layout_line():
    text = setup.hosts_text(TEMPLATE, ["gateway", "stage1"], A_IP, B_IP, "lan")
    assert setup.layout(text) == f"gateway, stage1 on {A_IP}; stage0 on {B_IP}"
    text = setup.hosts_text(TEMPLATE, [], A_IP, B_IP, "lan")
    assert setup.layout(text) == f"gateway, stage0, stage1 on {B_IP}"


@pytest.fixture
def quiet_main(monkeypatch):
    """main without downloads, firewall queries or the KV check, as a laptop at A_IP."""
    monkeypatch.setattr(setup, "ensure_model", lambda name: None)
    monkeypatch.setattr(setup, "firewall_step", lambda *args: None)
    monkeypatch.setattr(setup, "stage0_fits", lambda name: True)
    monkeypatch.setattr(launch, "this_laptop", lambda: {"127.0.0.1", A_IP})
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    monkeypatch.setenv("PLLM_CONFIG", str(config.DEFAULT_PATH))


def run_main(tmp_path, monkeypatch, *argv):
    path = tmp_path / "hosts.local.toml"
    monkeypatch.setattr(setup, "LOCAL_PATH", path)
    setup.main(["--peer", B_IP, "--self", A_IP, *argv])
    return path


def test_main_writes_the_same_file_on_each_laptop(tmp_path, monkeypatch, quiet_main, capsys):
    texts = []
    for name, own, peer, role in (("a", A_IP, B_IP, "a"), ("b", B_IP, A_IP, "b")):
        path = tmp_path / name / "hosts.local.toml"
        path.parent.mkdir()
        monkeypatch.setattr(setup, "LOCAL_PATH", path)
        monkeypatch.setattr(launch, "this_laptop", lambda own=own: {"127.0.0.1", own})
        setup.main(["--role", role, "--peer", peer, "--self", own])
        texts.append(path.read_text(encoding="utf-8"))
    assert texts[0] == texts[1]
    out = capsys.readouterr().out
    assert out.count(f"Layout: gateway, stage1 on {A_IP}; stage0 on {B_IP}") == 2


@pytest.mark.parametrize(
    ("argv", "command"),
    [
        (
            ["--role", "a"],
            "uv run python -m pllm.launch smollm2-135m --roles gateway stage1 --dashboard "
            "--heartbeat-timeout 5",
        ),
        (["--role", "b"], "uv run python -m pllm.launch smollm2-135m --roles stage0"),
        (
            ["--roles", "stage1", "stage0", "--model", "qwen3-0.6b"],
            "uv run python -m pllm.launch qwen3-0.6b --roles stage0 stage1",
        ),
        (
            ["--roles", "gateway"],
            "uv run python -m pllm.launch smollm2-135m --roles gateway --dashboard "
            "--heartbeat-timeout 5",
        ),
        (["--roles"], "(nothing to launch on this laptop)"),
    ],
)
def test_main_prints_the_launch_command_for_the_roles(
    tmp_path, monkeypatch, quiet_main, capsys, argv, command
):
    run_main(tmp_path, monkeypatch, *argv)
    lines = capsys.readouterr().out.splitlines()
    assert lines[-1] == f"  {command}"


def test_launch_command_text():
    assert setup.launch_command("m", [], False) is None
    assert (
        setup.launch_command("m", ["stage1"], True)
        == "uv run python -m pllm.launch m --roles stage1"
    )
    assert setup.launch_command("m", ["gateway", "stage0"], True) == (
        "uv run python -m pllm.launch m --roles gateway stage0 --dashboard "
        "--heartbeat-timeout 5 --no-kv-admission"
    )


@pytest.mark.parametrize(
    ("roles", "warned", "flag"),
    [(["stage0"], True, False), (["gateway", "stage1"], True, True), (["stage1"], False, False)],
)
def test_a_stage0_that_does_not_fit_warns(
    tmp_path, monkeypatch, quiet_main, capsys, roles, warned, flag
):
    monkeypatch.setattr(setup, "stage0_fits", lambda name: False)
    run_main(tmp_path, monkeypatch, "--roles", *roles, "--model", "qwen3-0.6b")
    out = capsys.readouterr().out
    assert ("0.7 GiB Host B budget" in out) == warned
    assert out.splitlines()[-1].endswith("--no-kv-admission") == flag


def test_role_and_roles_together_are_rejected(tmp_path, monkeypatch, quiet_main, capsys):
    with pytest.raises(SystemExit):
        run_main(tmp_path, monkeypatch, "--role", "a", "--roles", "stage0")
    assert "not allowed with argument" in capsys.readouterr().err


def test_an_unknown_role_is_rejected(tmp_path, monkeypatch, quiet_main, capsys):
    with pytest.raises(SystemExit):
        run_main(tmp_path, monkeypatch, "--roles", "stage2")
    assert "invalid choice" in capsys.readouterr().err


def test_repeated_roles_count_once():
    assert setup.ordered(["stage1", "gateway", "stage1"]) == ["gateway", "stage1"]


def test_questions_ask_again_until_answered(monkeypatch):
    answers = iter(["maybe", "y", "2", "1", ""])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    monkeypatch.setattr("sys.stdin", type("Tty", (), {"isatty": staticmethod(lambda: True)}))
    args = setup.argparse.Namespace(role=None, roles=None, model=None)
    assert setup.ask_roles(args) == ["gateway", "stage1"]
    assert setup.ask_model(args) == "smollm2-135m"  # an empty answer takes the default


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("not-an-ip", "not an IPv4 address"),
        ("192.168.1", "not an IPv4 address"),
        ("fe80::1", "not an IPv4 address"),
        ("127.0.0.1", "not a LAN address"),
        ("127.5.5.5", "not a LAN address"),
        ("0.0.0.0", "not a LAN address"),
        (A_IP, "own address"),
    ],
)
def test_parse_ip_rejects(text, message):
    with pytest.raises(ValueError, match=message):
        setup.parse_ip(text, {A_IP, "127.0.0.1"})


def test_parse_ip_accepts_the_other_laptop():
    assert setup.parse_ip(f" {B_IP} ", {A_IP}) == B_IP


def test_main_rejects_own_address_as_peer(monkeypatch, quiet_main, capsys):
    with pytest.raises(SystemExit):
        setup.main(["--role", "a", "--peer", A_IP])
    assert "own address" in capsys.readouterr().err


def test_main_rejects_a_self_address_not_on_this_laptop(monkeypatch, quiet_main, capsys):
    with pytest.raises(SystemExit):
        setup.main(["--role", "a", "--peer", B_IP, "--self", "192.168.1.99"])
    assert "not an address of this laptop" in capsys.readouterr().err


def test_overwrite_refused_without_force(tmp_path, capsys):
    path = write(tmp_path)
    capsys.readouterr()
    other = setup.hosts_text(TEMPLATE, ["gateway", "stage1"], A_IP, "192.168.1.30", "lan")
    with pytest.raises(SystemExit, match="--force"):
        setup.write_hosts(path, other, force=False)
    out = capsys.readouterr().out
    assert f"- stage0 {B_IP}" in out and "+ stage0 192.168.1.30" in out
    assert config.load(path).stage0.host == B_IP  # left as it was
    setup.write_hosts(path, other, force=True)
    assert config.load(path).stage0.host == "192.168.1.30"


def test_unparsable_old_file_is_still_refused(tmp_path):
    path = tmp_path / "hosts.local.toml"
    path.write_text("not = [toml", encoding="utf-8")
    text = setup.hosts_text(TEMPLATE, ["stage0"], A_IP, B_IP, "lan")
    with pytest.raises(SystemExit, match="--force"):
        setup.write_hosts(path, text, force=False)


def test_same_file_is_left_unchanged(tmp_path, capsys):
    path = write(tmp_path)
    setup.write_hosts(path, path.read_text(encoding="utf-8"), force=False)
    assert "unchanged" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("argv", "name"),
    [(["--peer", B_IP], "--roles or --role"), (["--role", "a"], "--peer")],
)
def test_missing_argument_without_a_terminal_is_an_error(monkeypatch, quiet_main, argv, name):
    with pytest.raises(SystemExit, match=f"{name} is required when not run from a terminal"):
        setup.main(argv)


def test_windows_firewall_rule_text():
    programs = [r"C:\Python\cpython-3.12\python.exe", r"C:\Python\3.12\python.exe"]
    lines = setup.firewall_rules(programs, "pllm stage0", [50051, 50061], A_IP, "Private")
    assert lines == [
        'New-NetFirewallRule -DisplayName "pllm stage0" -Direction Inbound -Protocol TCP '
        f'-LocalPort 50051,50061 -Program "{p}" -RemoteAddress {A_IP} -Profile Private '
        "-Action Allow"
        for p in programs
    ]


@pytest.mark.parametrize(
    ("roles", "ports"),
    [(["stage0"], "50051,50061"), (["gateway", "stage1"], "50050,50052,50062")],
)
def test_firewall_step_on_windows_fills_in_ports_and_profile(
    tmp_path, monkeypatch, capsys, roles, ports
):
    path = write(tmp_path)
    monkeypatch.setenv("PLLM_CONFIG", str(path))
    monkeypatch.setattr("sys.platform", "win32")
    report = {"allowed": {"Private": {}}, "firewall_on": {"Private": True}}
    monkeypatch.setattr(setup.netcheck, "firewall", lambda wanted: report)
    monkeypatch.setattr(setup.netcheck, "interpreters", lambda: [r"C:\Python\python.exe"])
    setup.firewall_step(roles, A_IP)
    out = capsys.readouterr().out
    assert (
        f'-LocalPort {ports} -Program "C:\\Python\\python.exe" '
        f"-RemoteAddress {A_IP} -Profile Private -Action Allow"
    ) in out


def test_ensure_model_skips_download_when_verified(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(setup.models, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(setup.models, "verify", lambda path, expected: None)
    monkeypatch.setattr(setup.models, "main", lambda argv: pytest.fail("downloaded"))
    setup.ensure_model("smollm2-135m")
    assert "no download" in capsys.readouterr().out


def test_ensure_model_downloads_when_a_file_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(setup.models, "MODELS_DIR", tmp_path)
    calls = []
    monkeypatch.setattr(setup.models, "main", calls.append)
    setup.ensure_model("smollm2-135m")
    assert calls == [["smollm2-135m"]]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_probe_serves_this_laptop_and_probes_the_other(tmp_path, monkeypatch):
    # Stage 0's half: the other laptop's gateway and Stage 1 are echo servers here.
    stop = threading.Event()
    peer_ports = []
    for _ in range(2):
        server = netcheck.listen(0, host="127.0.0.1")
        peer_ports.append(server.getsockname()[1])
        threading.Thread(target=netcheck.serve_forever, args=(server, stop), daemon=True).start()
    own_port = free_port()
    hosts = tmp_path / "hosts.toml"
    hosts.write_text(
        'network = "test-lan"\n'
        f'[gateway]\nhost = "127.0.0.1"\nport = {peer_ports[0]}\n'
        f'[stage0]\nhost = "127.0.0.1"\nport = {own_port}\n'
        f'[stage1]\nhost = "127.0.0.1"\nport = {peer_ports[1]}\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("PLLM_CONFIG", str(hosts))
    monkeypatch.setattr(runrecord, "RUNS_DIR", tmp_path / "runs")
    echoed = []

    def enter(prompt):  # the other laptop probes this one before Enter is pressed
        with socket.create_connection(("127.0.0.1", own_port), timeout=2) as conn:
            conn.sendall(b"ping")
            echoed.append(conn.recv(4))
        return ""

    monkeypatch.setattr("builtins.input", enter)
    try:
        setup.probe(["stage0"], ["gateway", "stage1"])
    finally:
        stop.set()
    assert echoed == [b"ping"]
    (path,) = (tmp_path / "runs").glob("*-network-check.json")
    rec = json.loads(path.read_text(encoding="utf-8"))
    assert rec["status"] == "ok" and set(rec["results"]) == {"stage1", "gateway"}
