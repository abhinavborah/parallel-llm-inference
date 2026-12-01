import io
import json
import socket
import threading

import pytest

from pllm import config, launch, netcheck, runrecord, setup

A_IP, B_IP = "192.168.1.10", "192.168.1.20"
TEMPLATE = config.DEFAULT_PATH.read_text(encoding="utf-8")


def write(tmp_path, network="college-wifi"):
    path = tmp_path / "hosts.local.toml"
    setup.write_hosts(path, setup.hosts_text(TEMPLATE, A_IP, B_IP, network), force=False)
    return path


def test_hosts_file_follows_the_role_layout(tmp_path):
    path = write(tmp_path)
    hosts = config.load(path)
    committed = config.load(config.DEFAULT_PATH)
    assert hosts.network == "college-wifi"
    assert (hosts.gateway.host, hosts.stage1.host, hosts.stage0.host) == (A_IP, A_IP, B_IP)
    for role in config.ROLES:
        assert getattr(hosts, role).port == getattr(committed, role).port
    assert config.supervisor_endpoint(0, path) == config.Endpoint(B_IP, 50061)
    assert config.supervisor_endpoint(1, path) == config.Endpoint(A_IP, 50062)
    assert config.dashboard_endpoint(path) == config.Endpoint("127.0.0.1", 50080)


def test_only_host_and_network_lines_change():
    text = setup.hosts_text(TEMPLATE, A_IP, B_IP, "lan")
    # Everything but the host and network lines is the committed file.
    keep = [line for line in TEMPLATE.splitlines() if not line.startswith(("host =", "network ="))]
    assert [line for line in text.splitlines() if not line.startswith(("host =", "network ="))] == (
        keep
    )
    assert text.count('host = "127.0.0.1"') == 1  # the dashboard


def test_main_writes_the_same_file_on_each_laptop(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(setup, "ensure_model", lambda name: None)
    monkeypatch.setattr(setup, "firewall_step", lambda *args: None)
    texts = []
    for role, own, peer in (("a", A_IP, B_IP), ("b", B_IP, A_IP)):
        path = tmp_path / role / "hosts.local.toml"
        path.parent.mkdir()
        monkeypatch.setattr(setup, "LOCAL_PATH", path)
        monkeypatch.setattr(setup, "own_ip", lambda peer, own=own: own)
        monkeypatch.setattr(launch, "this_laptop", lambda own=own: {"127.0.0.1", own})
        monkeypatch.setenv("PLLM_CONFIG", str(config.DEFAULT_PATH))
        setup.main(["--role", role, "--peer", peer, "--network", "college-wifi"])
        texts.append(path.read_text(encoding="utf-8"))
    assert texts[0] == texts[1]
    out = capsys.readouterr().out
    assert "--roles gateway stage1 --dashboard --heartbeat-timeout 5" in out
    assert "uv run python -m pllm.launch smollm2-135m --roles stage0" in out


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


def test_main_rejects_own_address_as_peer(monkeypatch, capsys):
    monkeypatch.setattr(launch, "this_laptop", lambda: {"127.0.0.1", A_IP})
    with pytest.raises(SystemExit):
        setup.main(["--role", "a", "--peer", A_IP])
    assert "own address" in capsys.readouterr().err


def test_main_rejects_a_self_address_not_on_this_laptop(monkeypatch, capsys):
    monkeypatch.setattr(launch, "this_laptop", lambda: {"127.0.0.1", A_IP})
    with pytest.raises(SystemExit):
        setup.main(["--role", "a", "--peer", B_IP, "--self", "192.168.1.99"])
    assert "not an address of this laptop" in capsys.readouterr().err


def test_overwrite_refused_without_force(tmp_path, capsys):
    path = write(tmp_path)
    capsys.readouterr()
    other = setup.hosts_text(TEMPLATE, A_IP, "192.168.1.30", "lan")
    with pytest.raises(SystemExit, match="--force"):
        setup.write_hosts(path, other, force=False)
    out = capsys.readouterr().out
    assert f"- stage0 {B_IP}" in out and "+ stage0 192.168.1.30" in out
    assert config.load(path).stage0.host == B_IP  # left as it was
    setup.write_hosts(path, other, force=True)
    assert config.load(path).stage0.host == "192.168.1.30"


def test_same_file_is_left_unchanged(tmp_path, capsys):
    path = write(tmp_path)
    setup.write_hosts(path, path.read_text(encoding="utf-8"), force=False)
    assert "unchanged" in capsys.readouterr().out


@pytest.mark.parametrize("missing", [["--peer", B_IP], ["--role", "a"]])
def test_missing_argument_without_a_terminal_is_an_error(monkeypatch, missing):
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    monkeypatch.setattr(launch, "this_laptop", lambda: {"127.0.0.1", A_IP})
    with pytest.raises(SystemExit, match="required when not run from a terminal"):
        setup.main(missing)


def test_windows_firewall_rule_text():
    programs = [r"C:\Python\cpython-3.12\python.exe", r"C:\Python\3.12\python.exe"]
    lines = setup.firewall_rules(programs, [50051, 50061], A_IP, "Private")
    assert lines == [
        'New-NetFirewallRule -DisplayName "pllm stage0" -Direction Inbound -Protocol TCP '
        f'-LocalPort 50051,50061 -Program "{p}" -RemoteAddress {A_IP} -Profile Private '
        "-Action Allow"
        for p in programs
    ]


def test_firewall_step_on_windows_fills_in_the_profile(tmp_path, monkeypatch, capsys):
    path = write(tmp_path)
    monkeypatch.setenv("PLLM_CONFIG", str(path))
    monkeypatch.setattr("sys.platform", "win32")
    report = {"allowed": {"Private": {}}, "firewall_on": {"Private": True}}
    monkeypatch.setattr(setup.netcheck, "firewall", lambda wanted: report)
    monkeypatch.setattr(setup.netcheck, "interpreters", lambda: [r"C:\Python\python.exe"])
    setup.firewall_step("b", A_IP, path)
    out = capsys.readouterr().out
    assert (
        r'-LocalPort 50051,50061 -Program "C:\Python\python.exe" '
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
    # Host B's half: the other laptop's gateway and Stage 1 are echo servers here.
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
        setup.probe("b")
    finally:
        stop.set()
    assert echoed == [b"ping"]
    (path,) = (tmp_path / "runs").glob("*-network-check.json")
    rec = json.loads(path.read_text(encoding="utf-8"))
    assert rec["status"] == "ok" and set(rec["results"]) == {"stage1", "gateway"}


def test_unparsable_old_file_is_still_refused(tmp_path):
    path = tmp_path / "hosts.local.toml"
    path.write_text("not = [toml", encoding="utf-8")
    with pytest.raises(SystemExit, match="--force"):
        setup.write_hosts(path, setup.hosts_text(TEMPLATE, A_IP, B_IP, "lan"), force=False)
