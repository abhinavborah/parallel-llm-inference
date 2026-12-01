# Running the system

Starting the processes on one or two laptops, platform setup, the network and the session
checklist. The quick start is in the [README](../README.md).

## Starting the system

`pllm.launch` starts this laptop's processes the same way on macOS and Windows: the gateway
through `pllm.gateway` and each stage through `pllm.supervisor`. With no `--roles`, every
process starts on this laptop (single-host mode, for tests and X1a):

```
uv run python -m pllm.launch smollm2-135m
```

For a run across the laptops, set `PLLM_CONFIG` to your hosts file on both (see "Hosts and
ports"), then start each laptop's share. Order does not matter, since a stage retries until
the gateway is up:

```
# macOS (Stage 1 and the gateway)
uv run python -m pllm.launch smollm2-135m --roles gateway stage1
# Windows (Stage 0)
uv run python -m pllm.launch smollm2-135m --roles stage0
```

Send a prompt once both stages have registered and received each other's route update, a
moment later. Until then the client gets UNAVAILABLE and can send the prompt again.

```
uv run python -m pllm.client "The capital of France is" --max-tokens 16 --timeout 30
```

The launcher refuses a role whose address in the hosts file is not on this laptop, and a model
with any pinned file missing. By default each stage gets this laptop's physical cores divided by its stages, so on
one host each stage gets half; `--threads` sets it. Ctrl-C stops everything. If a process
exits by itself, the launcher stops the rest and exits with code 1 (a worker that dies is
not such a case: its supervisor restarts it). Closing the terminal also stops everything on
macOS. Force killing the launcher leaves its processes running.

`--heartbeat-timeout SECONDS` passes the gateway's heartbeat timeout through, so it is
accepted only with the gateway role on this laptop. The gateway checks the range (above the
0.5 s beat interval and below the 8 s keepalive timeout); an out-of-range value makes it
exit, and the launcher then stops the rest. See [Beat gaps](#beat-gaps) for how to choose it.

`--no-kv-admission` passes the gateway's flag through (gateway role only): requests are then
admitted without Host B's KV budget (R5.3). The gateway refuses to start without it when the
model's Stage 0 leaves no KV budget, as Qwen3-0.6B does.

Before every run, close other programs and use the same power state. The launcher logs the
available memory and power state at the start, warns on battery, and writes a run record.
For a two-laptop run it also logs a short round trip to each of the other laptop's roles once
their ports answer (see "Run records").

### Windows setup

- Use native Python, not WSL2.
- Keep the charger in and select the best performance power plan or power mode in Settings.
- The launcher is one more process on this laptop: about 39 MiB, plus 5 MiB for the virtual
  environment's `python.exe` trampoline (measured on Windows 11, without `uv` itself). It is
  not part of the worker's 0.7 GiB budget (requirement R1.7) but comes out of the headroom
  kept above it.
- Stop the launcher with Ctrl-C. On Ctrl-Break `uv` itself exits at once with 0xC000013A, so
  the shell sees that code while the launcher finishes the stop behind it.
- On the college Wi-Fi the Windows firewall is on (agreed 2026-11-26), so the Stage 0 and
  supervisor ports need an inbound rule. On the phone hotspot it is off for now, on the
  Public profile (agreed 2026-11-09), and no rule is needed.
  `uv run python -m pllm.netcheck firewall --roles stage0` reports the state and names the
  `python.exe` in use (run it from an administrator PowerShell to get a verdict).

Both ports have no authentication and the college Wi-Fi is shared, so allow only the other
laptop's address. From an administrator PowerShell, with the profile in use, that
`python.exe` and the other laptop's current address:

```
New-NetFirewallRule -DisplayName "pllm stage0" -Direction Inbound -Protocol TCP -LocalPort 50051,50061 -Program "<python.exe path>" -RemoteAddress <other laptop IP> -Profile <profile in use> -Action Allow
```

- A broader Allow rule for the same `python.exe` still lets every device in, so check the
  inbound rules and disable such a rule. Windows may have made one when it first asked about
  Python.
- `uv` can reach its interpreter through two folders (a short version name that is a
  junction to the full one). If the other laptop cannot connect, add the same rule for the
  other path.
- If the other laptop's address changes, update the rule. Its address on the hotspot is
  different, so with the firewall on there, the rule needs that address.
- If it still cannot connect, look for an inbound Block rule for the same `python.exe`,
  which `netcheck firewall` lists. Cancelling the Windows prompt for Python, or leaving a
  network type unticked there, can create one, and a Block rule wins over an Allow rule.

### macOS setup

- Keep the charger in.
- In System Settings, Network, Firewall, allow incoming connections for the Python that `uv`
  runs, or accept the prompt the first time a process listens.

### Network

Both laptops join the college Wi-Fi, the primary network for two-laptop runs; a phone
hotspot is the fallback (changed 2026-11-26). Ethernet and a direct cable are not used.
Addresses can change between sessions: set each host to that session's address for the
laptop and `network` to the network's name (for example `college-wifi`), and with the
firewall on, update the address in the inbound rule. Before any timed run, repeat the
network probe three times in each direction with both laptops plugged in. If the p95
round-trip spread stays high, report it with each timed result or use the hotspot. No level
for "high" is set yet; it is to be agreed on #123.

No port here has authentication, and the college Wi-Fi is shared. The rule under "Windows
setup" limits only the Windows laptop's Stage 0 and supervisor ports. Nothing in this
repository limits the ports on the Mac, so any device on that Wi-Fi that can reach it can use
them: the gateway (50050), Stage 1 (50052), its supervisor (50062), which takes kill and
suspend requests, and the dashboard (50080) if it is bound to the LAN address. Keep the
dashboard on 127.0.0.1, as the committed hosts file does, unless the other laptop needs it,
and stop the processes when a run ends.

## Hosts and ports

Every process reads its addresses from `config/hosts.toml`. The committed file runs all
processes on one laptop. For a two-laptop run, copy it to
`config/hosts.local.toml` (ignored by git), set each host to that laptop's IP, and set
`PLLM_CONFIG` to the copy:

```
# macOS
export PLLM_CONFIG=config/hosts.local.toml
# Windows PowerShell
$env:PLLM_CONFIG = "config/hosts.local.toml"
```

## Run records

Every script writes a JSON record to `runs/` (ignored by git) with the commit, model and
revision, split point, thread count, host, OS, network, round-trip time, available memory,
power state and dates.

In the launch record, `rtt_ms` is the median of every timed TCP connect to the other
laptop's roles, five per role once its port answers, and `probe` holds the figures per role. It is a
connect time, not the echo round trip of `pllm.netcheck probe`. It is null in single-host
mode, and a role that never answered before the run stopped is recorded with its error.
The launch record of a session holds the network name and this round trip for every run in
that session, so the records of scripts run during it leave `rtt_ms` null unless given one.

## Quick setup

`pllm.setup` does steps 6 to 9 of the checklist below on each laptop. It asks which roles this
laptop runs (the other laptop gets the rest), the other laptop's IP and the model; each answer
also has a flag. It writes `config/hosts.local.toml`, downloads the weights if missing, prints
the Windows firewall rule filled in (it never changes the firewall), runs this laptop's half of
the probe with `--probe`, and prints the `PLLM_CONFIG` line and the launch command. Stop any
launcher before `--probe`. For the usual layout:

```
# Mac: gateway, Stage 1 and the dashboard
uv run python -m pllm.setup --role a --peer <Windows IP> --network college-wifi --probe
# Windows: Stage 0
uv run python -m pllm.setup --role b --peer <Mac IP> --network college-wifi --probe
```

`--roles` takes any set of `gateway`, `stage0` and `stage1` instead of `--role`. Both laptops
print a `Layout:` line; check that it is the same on both. The manual steps stay valid.

## Session checklist

At the start of every two-laptop session, on the college Wi-Fi or the phone hotspot fallback,
in order. Steps 2 to 4 stay set, so check them once per laptop.

1. Both laptops on the charger; Windows on the best performance power mode.
2. Windows: Power Options, "Wireless Adapter Settings", "Power Saving Mode" set to Maximum Performance.
3. Windows: Device Manager, Wi-Fi adapter, Power Management, untick "Allow the computer to turn off this device to save power".
4. macOS has no Wi-Fi power saving switch: in Battery, Options, Low Power Mode off and "Prevent automatic sleeping on power adapter when the display is off" on.
5. Hotspot fallback only: phone on its charger, hotspot kept on (idle auto-off disabled), updates and sync paused on both laptops.
6. Read both addresses: `ipconfig getifaddr en0` on macOS, `ipconfig` on Windows (Wi-Fi IPv4 address).
7. On both laptops set each host and `network` (`college-wifi` or the hotspot name) in `config/hosts.local.toml`, and `PLLM_CONFIG` (see "Hosts and ports").
8. College Wi-Fi or any network other than our own hotspot: Windows firewall on with the TCP 50051 and 50061 rules under "Windows setup" (limiting them to the Mac's address is optional); check with `uv run python -m pllm.netcheck firewall --roles stage0` as administrator.
9. Run the two-way TCP probe under "Host checks"; both directions pass before any run.
10. Start both launchers (see "Starting the system"); each launch record holds the network name and the short round trip.

## Host checks

Host B memory, with every other program closed and the charger in. Also note Task Manager's
"Available" figure (Performance, Memory) at the same time, and write it in the R1.7 row of the
BRD with the date:

```
uv run python -m pllm.hostmem
```

It samples available memory for a minute and proposes the worker budget: the lowest reading
less 0.5 GiB of headroom, rounded down to 0.1 GiB.

Network between the laptops, using the addresses in the hosts file. Stage 0 runs on Windows,
Stage 1 and the gateway on macOS:

```
# Windows, then macOS
uv run python -m pllm.netcheck serve --roles stage0
uv run python -m pllm.netcheck probe --roles stage0
# macOS, then Windows
uv run python -m pllm.netcheck serve --roles stage1 gateway
uv run python -m pllm.netcheck probe --roles stage1 gateway
# multicast: listen on one laptop, send from the other, then swap
uv run python -m pllm.netcheck multicast-listen
uv run python -m pllm.netcheck multicast-send
# Windows: network profile and firewall state of each adapter, and a verdict per port
uv run python -m pllm.netcheck firewall --roles stage0
```

With the Windows firewall off on a profile (as on the phone hotspot for now, agreed
2026-11-09), the check reports every port as allowed there. With it on (as on the college
Wi-Fi), the check reads the inbound rules for the profile in use, which needs an
administrator shell (without one it gives no
verdict), and prints a rule to add for that profile and the interpreter. The printed rule
has no address limit, so on the college Wi-Fi use the form under "Windows setup" instead.
The check also does not read a rule's remote addresses: it reports a port as allowed
whether or not the rule is limited. With several network adapters, pass
`--interface <this laptop's IP>` to the multicast commands.

With the Windows firewall on, the Stage 0 rule covers TCP only, so a multicast listen on
the Windows laptop needs its own rule for UDP 50059; without it, hearing nothing says
nothing about the network. Add it from an administrator PowerShell for the test and remove
it afterwards, or run the multicast test on the hotspot with the firewall off:

```
New-NetFirewallRule -DisplayName "pllm multicast test" -Direction Inbound -Protocol UDP -LocalPort 50059 -Program "<python.exe path>" -RemoteAddress <other laptop IP> -Profile <profile in use> -Action Allow
Remove-NetFirewallRule -DisplayName "pllm multicast test"
```

On a new session, check the addresses again (see "Network" above). Every
probe, listen and firewall run writes a run record.
