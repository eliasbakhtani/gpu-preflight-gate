# gpu-preflight-gate

If a bad PCIe link or dropped GPU slips into a multi-hour burn-in, you lose the whole test slot. Naive triage scripts that act on the first matching rule also misroute correlated faults — telling someone to swap a GPU when a bad PSU or riser knocked out PCIe, GPU, and optics together. This checks five local diagnostic dumps (`nvidia-smi`, `dmesg` Xid, `lspci -vv`, `ipmitool` SEL/SDR, `ethtool -m`) against a TOML rulebook before burn-in and refuses to auto-act when subsystems disagree. Python 3.11+ stdlib only, with cooldown and flapping state in SQLite WAL.

Architecture note: [eliasbakhtani.github.io/gpu-preflight-gate](https://eliasbakhtani.github.io/gpu-preflight-gate/)

```mermaid
flowchart LR
    T["Telemetry Bundle\nnvidia-smi, dmesg, lspci,\nipmitool, ethtool -m"] --> P["Bounded Parsers\n10 MiB cap, finite floats"]
    P --> G1{"Gate 1\nParse complete?"}
    G1 -- "No" --> E["ESCALATE_HUMAN\nExit 20"]
    G1 -- "Yes" --> G2{"Gate 2\nXid / BMC listed?"}
    G2 -- "No" --> E
    G2 -- "Yes" --> G3{"Gate 3\nSingle fault group?"}
    G3 -- "Conflict" --> E
    G3 -- "0 faults" --> OK["PASS\nExit 0"]
    G3 -- "1 group" --> ACT["ACTION_RECOMMENDED\nExit 10"]
    OK & ACT & E --> S["SQLite WAL Store\nBEGIN IMMEDIATE, cooldown,\nflapping, clock-skew guard"]
```

## Quickstart

Install editable and run the CLI:

```bash
pip install -e .

gpu-preflight-gate validate-rules
gpu-preflight-gate demo --show-cooldown
gpu-preflight-gate evaluate fixtures/fleet/node-03-pcie-downgrade --db /tmp/preflight.db --format json
gpu-preflight-gate history --db /tmp/preflight.db
```

Without installing:

```bash
PYTHONPATH=src python3 -m gpu_preflight_gate validate-rules
PYTHONPATH=src python3 -m gpu_preflight_gate demo --show-cooldown
PYTHONPATH=src python3 -m gpu_preflight_gate evaluate fixtures/fleet/node-03-pcie-downgrade --db /tmp/preflight.db --format json
PYTHONPATH=src python3 -m gpu_preflight_gate history --db /tmp/preflight.db
```

Bundled fixtures under `fixtures/fleet/` are synthetic CLI captures; all commands run offline against local files and SQLite (`--execute` only records a simulated dispatch flag in SQLite).

## Example output

`gpu-preflight-gate demo --show-cooldown` (exit code `20`):

```text
=== PASS 1 (T+0s: Initial Fleet Pre-Flight Gate) ===
GPU PRE-FLIGHT GATE REPORT | Nodes: 9 | PASS: 1 | ACTION: 5 | ESCALATE_HUMAN: 3 | COOLDOWN_SUPPRESSED: 0
========================================================================================================
NODE                         | VERDICT            | RECOMMENDED ACTION                     | CONF | GATE FLAGS | TOP SIGNAL                                                          
-----------------------------+--------------------+----------------------------------------+------+------------+---------------------------------------------------------------------
node-01-healthy              | PASS               | READY_FOR_WORKLOAD                     | 1.00 | DRY_RUN    | GPUs enumerated: 8/8, 0 Xid events, 0 uncorrected ECC               
node-02-xid48-dbe            | ACTION_RECOMMENDED | QUARANTINE_DRAIN_AND_RMA_GPU           | 0.99 | DRY_RUN    | Kernel Xid 48 on PCI 0000:5b:00                                     
node-03-pcie-downgrade       | ACTION_RECOMMENDED | RESEAT_AND_RETEST_PCIE_SLOT            | 0.91 | DRY_RUN    | PCIe 0000:3b:00.0: LnkCap 32GT/s x16 -> LnkSta 16GT/s x8            
node-04-optical-dom-ber      | ACTION_RECOMMENDED | CLEAN_OR_REPLACE_OPTIC_AND_LINK_RETEST | 0.92 | DRY_RUN    | Optic eth_fab2: min_rx=-14.82 dBm (limit -12.0 dBm), rx_low_alarm...
node-05-ipmi-psu-thermal     | ACTION_RECOMMENDED | ESCALATE_FACILITY_AND_POWER_CHECK      | 0.95 | DRY_RUN    | BMC power fault: SEL[103] Power Supply PSU2_Status: Power Supply ...
node-06-multi-fault-conflict | ESCALATE_HUMAN     | ESCALATE_MULTI_FAULT_CONFLICT          | 0.00 | DRY_RUN    | Conflicting/multi-subsystem matches: gpu-xid79-fallen-off-bus (gp...
node-07-unknown-xid          | ESCALATE_HUMAN     | ESCALATE_UNKNOWN_FAULT                 | 0.00 | DRY_RUN    | Unrecognized NVIDIA Xid code(s) outside rulebook allowlist: [149]   
node-08-corrupt-telemetry    | ESCALATE_HUMAN     | ESCALATE_INCOMPLETE_TELEMETRY          | 0.00 | DRY_RUN    | [gpu:nvidia_smi.txt] Line 2: expected 8 CSV columns, got 3 ('1, 0...
node-09-transient-xid31      | ACTION_RECOMMENDED | RESET_GPU_AND_RECHECK                  | 0.84 | DRY_RUN    | Kernel Xid 31 on PCI 0000:1b:00                                     

=== PASS 2 (T+60s: Re-run Demonstrating SQLite WAL Cooldown Dedup) ===
GPU PRE-FLIGHT GATE REPORT | Nodes: 9 | PASS: 1 | ACTION: 5 | ESCALATE_HUMAN: 3 | COOLDOWN_SUPPRESSED: 8
========================================================================================================
NODE                         | VERDICT            | RECOMMENDED ACTION                     | CONF | GATE FLAGS              | TOP SIGNAL                                                          
-----------------------------+--------------------+----------------------------------------+------+-------------------------+---------------------------------------------------------------------
node-01-healthy              | PASS               | READY_FOR_WORKLOAD                     | 1.00 | DRY_RUN                 | GPUs enumerated: 8/8, 0 Xid events, 0 uncorrected ECC               
node-02-xid48-dbe            | ACTION_RECOMMENDED | QUARANTINE_DRAIN_AND_RMA_GPU           | 0.99 | DRY_RUN,COOLDOWN(3540s) | Kernel Xid 48 on PCI 0000:5b:00                                     
node-03-pcie-downgrade       | ACTION_RECOMMENDED | RESEAT_AND_RETEST_PCIE_SLOT            | 0.91 | DRY_RUN,COOLDOWN(1740s) | PCIe 0000:3b:00.0: LnkCap 32GT/s x16 -> LnkSta 16GT/s x8            
node-04-optical-dom-ber      | ACTION_RECOMMENDED | CLEAN_OR_REPLACE_OPTIC_AND_LINK_RETEST | 0.92 | DRY_RUN,COOLDOWN(1140s) | Optic eth_fab2: min_rx=-14.82 dBm (limit -12.0 dBm), rx_low_alarm...
node-05-ipmi-psu-thermal     | ACTION_RECOMMENDED | ESCALATE_FACILITY_AND_POWER_CHECK      | 0.95 | DRY_RUN,COOLDOWN(1740s) | BMC power fault: SEL[103] Power Supply PSU2_Status: Power Supply ...
node-06-multi-fault-conflict | ESCALATE_HUMAN     | ESCALATE_MULTI_FAULT_CONFLICT          | 0.00 | DRY_RUN,COOLDOWN(1740s) | Conflicting/multi-subsystem matches: gpu-xid79-fallen-off-bus (gp...
node-07-unknown-xid          | ESCALATE_HUMAN     | ESCALATE_UNKNOWN_FAULT                 | 0.00 | DRY_RUN,COOLDOWN(1740s) | Unrecognized NVIDIA Xid code(s) outside rulebook allowlist: [149]   
node-08-corrupt-telemetry    | ESCALATE_HUMAN     | ESCALATE_INCOMPLETE_TELEMETRY          | 0.00 | DRY_RUN,COOLDOWN(840s)  | [gpu:nvidia_smi.txt] Line 2: expected 8 CSV columns, got 3 ('1, 0...
node-09-transient-xid31      | ACTION_RECOMMENDED | RESET_GPU_AND_RECHECK                  | 0.84 | DRY_RUN,COOLDOWN(840s)  | Kernel Xid 31 on PCI 0000:1b:00                                     
```

Single-node JSON output filtered to key decision fields (`gpu-preflight-gate evaluate fixtures/fleet/node-06-multi-fault-conflict --now 2026-12-24T18:00:00Z --format json | jq '.decisions[0] | {node_id, verdict, recommended_action, auto_dispatch_permitted, confidence, fingerprint, matched_rules: [.matched_rules[].rule_id]}'`, exit code `20`):

```json
{
  "node_id": "node-06-multi-fault-conflict",
  "verdict": "ESCALATE_HUMAN",
  "recommended_action": "ESCALATE_MULTI_FAULT_CONFLICT",
  "auto_dispatch_permitted": false,
  "confidence": 0.0,
  "fingerprint": "15c9d56bee4ebee2272afac5",
  "matched_rules": [
    "gpu-xid79-fallen-off-bus",
    "gpu-enumeration-shortfall",
    "pcie-gen5-link-downgrade",
    "pcie-uncorrectable-aer-fault",
    "optics-dom-rx-low-alarm",
    "optics-high-ber-or-down-link"
  ]
}
```

## Exit codes

| Exit code | Meaning |
| --- | --- |
| `0` | All evaluated nodes returned `PASS` (or `validate-rules` / `history` succeeded). |
| `10` | One or more nodes returned `ACTION_RECOMMENDED` (single consistent fault group). |
| `20` | One or more nodes returned `ESCALATE_HUMAN` (incomplete telemetry, unlisted Xid/BMC event, multi-fault conflict, flapping breaker, or backward clock skew). |
| `2` | Invalid CLI usage, missing target directory, or rulebook schema validation failure. |

## Operational integration

Slurm `Prolog` wrapper (exits non-zero so `slurmd` auto-drains the node on failure without calling `scontrol` from inside `Prolog`):

```bash
#!/usr/bin/env bash
set -uo pipefail

bundle="/var/run/gpu-telemetry/${SLURMD_NODENAME}"
state_db="/var/lib/gpu-preflight-gate/state.db"
rules="/etc/gpu-preflight-gate/rulebook.toml"
log="/var/log/gpu-preflight-gate.jsonl"

out=$(/usr/local/bin/gpu-preflight-gate evaluate "$bundle" --rules "$rules" --db "$state_db" --format json)
rc=$?

if [[ -n "$out" ]]; then
  printf '%s\n' "$out" | jq -c . >> "$log"
fi

case "$rc" in
  0)
    exit 0
    ;;
  10)
    logger -t gpu-preflight-gate "${SLURMD_NODENAME}: ACTION_RECOMMENDED"
    exit 1
    ;;
  20)
    logger -t gpu-preflight-gate "${SLURMD_NODENAME}: ESCALATE_HUMAN"
    exit 1
    ;;
  2|*)
    logger -t gpu-preflight-gate "${SLURMD_NODENAME}: ERROR (rc=${rc})"
    exit 1
    ;;
esac
```

`systemd` oneshot unit gating a pre-burn-in service (`Requires=gpu-preflight-gate.service` and `After=gpu-preflight-gate.service`):

```ini
[Unit]
Description=GPU node pre-flight hardware gate
Before=gpu-burnin.service

[Service]
Type=oneshot
ExecStart=/usr/local/bin/gpu-preflight-gate evaluate /var/run/gpu-telemetry/local --rules /etc/gpu-preflight-gate/rulebook.toml --db /var/lib/gpu-preflight-gate/state.db --format json
```

Any exit code of `10`, `20`, or `2` marks the unit failed and prevents `gpu-burnin.service` from starting.

## Throughput

`python3 scripts/bench_fleet.py` runs 100 end-to-end node evaluations (cached local fixture reads, parsing, rule evaluation, and SQLite WAL `BEGIN IMMEDIATE` commit): ~`300 nodes/sec` (`334 ms` total, `p50 3.2 ms`, `p99 6.2 ms` on Python 3.13).

## Design notes

- All rules are evaluated before deciding, so simultaneous cross-subsystem faults escalate to `ESCALATE_MULTI_FAULT_CONFLICT` instead of letting priority order hide a shared chassis or power issue.
- Multiple matches within the same `fault_group` and `action` (for example Xid 48, uncorrected ECC, and row-remap failure) combine evidence and raise confidence instead of conflicting.
- `known_xid_codes` acts as an allowlist. `node-07-unknown-xid` emits Xid `149` (NVIDIA NVLink `NETIR_LINK_EVT`), intentionally omitted from `rulebook.toml` to verify fail-closed escalation when driver releases add codes ahead of rulebook updates.
- `rulebook.toml` uses `tomllib` so duplicate keys fail at parse time, and the rulebook loader validates schema version, metric/action allowlists, strict int-vs-bool types, and optical threshold bounds before evaluation.
- State transitions execute inside a single SQLite WAL `BEGIN IMMEDIATE` transaction (`busy_timeout=5000`), avoiding check-then-act races across parallel workers.
- Cooldowns and flapping counters are keyed by `(node_id, fingerprint, execution_mode)` so `DRY_RUN` polling never suppresses a subsequent `--execute` run, and once `ESCALATE_FLAPPING_NODE` trips, cooldown-suppressed repeats preserve `ESCALATE_HUMAN`.
- Parsers cap input files at 10 MiB, reject `NaN`/`Inf` floats and `[N/A]`/`[Not Supported]` tokens, ignore deasserted IPMI SEL entries, and match `(?<!non-)critical` so `Non-critical` sensors do not trigger critical faults.

## Known limitations

- Idle PCIe ASPM/P8 can drop `LnkSta` speed below `LnkCap` without a hardware fault; separating width downgrades from idle speed drops is tracked in issues.
- `lspci -vv` parsing expects GPU endpoint blocks with `LnkCap`/`LnkSta` rather than full-host captures containing bridges or VGA devices.
- `dmesg` Xid parsing does not scope by boot ID or journal cursor yet, and `nvidia-smi` input expects flat CSV rather than `-q` volatile vs. aggregate ECC fields.

## Layout

- `rulebook.toml`: declarative rulebook, Xid allowlist, and optical thresholds
- `src/gpu_preflight_gate/`: `models.py`, `parsers.py`, `rulebook.py`, `engine.py`, `store.py`, `report.py`, `cli.py`
- `fixtures/fleet/`: 9 synthetic node telemetry bundles (see [fixtures/README.md](fixtures/README.md))
- `tests/`: unit, concurrency, parser, rulebook, and CLI tests (`PYTHONPATH=src python3 -m unittest discover -s tests -v`)
- `scripts/bench_fleet.py`: 100-node end-to-end SQLite WAL benchmark
- `docs/index.html`: static architecture note
