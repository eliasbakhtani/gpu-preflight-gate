# gpu-preflight-gate

If a bad PCIe link, unreadable config space, dropped GPU, or dark InfiniBand port slips into a multi-hour burn-in, you lose the whole test slot. Naive triage scripts that act on the first matching rule also misroute correlated faults — telling someone to swap a GPU when a bad PSU or riser knocked out PCIe, GPU, and optics together. This checks five local diagnostic dumps (`nvidia-smi`, `dmesg` Xid, `lspci -vv`, `ipmitool` SEL/SDR, `ethtool -m`) plus optional `ibstat` fabric telemetry against a TOML rulebook before burn-in and refuses to auto-act when subsystems disagree. Python 3.11+ stdlib only, with cooldown, repeat-reseat escalation, and flapping state in SQLite WAL.

Architecture note: [eliasbakhtani.github.io/gpu-preflight-gate](https://eliasbakhtani.github.io/gpu-preflight-gate/)

```mermaid
flowchart LR
    T["Telemetry Bundle\nnvidia-smi, dmesg, lspci,\nipmitool, ethtool -m,\noptional ibstat"] --> P["Bounded Parsers\n10 MiB cap, finite floats,\nEthernet IB filter"]
    P --> G1{"Gate 1 / 1B\nParse complete &\nno PCIe rev ff?"}
    G1 -- "No" --> E["ESCALATE_HUMAN\nExit 20"]
    G1 -- "Yes" --> G2{"Gate 2\nXid / BMC listed?"}
    G2 -- "No" --> E
    G2 -- "Yes" --> G3{"Gate 3\nSingle fault group?"}
    G3 -- "Conflict" --> E
    G3 -- "0 faults" --> OK["PASS\nExit 0"]
    G3 -- "1 group" --> ACT["ACTION_RECOMMENDED\nExit 10"]
    OK & ACT & E --> S["SQLite WAL Store\nBEGIN IMMEDIATE, cooldown,\nrepeat-reseat escalation,\nflapping, clock-skew guard"]
```

## Quickstart

Install editable and run the CLI:

```bash
pip install -e .

gpu-preflight-gate validate-rules
gpu-preflight-gate demo --show-cooldown
gpu-preflight-gate replay fixtures/corpus/manifest.json
gpu-preflight-gate diff-rules fixtures/corpus/manifest.json --base rulebook.toml --candidate rulebook.toml
gpu-preflight-gate evaluate fixtures/fleet/node-03-pcie-downgrade --db /tmp/preflight.db --format json
gpu-preflight-gate evaluate fixtures/edge_cases/node-10-pcie-revff-inaccessible
gpu-preflight-gate history --db /tmp/preflight.db
```

Without installing:

```bash
PYTHONPATH=src python3 -m gpu_preflight_gate validate-rules
PYTHONPATH=src python3 -m gpu_preflight_gate demo --show-cooldown
PYTHONPATH=src python3 -m gpu_preflight_gate replay fixtures/corpus/manifest.json
PYTHONPATH=src python3 -m gpu_preflight_gate diff-rules fixtures/corpus/manifest.json --base rulebook.toml --candidate rulebook.toml
PYTHONPATH=src python3 -m gpu_preflight_gate evaluate fixtures/fleet/node-03-pcie-downgrade --db /tmp/preflight.db --format json
PYTHONPATH=src python3 -m gpu_preflight_gate evaluate fixtures/edge_cases/node-10-pcie-revff-inaccessible
PYTHONPATH=src python3 -m gpu_preflight_gate history --db /tmp/preflight.db
```

Bundled fixtures under `fixtures/fleet/` and `fixtures/edge_cases/` are synthetic CLI captures; all commands run offline against local files and SQLite (`--execute` only records a simulated dispatch flag in SQLite).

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
node-03-pcie-downgrade       | ACTION_RECOMMENDED | RESEAT_AND_RETEST_PCIE_SLOT            | 0.91 | DRY_RUN    | PCIe 0000:3b:00.0: LnkCap 32GT/s x16 -> LnkSta 16GT/s x8 (passive...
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
node-03-pcie-downgrade       | ACTION_RECOMMENDED | RESEAT_AND_RETEST_PCIE_SLOT            | 0.91 | DRY_RUN,COOLDOWN(1740s) | PCIe 0000:3b:00.0: LnkCap 32GT/s x16 -> LnkSta 16GT/s x8 (passive...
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
  "fingerprint": "265bfe9b22651bb3fcf26e05",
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
| `0` | All evaluated nodes returned `PASS` (or `validate-rules` / `history` / `replay` / `diff-rules` succeeded). |
| `1` | `replay` or `diff-rules` detected an unsafe action, missed fault, or rulebook regression. |
| `10` | One or more nodes returned `ACTION_RECOMMENDED` (single consistent fault group). |
| `20` | One or more nodes returned `ESCALATE_HUMAN` (incomplete telemetry, PCIe `rev ff`, unlisted Xid/BMC event, multi-fault conflict, repeat physical reseat escalation, flapping breaker, or backward clock skew). |
| `2` | Invalid CLI usage, missing target directory, manifest error, or rulebook schema validation failure. |

## Operational integration

Bare-metal `systemd` oneshot gate before burn-in (`gpu-burnin.service` sets `Requires=gpu-preflight-gate.service` and `After=gpu-preflight-gate.service`):

```ini
[Unit]
Description=Bare-metal GPU node pre-burn-in hardware gate
Before=gpu-burnin.service

[Service]
Type=oneshot
ExecStart=/usr/local/bin/gpu-preflight-gate evaluate /var/run/gpu-telemetry/local --rules /etc/gpu-preflight-gate/rulebook.toml --db /var/lib/gpu-preflight-gate/state.db --format json
```

Any exit code of `10`, `20`, or `2` marks the unit failed and blocks `gpu-burnin.service` from starting until the node is inspected or repaired.

Optional scheduler example — Slurm `Prolog` wrapper (exits non-zero so `slurmd` auto-drains the node on failure without calling `scontrol` from inside `Prolog`):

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

## Throughput

`python3 scripts/bench_fleet.py` runs 100 end-to-end node evaluations (cached local fixture reads, parsing, rule evaluation, and SQLite WAL `BEGIN IMMEDIATE` commit): ~`110–300 nodes/sec` depending on host OS filesystem/SQLite sync latency (`p50 3–8 ms` on Python 3.13).

## Design notes

- All rules are evaluated before deciding, so simultaneous cross-subsystem faults escalate to `ESCALATE_MULTI_FAULT_CONFLICT` instead of letting priority order hide a shared chassis or power issue.
- Multiple matches within the same `fault_group` and `action` (for example Xid 48, uncorrected ECC, and row-remap failure) combine evidence and raise confidence instead of conflicting.
- PCIe endpoints returning `(rev ff)` (`0xff` config space) fail closed in Gate 1B (`ESCALATE_INACCESSIBLE_PCIE_FUNCTION`) instead of treating unreadable config space as a missing `LnkCap`/`LnkSta` parse error or blaming the endpoint card over a riser, retimer, or power rail. Downgraded link evidence also notes that passive retimers and expansion cables have no BDF so technicians verify the full physical path.
- Optional `ib_fabric.txt` (`ibstat`-style) telemetry separates HCA enumeration shortfalls (`INSPECT_HCA_PCIE_AND_OSFP_PATH`) from dark/polling fabric links (`RESEAT_DARK_FABRIC_LINKS_AND_SWAP_LOOPBACK`), filters out `Link layer: Ethernet` ports so 400G Ethernet adapters never cause false InfiniBand port overcounts, and fails closed on duplicate non-zero Port GUIDs, truncation markers, or `pci_hca_count < len(ib_ports)`.
- Explicit `nvidia-smi` `"No devices were found"` routes cleanly to `gpu-enumeration-shortfall` (`0/8 GPUs`) rather than a parse error, while empty files, malformed CSV, and collector truncation/packaging-race markers (`[INCOMPLETE OUTPUT`, `PACKAGING IN PROGRESS`, `COMMAND TIMED OUT`, `TRUNCATED`, `CORRUPT`) fail closed.
- `lspci -vv` supports both endpoint-only captures and full-host dumps: non-target host platform classes (`Host bridge`, `PCI bridge`, `ISA bridge`, `SMBus`, `USB controller`, `SATA controller`, `VGA compatible controller`, 1GbE management NICs, etc.) are skipped cleanly unless they report `(rev ff)`, while target GPU/fabric endpoints enforce strict `LnkCap`/`LnkSta` parsing and a dump containing zero target endpoints fails closed.
- Repeat physical reseats (`RESEAT_AND_RETEST_PCIE_SLOT`, `CLEAN_OR_REPLACE_OPTIC_AND_LINK_RETEST`, `RESEAT_DARK_FABRIC_LINKS_AND_SWAP_LOOPBACK`) use structural `fault_identities` walkback (for example `pcie.downgrade:0000:3b:00.0`, `optics.rx_low:eth_fab2`, `ib.down:mlx5_6:1`) across recent non-suppressed runs within the flapping window instead of naive exact-fingerprint counting. Walkback skips up to 8 consecutive stage refusals (`ESCALATE_INCOMPLETE_TELEMETRY`, `ESCALATE_CLOCK_SKEW_OR_STALE_TELEMETRY`) so a broken precheck poll never resets a hardware repeat streak, resets on `PASS` or disjoint component identities (e.g. downgrade moved from `0000:3b:00.0` to `0000:7b:00.0`), and escalates on repeat #2+ to `ESCALATE_REPEAT_HARDWARE_DEBUG` (`REPEAT(2)`) citing the overlapping fault identity and prior run IDs.
- `replay` and `diff-rules` shadow-replay labeled corpus manifests (`fixtures/corpus/manifest.json`) offline against candidate TOML rulebooks, classifying each case as `EXACT_MATCH`, `SAFE_ABSTENTION` (non-blocking fail-closed escalation), `UNSAFE_ACTION`, or `MISSED_FAULT` so rule changes can be gated in CI before rollout.
- `known_xid_codes` acts as an allowlist. `node-07-unknown-xid` emits Xid `149` (NVIDIA NVLink `NETIR_LINK_EVT`), intentionally omitted from `rulebook.toml` to verify fail-closed escalation when driver releases add codes ahead of rulebook updates.
- `rulebook.toml` uses `tomllib` so duplicate keys fail at parse time, and the rulebook loader validates schema version, metric/action allowlists, strict int-vs-bool types, and optical threshold bounds before evaluation.
- State transitions execute inside a single SQLite WAL `BEGIN IMMEDIATE` transaction (`busy_timeout=5000`), avoiding check-then-act races across parallel workers. Cooldowns and flapping counters are keyed by `(node_id, fingerprint, execution_mode)` so `DRY_RUN` polling never suppresses `--execute`, and cooldown-suppressed repeats preserve `ESCALATE_HUMAN` verdicts.
- Parsers cap input files at 10 MiB, reject `NaN`/`Inf` floats and `[N/A]`/`[Not Supported]` tokens, ignore deasserted IPMI SEL entries, and match `(?<!non-)critical` so `Non-critical` sensors do not trigger critical faults.

## Known limitations

- Idle PCIe ASPM/P8 can drop `LnkSta` speed below `LnkCap` without a hardware fault; `PcieDeviceRecord.is_width_downgraded` separates width downgrades from speed-only drops, but the default rule still gates on any speed or width downgrade until idle-P8 speed policy is tuned per platform.
- `dmesg` Xid parsing does not scope by boot ID or journal cursor yet, and `nvidia-smi` input expects flat CSV rather than `-q` volatile vs. aggregate ECC fields.

## Layout

- `rulebook.toml`: declarative rulebook, Xid allowlist, and optical thresholds
- `src/gpu_preflight_gate/`: `models.py`, `parsers.py`, `rulebook.py`, `engine.py`, `store.py`, `replay.py`, `report.py`, `cli.py`
- `fixtures/fleet/`: 9 synthetic fleet node telemetry bundles
- `fixtures/edge_cases/`: 5 synthetic floor edge-case bundles (PCIe `rev ff`, IB dark links with Ethernet filter, IB missing enumeration, and full-host `lspci -vv` clean/downgraded dumps; see [fixtures/README.md](fixtures/README.md))
- `fixtures/corpus/manifest.json`: labeled 14-bundle shadow-replay manifest for `replay` and `diff-rules`
- `tests/`: unit, concurrency, parser, rulebook, replay, and CLI tests (`PYTHONPATH=src python3 -m unittest discover -s tests -v`)
- `scripts/bench_fleet.py`: 100-node end-to-end SQLite WAL benchmark
- `docs/index.html`: static architecture note
