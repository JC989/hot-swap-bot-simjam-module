# Hot-Swap-Bot roadmap (Sim Jam, Dec 11 2026 — submissions close 4:30 PM ET)

Scene: 2 rows x 4 racks = **8 racks**, 3 shelves each = **24 modules** (R1–R8, S1–S3), one UR5e on a 3.2 m floor rail, wrist camera, maintenance cubby.

| # | Item | Owner | Status |
|---|------|-------|--------|
| 1 | Aisle scene + config generator (`scripts/make_rack.py`, `machine-configs/mujoco.json`) | JC | Done |
| 2 | ArUco module labels (`assets/labels/`, `scripts/make_labels.py`) | JC | Done |
| 3 | Wrist-cam test images (`tests/images/`) | JC | Done |
| 4 | Task: reset / run / status, rail travel, inspect, pass/fail checks | JC | Done |
| 5 | Front grasp, pull, deliver to cubby — full run PASSED (R4-S1, 88 s, no modules knocked) | JC | Done (`4759c0b`) |
| 6 | `check_bay` vision + Pillow/OpenCV in `requirements.txt` | Vision | **Waiting on PR** |
| 7 | Merge vision; one passing run + one refused wrong ticket | JC | Todo |
| 8 | README: run steps, pass/fail rules, what can go wrong; `meta.json` description | JC | Done (video link still TODO) |
| 9 | Release `0.0.2` to the registry; switch the machine from hot reload to the registry version | JC | Done: 0.0.2 published, machine on registry 0.0.2 |
| 10 | Final machine config in `machine-configs/mujoco.json` (registry modules, no keys) | JC | Done |
| 11 | Latency: pull 29 s, cubby move ~35 s | JC | Nice to have |

Fallback: if vision is not merged by 3:30 PM, ship the stub (always approves) and say so in the README.
