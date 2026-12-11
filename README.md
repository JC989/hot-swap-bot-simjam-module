# 🤖🔁 Hot-Swap-Bot: a robot technician for the lights-out datacentre

**This is a simulation.** A server aisle in MuJoCo: 2 rows × 4 racks (R1–R8), 3 shelves each, holding
**24 line-replaceable units (LRUs)**: hot-swappable server modules, each with an ArUco label and a status
light. Like real hardware, any one of them can fail.

**Then one does.** `reset` picks a unit at random, its status light flips from green to amber, and a
repair ticket is raised. A UR5e on a 3.2 m floor rail sets off down the aisle, stops at the ticketed rack
and **checks with its own eyes**: the wrist camera reads the label and the light. Right unit, really
faulty? It grips the module, pulls it straight out of the rack and drops it in the maintenance cubby,
without nudging any of the 23 healthy neighbours. Wrong unit, or a healthy one? It refuses the ticket
and drives home.

No humans in the aisle. No wrong parts pulled. ⚡ ~10 s to inspect, ~90 s from ticket

- Simulator: MuJoCo ([`viam-labs:mujoco-sim`](https://app.viam.com/module/viam-labs/mujoco-sim))
- Module: `hackathons:arm-simjam-module`, model `hackathons:arm-simjam-module:simjam-test`
- Team: [JC989](https://github.com/JC989), [Glorfindel49](https://github.com/Glorfindel49), [Suvanch](https://github.com/Suvanch)

## Run it

You need a Viam account and nothing else.

1. In the Viam app, create a machine.
2. On the CONFIGURE tab, switch to the JSON view (the **Builder | JSON** toggle at the top-left of the config panel), paste [`machine-configs/mujoco.json`](machine-configs/mujoco.json) and Save.
   It pulls both modules (`viam-labs:mujoco-sim` and this one) from the registry.
3. Start the simulator: use **Start simulation** in the app, or run `viam-server` on your laptop with this machine's config.
4. Wait until every resource shows as ready (about 1–3 minutes on the first start, while the modules download).
   You should see `sim-world`, `rail`, `arm`, `gripper`, `wrist-cam`, `scene-cam` and `simjam-test`. `scene-cam` shows the whole aisle.

## Run the task

Send these to the `simjam-test` service from its DoCommand box (CONFIGURE tab). The box takes **one command at a time**:

| Command | Returns |
| --- | --- |
| `{"command": "reset"}` | `{"reset": true, "ticket": "R4-S1"}`: a random faulty module, lit amber |
| `{"command": "run", "wait": false}` | `{"started": true}`. The run takes about 90 s, so follow it with `status` |
| `{"command": "status"}` | While running: `{"running": true, "step": "pull R4-S1"}`. After: `{"passed": ..., "summary": "...", "metrics": {...}}` |
| `{"command": "run"}` | The same run, but it blocks until it finishes (the app's DoCommand box may time out first) |
| `{"command": "run", "ticket": "R2-S3", "wait": false}` | Runs a ticket of your choice, e.g. a healthy module, to test that the bot refuses it |
| `{"command": "inspect", "id": "R6-S1"}` | Drives there and returns the vision result only |

What a run does ([`run_task`](src/models/simjam_test.py)):

1. **Inspect.** It folds the arm, drives the rail to the rack, faces the row and takes a wrist-camera image of the module.
   `check_bay` ([`src/models/rack_vision.py`](src/models/rack_vision.py)) reads the ArUco label and the light colour next to it.
2. **Refuse or pull.** If the label doesn't match the ticket or the light isn't amber, the bot refuses and drives home.
   Otherwise it grips the module from the front, pulls it straight out of the rack and carries it back down the aisle.
3. **Deliver.** It sets the module in the cubby at the end of the aisle.

It **passes** when:

- the faulty module ends up inside the cubby, and no other module moved more than 10 mm, or
- the ticket named a healthy module and the bot refused it.

It **fails** when:

- it pulls a healthy module
- it refuses the faulty one
- it drops or misses the module
- it knocks a neighbouring module
- the gripper closes on nothing
- any motion has no plan within 30 s

`metrics` reports `inspect_s`, `swap_s`, `run_time_s`, `disturbed_modules` and the vision result.
Typical pass: 70–90 s (inspect about 10 s, swap 60–76 s).

Set the `mismatch_rate` attribute (0–1) so that `reset` sometimes issues a ticket for a healthy module.

## What can go wrong

- **`a run is in progress`**: wait for `status` to return a result, then `reset` before the next run.
- **`no plan to ... within 30 s`**: the motion planner gave up. `reset` and run again; raise `plan_timeout_s` if it repeats.
- **Modules look plain grey**: the label textures load from this repo's GitHub raw URLs, so the simulator needs internet access.
- **`vision refused ..., which IS the faulty module`**: the camera view was off (label partly hidden, or the light not where vision expects it). The run fails, as it should. `reset` and run again, or send `{"command": "inspect", "id": "R1-S1"}` and look at `wrist-cam` to see what the robot sees.
- **A refused wrong ticket says `no label found in the image`**: vision sometimes misses the label of a healthy module. The refusal is still correct and the run passes.
- **The first start is slow**: the MuJoCo module and the UR5e/2F-85 models download once.
- **Editing `sim-world` attributes and saving**: restart the mujoco-sim module (or the simulation) if you get a duplicate-resource error.

## Assets

- Racks, shelves, modules, lights and cubby are primitive boxes generated by [`scripts/make_rack.py`](scripts/make_rack.py). This repo, Apache-2.0.
- Module labels: ArUco `DICT_4X4_50` markers made by [`scripts/make_labels.py`](scripts/make_labels.py) (OpenCV) in [`assets/labels/`](assets/labels/). This repo, Apache-2.0.
- UR5e arm and Robotiq 2F-85 gripper models come with `viam-labs:mujoco-sim`, under that module's licence.

To change the scene, edit the constants in `scripts/make_rack.py` and run `python3 scripts/make_rack.py`, which rewrites `machine-configs/mujoco.json`.

## Develop

| Do | Command, from this directory |
| --- | --- |
| Rename the module (once, first) | `python3 scripts/rename.py <your-module>` |
| Register the module (once) | `viam module create --name <your-module> --public-namespace hackathons`, then `viam module update` |
| Publish a version | `viam module build start --version 0.0.5 --from-source --wait` |
| Hot reload onto one machine | `viam module reload --part-id <part id>` |
| Build locally | `./setup.sh && ./build.sh` |

## License

Apache-2.0. See [LICENSE](LICENSE).
