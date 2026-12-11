#!/usr/bin/env python3
"""Generate a MuJoCo machine config for a ring of N arms that pass a bar around.

    python3 scripts/make_chain.py                 # 10 arms -> machine-configs/ring-chain.json
    python3 scripts/make_chain.py --arms 4        # a smaller ring for quick tests
    python3 scripts/make_chain.py --arms 6 --out machine-configs/ring-6.json

Layout (top view, units in the config are mm unless noted):

  - N UR5e arms on a circle of radius R, spaced so neighbors are about
    --spacing mm apart (default 930 mm; a UR5e reaches 850 mm, so the
    handover point halfway between two neighbors is ~465 mm from each).
  - Each arm is turned so its home pose points at the ring's center, which
    keeps neighbors' tools apart at home.
  - Every arm carries a Robotiq 2F-85 with contact sensing on
    (IsHoldingSomething -> meta.firm_grasp), used to confirm a handover.
  - A start pad and a goal pad sit just inside arm-1. The bar starts on the
    start pad, goes around the ring (N handovers, the last one back to arm-1)
    and arm-1 puts it on the goal pad.
  - A floor plate under the ring catches a dropped bar, so a failed handover
    is visible and measurable (the bar's z drops to the floor).

The simjam-test service gets the chain, grippers, handover height and pad
positions as attributes, so run_task can loop over them for any N.
"""

import argparse
import json
import math
from pathlib import Path

MODULE_ID = "hackathons:arm-simjam-module"

# Measured on the bundled UR5e: at its home joints the tool sits ~510 mm from
# the base at 105.24 deg from the arm frame's +x axis. Turning an arm by
# (bearing_to_center - HOME_BEARING_DEG) aims its home pose at the center.
HOME_BEARING_DEG = 105.24

GRIPPER_TCP_MM = 155.8  # Robotiq 2F-85 fingertip distance from the flange
BAR_M = (0.32, 0.04, 0.04)  # long enough for two 2F-85s, one on each end, with their wrists clear
GRASP_OFFSET_MM = 120  # each arm grasps this far from the bar's center: grippers 240 mm apart
PAD_INSET_MM = 450  # how far inside arm-1 the pads sit
PAD_SIDE_MM = 250  # how far either side of arm-1's radius the pads sit


def build(n_arms: int, spacing_mm: float, handover_z_mm: float, speed: float) -> dict:
    if n_arms < 2:
        raise SystemExit("need at least 2 arms")
    # Neighbors on a circle of radius R are 2 R sin(pi/N) apart.
    radius = spacing_mm / (2 * math.sin(math.pi / n_arms)) if n_arms > 2 else spacing_mm / 2

    components = []
    chain, grippers, handovers, bases = [], [], [], []

    # Floor plate under the whole ring, top at z = 0.
    plate = 2 * radius + 1400
    components.append({
        "name": "floor",
        "api": "rdk:component:generic",
        "model": "viam-labs:mujoco-sim:obstacle",
        "frame": {
            "parent": "world",
            "translation": {"x": 0, "y": 0, "z": -11},  # top 1 mm below the arm bases
            "geometry": {"type": "box", "x": round(plate), "y": round(plate), "z": 20},
        },
        "attributes": {"world": "sim-world", "color": [0.55, 0.57, 0.6]},
    })

    for i in range(n_arms):
        theta = 2 * math.pi * i / n_arms
        x, y = radius * math.cos(theta), radius * math.sin(theta)
        to_center_deg = math.degrees(theta) + 180
        yaw = (to_center_deg - HOME_BEARING_DEG + 180) % 360 - 180
        arm, grip = f"arm-{i + 1}", f"gripper-{i + 1}"
        chain.append(arm)
        bases.append([round(x, 1), round(y, 1)])
        grippers.append(grip)
        components.append({
            "name": arm,
            "api": "rdk:component:arm",
            "model": "viam-labs:mujoco-sim:arm",
            "frame": {
                "parent": "world",
                "translation": {"x": round(x, 1), "y": round(y, 1), "z": 0},
                "orientation": {"type": "ov_degrees", "value": {"x": 0, "y": 0, "z": 1, "th": round(yaw, 2)}},
            },
            "attributes": {
                "world": "sim-world",
                "asset": "ur5e",
                "max_joint_deg_s": speed,
                "max_joint_deg_s2": speed * 2,
            },
        })
        components.append({
            "name": grip,
            "api": "rdk:component:gripper",
            "model": "viam-labs:mujoco-sim:gripper",
            "frame": {"parent": arm, "translation": {"x": 0, "y": 0, "z": GRIPPER_TCP_MM}},
            "attributes": {"world": "sim-world", "mount": arm, "asset": "robotiq_2f85"},
        })

    # Handover points: halfway between each arm and the next, the last one
    # (arm-N -> arm-1) closing the ring.
    for i in range(n_arms):
        a = 2 * math.pi * i / n_arms
        b = 2 * math.pi * ((i + 1) % n_arms) / n_arms
        mx = radius * (math.cos(a) + math.cos(b)) / 2
        my = radius * (math.sin(a) + math.sin(b)) / 2
        handovers.append([round(mx, 1), round(my, 1), handover_z_mm])

    # Pads just inside arm-1 (which sits on +x), one either side.
    pad_x = radius - PAD_INSET_MM
    start_pad = [round(pad_x, 1), -PAD_SIDE_MM]
    goal_pad = [round(pad_x, 1), PAD_SIDE_MM]
    for name, (px, py), color in (
        ("start-pad", start_pad, [0.2, 0.6, 0.25]),
        ("goal-pad", goal_pad, [0.85, 0.65, 0.1]),
    ):
        components.append({
            "name": name,
            "api": "rdk:component:generic",
            "model": "viam-labs:mujoco-sim:obstacle",
            "frame": {
                "parent": "world",
                "translation": {"x": px, "y": py, "z": 5},
                "geometry": {"type": "box", "x": 300, "y": 160, "z": 10},
            },
            "attributes": {"world": "sim-world", "color": color},
        })

    # Cameras: one angled view of the whole ring, one straight down.
    view = radius + 1100
    components.append({
        "name": "scene-cam",
        "api": "rdk:component:camera",
        "model": "viam-labs:mujoco-sim:camera",
        "frame": {"parent": "world", "translation": {"x": round(view * 0.75), "y": round(-view * 0.75), "z": round(view * 0.8)}},
        "attributes": {"world": "sim-world", "target": [0, 0, 0.2], "width": 1280, "height": 720},
    })
    components.append({
        "name": "top-cam",
        "api": "rdk:component:camera",
        "model": "viam-labs:mujoco-sim:camera",
        "frame": {"parent": "world", "translation": {"x": 0, "y": -1, "z": round(2.6 * radius + 1500)}},
        "attributes": {"world": "sim-world", "target": [0, 0, 0], "width": 1024, "height": 1024},
    })

    bar_z = 0.010 + BAR_M[2] / 2  # resting on the 10 mm start pad
    world = {
        "name": "sim-world",
        "api": "rdk:component:generic",
        "model": "viam-labs:mujoco-sim:world",
        "attributes": {
            "props": [{
                "name": "bar",
                "type": "cube",
                "size": 1,
                "scale": list(BAR_M),
                # Long axis tangent to the ring, so arm-1 grabs it across its width.
                "position": [start_pad[0] / 1000, start_pad[1] / 1000, bar_z],
                "orientation_wxyz": [math.cos(math.pi / 4), 0, 0, math.sin(math.pi / 4)],
                "mass": 0.01,
                "color": [0.9, 0.45, 0.05],
                "static_friction": 3.0,
            }],
        },
    }

    return {
        "modules": [
            {"type": "registry", "name": "viam-labs_mujoco-sim", "module_id": "viam-labs:mujoco-sim", "version": "latest"},
            {"type": "registry", "name": MODULE_ID.replace(":", "_"), "module_id": MODULE_ID, "version": "latest"},
        ],
        "components": [world] + components,
        "services": [
            {
                "name": "simjam-test",
                "api": "rdk:service:generic",
                "model": f"{MODULE_ID}:simjam-test",
                "attributes": {
                    "world": "sim-world",
                    "chain": chain,
                    "grippers": grippers,
                    "prop": "bar",
                    "handover_points_mm": handovers,
                    "arm_bases_mm": bases,
                    "start_pad_mm": start_pad,
                    "goal_pad_mm": goal_pad,
                    "ring_radius_mm": round(radius, 1),
                    "bar_length_mm": BAR_M[0] * 1000,
                    "bar_width_mm": BAR_M[1] * 1000,
                    "grasp_offset_mm": GRASP_OFFSET_MM,
                },
            },
            {
                "name": "world-state",
                "api": "rdk:service:world_state_store",
                "model": "viam-labs:mujoco-sim:world_state",
                "attributes": {"world": "sim-world"},
            },
        ],
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arms", type=int, default=10)
    p.add_argument("--spacing", type=float, default=930, help="mm between neighboring arm bases")
    p.add_argument("--handover-z", type=float, default=300, help="mm above the floor")
    p.add_argument("--speed", type=float, default=120, help="max joint speed, deg/s")
    p.add_argument("--out", default="machine-configs/ring-chain.json")
    args = p.parse_args()

    config = build(args.arms, args.spacing, args.handover_z, args.speed)
    out = Path(args.out)
    out.write_text(json.dumps(config, indent=2) + "\n")
    radius = config["services"][0]["attributes"]["ring_radius_mm"]
    print(f"wrote {out}: {args.arms} arms on a {radius:.0f} mm ring")


if __name__ == "__main__":
    main()
