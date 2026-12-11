#!/usr/bin/env python3
"""Generate the MuJoCo machine config for the server-aisle task.

    python3 scripts/make_rack.py                 # -> machine-configs/mujoco.json
    python3 scripts/make_rack.py --no-labels     # plain modules (before the label PNGs are on main)
    python3 scripts/make_rack.py --out machine-configs/test.json

Layout (top view; config units are mm unless noted, props are in meters):

        x ->   700      1400      2100      2800      3500
     Row A   |  R1    |  R2     |  R3     |  R4     |      fronts face -y, at y = +700
  [cubby]  ===== rail (UR5e + 2F-85 + wrist-cam), x = 0..3200 =====
     Row B   |  R5    |  R6     |  R7     |  R8     |      fronts face +y, at y = -700

  - A UR5e stands on a floor rail along the aisle (y = 0); its carriage plate
    is RAIL_Z_MM up, which puts every shelf in reach from above.
  - Each rack has 3 shelves (S1 bottom .. S3 top) with one module each. A
    module is a 60 x 230 x 60 mm box that sticks MODULE_OUT_MM out of the rack
    front, so the gripper can grab the part that sticks out from above
    (60 mm wide: inside the 2F-85's 85 mm opening).
  - Each module's front face carries its ArUco label (prop texture,
    assets/labels/R{rack}-S{shelf}.png, see docs/VISION_BRIEF.md).
  - A 20 mm status light sits on the shelf just right of each module (as seen
    from the aisle): green. One amber "fault" light is parked out of sight on
    the row A roof; reset swaps it with the faulty module's green light.
  - The maintenance cubby (an open box on a stand) is past the rail's start,
    at x < 0, where the arm drops pulled modules.

The simjam-test service gets the layout as attributes, so run_task needs no
geometry of its own.
"""

import argparse
import json
from pathlib import Path

MODULE_ID = "hackathons:arm-simjam-module"
LABEL_URL = "https://raw.githubusercontent.com/JC989/arm-simjam-module/main/assets/labels/{id}.png"

GRIPPER_TCP_MM = 155.8  # Robotiq 2F-85 fingertip distance from the flange

RAIL_Z_MM = 300  # carriage plate height = arm base height
RAIL_LEN_MM = 3200
RACK_X0_MM = 700  # first rack's near edge
RACK_W_MM = 700  # rack width along the aisle
RACKS_PER_ROW = 4
RACK_FRONT_MM = 700  # |y| of the rack fronts
RACK_DEPTH_MM = 600
SHELF_Z_MM = [250, 450, 650]  # module centers, S1..S3
BOARD_MM = 20  # shelf board thickness
ROOF_Z_MM = 800  # top of the rack (underside of the roof board)
POST_MM = 40

MODULE_M = (0.06, 0.23, 0.06)  # x (across), y (into the rack), z
MODULE_OUT_MM = 90  # how far a module sticks out of the rack front
LIGHT_M = 0.02
LIGHT_GAP_MM = 15  # between a module's side and its light
GREEN = [0.1, 0.8, 0.1]
AMBER = [1.0, 0.55, 0.0]

CUBBY_XY_MM = (-600, 0)
CUBBY_TOP_MM = 300  # top of its stand = cubby floor
CUBBY_IN_MM = 320  # inner size
CUBBY_WALL_MM = (10, 100)  # thickness, height


def obstacle(name, center, size, color):
    return {
        "name": name,
        "api": "rdk:component:generic",
        "model": "viam-labs:mujoco-sim:obstacle",
        "frame": {
            "parent": "world",
            "translation": {"x": round(center[0], 1), "y": round(center[1], 1), "z": round(center[2], 1)},
            "geometry": {"type": "box", "x": round(size[0], 1), "y": round(size[1], 1), "z": round(size[2], 1)},
        },
        "attributes": {"world": "sim-world", "color": color},
    }


def build(labels: bool, speed: float) -> dict:
    components, props, modules = [], [], {}
    row_len = RACKS_PER_ROW * RACK_W_MM
    row_cx = RACK_X0_MM + row_len / 2
    steel, board = [0.25, 0.27, 0.3], [0.45, 0.47, 0.5]

    for row, side in (("a", 1), ("b", -1)):
        cy = side * (RACK_FRONT_MM + RACK_DEPTH_MM / 2)
        for s, zc in enumerate(SHELF_Z_MM, start=1):
            top = zc - MODULE_M[2] * 1000 / 2  # module rests on the board's top
            components.append(obstacle(f"shelf-{row}{s}", (row_cx, cy, top - BOARD_MM / 2), (row_len, RACK_DEPTH_MM, BOARD_MM), board))
        components.append(obstacle(f"roof-{row}", (row_cx, cy, ROOF_Z_MM + BOARD_MM / 2), (row_len, RACK_DEPTH_MM, BOARD_MM), steel))
        for k in range(RACKS_PER_ROW + 1):
            x = RACK_X0_MM + k * RACK_W_MM
            components.append(obstacle(f"post-{row}{k}", (x, cy, ROOF_Z_MM / 2), (POST_MM, RACK_DEPTH_MM, ROOF_Z_MM), steel))

        for r in range(RACKS_PER_ROW):
            rack = r + 1 if side == 1 else r + 1 + RACKS_PER_ROW
            xc = RACK_X0_MM + (r + 0.5) * RACK_W_MM
            # Seen from the aisle, "right" is +x for row A (looking +y) and -x for row B.
            right = 1 if side == 1 else -1
            for s, zc in enumerate(SHELF_Z_MM, start=1):
                mid = f"R{rack}-S{s}"
                front_y = side * (RACK_FRONT_MM - MODULE_OUT_MM)  # the module's front face
                my = front_y + side * MODULE_M[1] * 1000 / 2
                prop = {
                    "name": f"mod-{mid}",
                    "type": "cube",
                    "size": 1,
                    "scale": list(MODULE_M),
                    "position": [xc / 1000, my / 1000, zc / 1000],
                    "mass": 0.04,
                    "color": [0.15, 0.17, 0.2],
                    "static_friction": 2.5,
                }
                if labels:
                    prop["texture"] = LABEL_URL.format(id=mid)
                props.append(prop)
                lx = xc + right * (MODULE_M[0] * 1000 / 2 + LIGHT_GAP_MM + LIGHT_M * 1000 / 2)
                ly = side * (RACK_FRONT_MM + LIGHT_M * 1000 / 2)
                lz = zc - MODULE_M[2] * 1000 / 2 + LIGHT_M * 1000 / 2
                props.append({
                    "name": f"led-{mid}",
                    "type": "cube",
                    "size": LIGHT_M,
                    "position": [round(lx / 1000, 4), round(ly / 1000, 4), round(lz / 1000, 4)],
                    "mass": 0.01,
                    "color": GREEN,
                })
                modules[mid] = {
                    "center_mm": [round(xc, 1), round(my, 1), zc],
                    "front_y_mm": round(front_y, 1),
                    "side": side,
                    "light_mm": [round(lx, 1), round(ly, 1), round(lz, 1)],
                }

    # Fault light parking spot: on the row A roof, near the back, out of the cameras' view.
    park_mm = [row_cx, RACK_FRONT_MM + RACK_DEPTH_MM - 60, ROOF_Z_MM + BOARD_MM + LIGHT_M * 1000 / 2]
    props.append({
        "name": "led-fault",
        "type": "cube",
        "size": LIGHT_M,
        "position": [round(v / 1000, 4) for v in park_mm],
        "mass": 0.01,
        "color": AMBER,
    })

    # Maintenance cubby: a stand and four low walls.
    cx, cy = CUBBY_XY_MM
    t, h = CUBBY_WALL_MM
    outer = CUBBY_IN_MM + 2 * t
    cubby_color = [0.15, 0.35, 0.7]
    components.append(obstacle("cubby-stand", (cx, cy, CUBBY_TOP_MM / 2), (outer, outer, CUBBY_TOP_MM), [0.3, 0.3, 0.32]))
    wz = CUBBY_TOP_MM + h / 2
    off = CUBBY_IN_MM / 2 + t / 2
    components.append(obstacle("cubby-n", (cx, cy + off, wz), (outer, t, h), cubby_color))
    components.append(obstacle("cubby-s", (cx, cy - off, wz), (outer, t, h), cubby_color))
    components.append(obstacle("cubby-e", (cx + off, cy, wz), (t, CUBBY_IN_MM, h), cubby_color))
    components.append(obstacle("cubby-w", (cx - off, cy, wz), (t, CUBBY_IN_MM, h), cubby_color))

    components += [
        {
            "name": "rail",
            "api": "rdk:component:gantry",
            "model": "viam-labs:mujoco-sim:rail",
            "frame": {"parent": "world", "translation": {"x": 0, "y": 0, "z": RAIL_Z_MM}},
            "attributes": {"world": "sim-world", "length_mm": RAIL_LEN_MM, "max_speed_mm_s": 1000, "max_accel_mm_s2": 2000},
        },
        {
            "name": "arm",
            "api": "rdk:component:arm",
            "model": "viam-labs:mujoco-sim:arm",
            "frame": {"parent": "rail"},
            "attributes": {"world": "sim-world", "asset": "ur5e", "max_joint_deg_s": speed, "max_joint_deg_s2": speed * 2},
        },
        {
            "name": "gripper",
            "api": "rdk:component:gripper",
            "model": "viam-labs:mujoco-sim:gripper",
            "frame": {"parent": "arm", "translation": {"x": 0, "y": 0, "z": GRIPPER_TCP_MM}},
            "attributes": {"world": "sim-world", "mount": "arm", "asset": "robotiq_2f85"},
        },
        {
            # Rides the arm's flange, beside the gripper, looking along the tool axis.
            "name": "wrist-cam",
            "api": "rdk:component:camera",
            "model": "viam-labs:mujoco-sim:camera",
            "frame": {"parent": "arm", "translation": {"x": 0, "y": 60, "z": 30}},
            "attributes": {"world": "sim-world", "fov_deg": 60, "width": 640, "height": 480, "near_m": 0.005},
        },
        {
            "name": "scene-cam",
            "api": "rdk:component:camera",
            "model": "viam-labs:mujoco-sim:camera",
            "frame": {"parent": "world", "translation": {"x": -1500, "y": -900, "z": 2000}},
            "attributes": {"world": "sim-world", "target": [1.4, 0, 0.3], "width": 1280, "height": 720},
        },
    ]

    world = {
        "name": "sim-world",
        "api": "rdk:component:generic",
        "model": "viam-labs:mujoco-sim:world",
        # The default sun points straight down and leaves the vertical rack fronts dark:
        # add a light shining into each row, slightly downward.
        "attributes": {
            "props": props,
            "lighting": {
                "lights": [
                    {"type": "directional", "direction": [0, 0, -1], "color": [0.5, 0.5, 0.5], "position": [1.5, 0, 3]},
                    {"type": "directional", "direction": [0, 1, -0.35], "color": [0.6, 0.6, 0.6], "position": [1.5, -1.5, 1.5], "shadows": False},
                    {"type": "directional", "direction": [0, -1, -0.35], "color": [0.6, 0.6, 0.6], "position": [1.5, 1.5, 1.5], "shadows": False},
                ],
                "headlight": 0.4,
            },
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
                    "rail": "rail",
                    "arm": "arm",
                    "gripper": "gripper",
                    "camera": "wrist-cam",
                    "modules": modules,
                    "fault_light": "led-fault",
                    "fault_light_park_mm": [round(v, 1) for v in park_mm],
                    "module_size_mm": [v * 1000 for v in MODULE_M],
                    "cubby_mm": [cx, cy, CUBBY_TOP_MM],
                    "cubby_inner_mm": CUBBY_IN_MM,
                    "grip_in_mm": 60,  # grip deep enough that the module does not swing out while the arm folds
                    "cubby_drop_z_mm": 220,  # gripper clears the cubby walls with room to spare
                    "plan_timeout_s": 60,
                    "rail_z_mm": RAIL_Z_MM,
                    "rail_length_mm": RAIL_LEN_MM,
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
    p.add_argument("--no-labels", action="store_true", help="leave the label textures off the modules")
    p.add_argument("--speed", type=float, default=180, help="arm max joint speed, deg/s")
    p.add_argument("--out", default="machine-configs/mujoco.json")
    args = p.parse_args()

    config = build(labels=not args.no_labels, speed=args.speed)
    out = Path(args.out)
    out.write_text(json.dumps(config, indent=2) + "\n")
    n = len(config["services"][0]["attributes"]["modules"])
    print(f"wrote {out}: {n} modules, {len(config['components'])} components")


if __name__ == "__main__":
    main()
