"""The simjam-test service: a ring of arms passes a bar all the way around.

Judges and the Sim Jam check script send this service three DoCommands:

    {"command": "reset"}   -> {"reset": true}
    {"command": "run"}     -> {"passed": true, "summary": "<one line>", "metrics": {...}}
    {"command": "status"}  -> the last run's result (or progress, during a run)

The task (see `run_task`):

  1. arm-1 picks the bar off the start pad by one end.
  2. Each arm carries the bar to the handover point halfway to the next arm,
     turned so its free end points at that arm. The next arm grabs the free
     end, the code waits for a firm grasp, and only then does the first arm
     let go. Around the ring, the last arm hands the bar back to arm-1.
  3. arm-1 sets the bar down on the goal pad.

A run passes when every handover succeeded and the bar is lying on the goal
pad. It fails, and says where, if a grasp misses, a move can't be planned, or
the bar is dropped. `reset` puts the bar back on the start pad at a random
offset and angle, so no two runs are the same.

The scene (arms, grippers, handover points, pads) comes from this service's
attributes, which scripts/make_chain.py writes for any number of arms.
"""

import asyncio
import math
import random
import time
from dataclasses import dataclass
from typing import ClassVar, Dict, List, Mapping, Optional, Sequence, Tuple

from typing_extensions import Self
from viam.components.arm import Arm
from viam.components.generic import Generic as GenericComponent
from viam.components.gripper import Gripper
from viam.logging import getLogger
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import (
    GeometriesInFrame,
    Geometry,
    Pose,
    PoseInFrame,
    ResourceName,
    Sphere,
    WorldState,
)
from viam.proto.component.arm import JointPositions
from viam.proto.service.motion import Constraints, LinearConstraint
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.services.generic import Generic
from viam.services.motion import Motion
from viam.utils import ValueTypes, struct_to_dict

LOGGER = getLogger(__name__)

Vec3 = Tuple[float, float, float]

# The bundled UR5e's home joints, in degrees (from the mujoco-sim arm docs).
UR5E_HOME_DEG = [-90.0, -90.0, 90.0, -90.0, -90.0, 0.0]


class TaskFailed(Exception):
    """A step of the run failed; the message is the run's one-line summary."""


@dataclass
class Grasp:
    """How a gripper holds the bar: the tool point, its yaw, and where the bar's
    center sits relative to the tool point (world frame, mm)."""

    tcp: Vec3
    theta: float  # orientation-vector theta for a straight-down gripper, degrees
    offset: Vec3  # bar center minus tool point


# ---------------------------------------------------------------- geometry

def wrap180(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def fold90(deg: float) -> float:
    """A parallel gripper is symmetric: theta and theta + 180 grasp the same way.
    Keep the one in [-90, 90) so the wrist turns as little as possible."""
    deg = wrap180(deg)
    if deg >= 90.0:
        deg -= 180.0
    elif deg < -90.0:
        deg += 180.0
    return deg


def quat_rotate(q_wxyz: Sequence[float], v: Vec3) -> Vec3:
    w, x, y, z = q_wxyz
    vx, vy, vz = v
    # t = 2 * cross(q.xyz, v); v' = v + w * t + cross(q.xyz, t)
    tx, ty, tz = 2 * (y * vz - z * vy), 2 * (z * vx - x * vz), 2 * (x * vy - y * vx)
    return (
        vx + w * tx + (y * tz - z * ty),
        vy + w * ty + (z * tx - x * tz),
        vz + w * tz + (x * ty - y * tx),
    )


def rotate_xy(v: Vec3, deg: float) -> Vec3:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return (v[0] * c - v[1] * s, v[0] * s + v[1] * c, v[2])


def heading(v: Sequence[float]) -> float:
    return math.degrees(math.atan2(v[1], v[0]))


def dist_xy(a: Sequence[float], b: Sequence[float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def grasp_theta(bar_heading_deg: float) -> float:
    """Yaw for a straight-down gripper whose fingers close across a bar lying
    along `bar_heading_deg`.

    For the orientation vector (0, 0, -1, theta), the gripper's x axis (the
    direction the 2F-85's fingers open along) points at 180 - theta and its
    y axis at 90 - theta, so y lies along the bar when theta = 90 - heading.
    """
    return fold90(90.0 - bar_heading_deg)


# ---------------------------------------------------------------- service

class SimJamTest(Generic, EasyResource):
    # The middle part is your module's name. scripts/rename.py sets it here, in meta.json and in the machine configs.
    MODEL: ClassVar[Model] = Model(ModelFamily("hackathons", "arm-simjam-module"), "simjam-test")

    world: GenericComponent
    motion: Motion
    arms: Dict[str, Arm]
    grippers: Dict[str, Gripper]
    last_result: Optional[dict] = None
    progress: Optional[dict] = None
    _task: Optional[asyncio.Task] = None

    @classmethod
    def new(cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> Self:
        resource = super().new(config, dependencies)
        resource.reconfigure(config, dependencies)
        return resource

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> Tuple[Sequence[str], Sequence[str]]:
        attrs = struct_to_dict(config.attributes)
        chain = [str(a) for a in attrs.get("chain", [])]
        grippers = [str(g) for g in attrs.get("grippers", [])]
        handovers = attrs.get("handover_points_mm", [])
        if len(chain) < 2:
            raise ValueError("'chain' must list at least two arms, in passing order")
        if len(grippers) != len(chain):
            raise ValueError("'grippers' must list one gripper per arm in 'chain'")
        if len(handovers) != len(chain):
            raise ValueError("'handover_points_mm' needs one [x, y, z] per arm (point i is between arm i and arm i+1)")
        for key in ("start_pad_mm", "goal_pad_mm"):
            if len(attrs.get(key, [])) != 2:
                raise ValueError(f"'{key}' must be [x, y] in mm")
        world = str(attrs.get("world", "sim-world"))
        motion = str(attrs.get("motion", "builtin"))
        return [world, motion, *chain, *grippers], []

    def reconfigure(self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> None:
        attrs = struct_to_dict(config.attributes)
        self.world = dependencies[GenericComponent.get_resource_name(str(attrs.get("world", "sim-world")))]
        self.motion = dependencies[Motion.get_resource_name(str(attrs.get("motion", "builtin")))]
        self.chain: List[str] = [str(a) for a in attrs["chain"]]
        self.gripper_names: List[str] = [str(g) for g in attrs["grippers"]]
        self.arms = {a: dependencies[Arm.get_resource_name(a)] for a in self.chain}
        self.grippers = {g: dependencies[Gripper.get_resource_name(g)] for g in self.gripper_names}

        self.prop = str(attrs.get("prop", "bar"))
        self.handovers: List[Vec3] = [tuple(float(c) for c in p) for p in attrs["handover_points_mm"]]
        self.start_pad = tuple(float(c) for c in attrs["start_pad_mm"])
        self.goal_pad = tuple(float(c) for c in attrs["goal_pad_mm"])
        bases = attrs.get("arm_bases_mm")
        self.bases = [tuple(float(c) for c in b) for b in bases] if bases else None

        # Tunables, all optional.
        self.grasp_offset = float(attrs.get("grasp_offset_mm", 75))  # grasp this far from the bar's center
        self.bar_len = float(attrs.get("bar_length_mm", 240))
        self.bar_width = float(attrs.get("bar_width_mm", 40))
        self.bar_rest_z = float(attrs.get("bar_rest_z_mm", 30))  # bar center height lying on a pad
        self.min_tcp_z = float(attrs.get("min_tcp_z_mm", 32))  # lowest tool point the planner allows over a pad
        self.approach = float(attrs.get("approach_mm", 120))  # straight-line approach and retreat distance
        self.grip_depth = float(attrs.get("grip_depth_mm", 10))  # fingertips this far below the bar's center line
        self.drop_z = float(attrs.get("drop_z_mm", 80))  # a held bar below this has been dropped
        self.home_deg = [float(v) for v in attrs.get("home_joints_deg", UR5E_HOME_DEG)]
        self.randomize = bool(attrs.get("randomize", True))
        self.max_tilt = float(attrs.get("max_tilt_deg", 45))  # a held bar tipped further than this has slipped in the fingers

    # ------------------------------------------------------------ helpers

    async def bar_pose(self) -> Tuple[Vec3, Vec3]:
        """The bar's center (mm) and the direction of its long axis, in the world frame."""
        r = await self.world.do_command({"command": "get_prop_pose", "prop": self.prop})
        pos = r["pose"]["position"]
        q = r["pose"]["orientation_wxyz"]
        center = (pos[0] * 1000.0, pos[1] * 1000.0, pos[2] * 1000.0)
        return center, quat_rotate(q, (1.0, 0.0, 0.0))

    def bar_obstacle(self, center: Vec3, axis: Vec3) -> WorldState:
        """The bar as a planner obstacle. Props are invisible to the motion planner,
        so without this an arm swinging in to grab the bar can knock it away.

        A chain of overlapping spheres along the bar's measured axis: it follows a
        tilted bar closely (no orientation math), so an arm can still come down
        on a sagging end from straight above."""
        radius = self.bar_width * 0.75 + 5
        count = max(3, int(self.bar_len / radius) + 1)
        spheres = []
        for k in range(count):
            t = -self.bar_len / 2 + self.bar_len * k / (count - 1)
            spheres.append(Geometry(
                center=Pose(x=center[0] + t * axis[0], y=center[1] + t * axis[1], z=center[2] + t * axis[2], o_z=1),
                sphere=Sphere(radius_mm=radius),
                label=f"bar-{k}",
            ))
        return WorldState(obstacles=[GeometriesInFrame(reference_frame="world", geometries=spheres)])

    async def move(
        self,
        gripper: str,
        tcp: Vec3,
        theta: float,
        linear: bool = False,
        world_state: Optional[WorldState] = None,
        fallback: bool = True,
        pose: Optional[Pose] = None,
    ) -> None:
        """Move a gripper's tool point to `tcp`, pointing straight down with yaw
        `theta` (or to an explicit `pose`).

        With `linear`, in a straight line: first tight (5 mm, 2 deg), then looser
        (25 mm, 8 deg). Whether a straight line exists depends on the joint pose
        the arm is in, so it can fail; then, only if `fallback` is set, the move
        is made without the constraint. Near the bar leave `fallback` off: an
        unconstrained move can swing through it."""
        pose = pose or Pose(x=tcp[0], y=tcp[1], z=tcp[2], o_x=0, o_y=0, o_z=-1, theta=theta)
        destination = PoseInFrame(reference_frame="world", pose=pose)
        where = f"({pose.x:.0f}, {pose.y:.0f}, {pose.z:.0f}) mm"
        t0 = time.monotonic()
        try:
            if linear:
                last: Optional[Exception] = None
                for line_mm, orient_deg in ((5, 2), (25, 8)):
                    try:
                        constraints = Constraints(linear_constraint=[LinearConstraint(line_tolerance_mm=line_mm, orientation_tolerance_degs=orient_deg)])
                        await self.motion.move(component_name=gripper, destination=destination, world_state=world_state, constraints=constraints)
                        return
                    except Exception as e:
                        last = e
                if not fallback:
                    raise last
                LOGGER.warning("%s: no straight-line path to %s (%s); moving unconstrained", gripper, where, last)
            await self.motion.move(component_name=gripper, destination=destination, world_state=world_state)
        except Exception as e:
            raise TaskFailed(f"{gripper} could not move to {where}: {e}") from e
        finally:
            LOGGER.debug("%s -> %s took %.1f s", gripper, where, time.monotonic() - t0)

    async def wait_firm_grasp(self, gripper: str, timeout_s: float = 3.0) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            status = await self.grippers[gripper].is_holding_something()
            if status.meta and status.meta.get("firm_grasp"):
                return True
            await asyncio.sleep(0.1)
        return False

    @staticmethod
    def tilt_deg(axis: Vec3) -> float:
        """How far the bar's long axis is tipped from horizontal."""
        return math.degrees(math.asin(min(1.0, abs(axis[2]))))

    async def check_tilt(self, where: str) -> float:
        """Fail if the held bar has pivoted in the fingers: past `max_tilt` the
        next arm can only reach its free end from under the holding gripper."""
        _, axis = await self.bar_pose()
        tilt = self.tilt_deg(axis)
        self.tilts.append(round(tilt, 1))
        if tilt > self.max_tilt:
            raise TaskFailed(f"bar slipped in the fingers {where}: tipped {tilt:.0f} deg (limit {self.max_tilt:.0f})")
        return tilt

    async def check_held(self, where: str) -> Vec3:
        center, _ = await self.bar_pose()
        if center[2] < self.drop_z:
            raise TaskFailed(f"bar dropped {where} (it is at z = {center[2]:.0f} mm)")
        return center

    async def record_home_poses(self) -> None:
        """Where each gripper is with its arm at home, for planned moves home."""
        self.home_poses = {}
        for g in self.gripper_names:
            pif = await self.motion.get_pose(component_name=g, destination_frame="world")
            self.home_poses[g] = pif.pose

    async def go_home(self, index: int, world_state: Optional[WorldState] = None) -> None:
        """Send arm `index` home. Planned (avoiding the bar, if given) when the home
        pose is known; a direct joint move otherwise or if planning fails."""
        gripper, arm = self.gripper_names[index], self.chain[index]
        home = getattr(self, "home_poses", {}).get(gripper)
        if home is not None:
            try:
                await self.move(gripper, (home.x, home.y, home.z), 0.0, world_state=world_state, pose=home)
                return
            except TaskFailed as e:
                LOGGER.warning("%s: planned move home failed (%s); moving joints directly", arm, e)
        await self.arms[arm].move_to_joint_positions(JointPositions(values=self.home_deg))

    def direction(self, i: int) -> float:
        """Heading (degrees) from arm i toward the arm it hands to."""
        j = (i + 1) % len(self.chain)
        if self.bases:
            return heading((self.bases[j][0] - self.bases[i][0], self.bases[j][1] - self.bases[i][1]))
        # Without base positions, assume a counterclockwise ring around the origin.
        h = self.handovers[i]
        return heading((-h[1], h[0]))

    async def carry(self, gripper: str, grasp: Grasp, center: Vec3, bar_heading: float, linear: bool = False) -> Grasp:
        """Move a held bar so its center is at `center` and the vector from the tool
        point to the bar's center points along `bar_heading`."""
        turn = wrap180(bar_heading - heading(grasp.offset))
        offset = rotate_xy(grasp.offset, turn)
        tcp = (center[0] - offset[0], center[1] - offset[1], max(center[2] - offset[2], self.min_tcp_z))
        # Turning the gripper's theta by +d turns what it holds by -d (see grasp_theta).
        theta = wrap180(grasp.theta - turn)
        await self.move(gripper, tcp, theta, linear=linear)
        return Grasp(tcp=tcp, theta=theta, offset=offset)

    async def measure_grasp(self, tcp: Vec3, theta: float) -> Grasp:
        await asyncio.sleep(0.3)  # let the bar settle in the fingers
        center, _ = await self.bar_pose()
        return Grasp(tcp=tcp, theta=theta, offset=(center[0] - tcp[0], center[1] - tcp[1], center[2] - tcp[2]))

    # ------------------------------------------------------------ the task

    async def reset(self) -> dict:
        """Arms home, grippers open, bar back on the start pad (at a random offset and angle)."""
        await self.world.do_command({"command": "reset"})
        await asyncio.gather(*(g.open() for g in self.grippers.values()))
        if self.randomize:
            dx, dy = random.uniform(-30, 30), random.uniform(-15, 15)
            yaw = 90.0 + random.uniform(-20, 20)
            half = math.radians(yaw) / 2
            await self.world.do_command({
                "command": "set_prop_pose",
                "prop": self.prop,
                "position": [(self.start_pad[0] + dx) / 1000.0, (self.start_pad[1] + dy) / 1000.0, self.bar_rest_z / 1000.0],
                "orientation_wxyz": [math.cos(half), 0.0, 0.0, math.sin(half)],
            })
        await asyncio.sleep(0.5)
        await self.record_home_poses()
        self.last_result = None
        self.progress = None
        return {"reset": True}

    def bar_ends(self, center: Vec3, axis: Vec3) -> List[Vec3]:
        """The two grasp points, `grasp_offset` either side of the bar's center (3D, so a tilted bar's ends differ in height)."""
        d = self.grasp_offset
        return [tuple(center[k] + s * d * axis[k] for k in range(3)) for s in (1, -1)]

    async def grab_end(self, gripper: str, choose_end, tcp_z, label: str) -> Tuple[Vec3, float]:
        """Come down on one end of the bar from above and close on it.

        `choose_end(ends)` picks which end; `tcp_z(end)` gives the tool point's
        height for that end. The approach is planned with the bar as an obstacle,
        the bar is measured again right before the final straight descent, and a
        miss is retried once. Returns the tool point and theta it grasped with."""
        for attempt in (1, 2):
            center, axis = await self.bar_pose()
            end = choose_end(self.bar_ends(center, axis))
            theta = grasp_theta(heading(axis))
            above = (end[0], end[1], tcp_z(end) + self.approach)
            await self.move(gripper, above, theta, world_state=self.bar_obstacle(center, axis))

            # The bar may have moved while we came over; aim at where it is now.
            center, axis = await self.bar_pose()
            end = choose_end(self.bar_ends(center, axis))
            new_theta = grasp_theta(heading(axis))
            tcp = (end[0], end[1], tcp_z(end))
            if dist_xy(tcp, above) > 15 or abs(wrap180(new_theta - theta)) > 5:
                theta = new_theta
                above = (tcp[0], tcp[1], tcp[2] + self.approach)
                await self.move(gripper, above, theta, world_state=self.bar_obstacle(center, axis))
            # Whether a straight descent exists depends on the joint pose the
            # approach ended in, which the planner picks. If there is none, plan
            # the approach again (a new joint pose), alternating the wrist by 180
            # degrees (a parallel gripper grasps the same way round). Never
            # descend unconstrained: that swing can knock the bar loose.
            for descent in range(3):
                try:
                    await self.move(gripper, tcp, theta, linear=True, fallback=False)
                    break
                except TaskFailed:
                    if descent == 2:
                        raise TaskFailed(f"{label}: {gripper} found no straight path down to the bar")
                    theta = wrap180(theta + 180)
                    LOGGER.info("%s: no straight descent; approaching again with the wrist at %.0f deg", gripper, theta)
                    await self.move(gripper, above, theta, world_state=self.bar_obstacle(center, axis))
            await self.grippers[gripper].grab()
            if await self.wait_firm_grasp(gripper):
                return tcp, theta
            LOGGER.warning("%s: %s missed the bar (attempt %d)", label, gripper, attempt)
            await self.grippers[gripper].open()
            await asyncio.sleep(0.4)
            await self.move(gripper, above, theta, linear=True)
        raise TaskFailed(f"{label}: {gripper} missed the bar twice")

    async def pick(self, gripper: str, home_base: Optional[Sequence[float]]) -> Grasp:
        center, _ = await self.bar_pose()
        if dist_xy(center, self.start_pad) > 120:
            raise TaskFailed("the bar is not on the start pad; send {\"command\": \"reset\"} first")
        # Grab the end nearer the picking arm.
        tcp, theta = await self.grab_end(
            gripper,
            choose_end=lambda ends: min(ends, key=lambda e: dist_xy(e, home_base)) if home_base else ends[0],
            tcp_z=lambda end: max(end[2] + 2, self.min_tcp_z),
            label="pick from the start pad",
        )
        lifted = (tcp[0], tcp[1], tcp[2] + self.approach)
        await self.move(gripper, lifted, theta, linear=True)
        await self.check_held("while lifting it off the start pad")
        return await self.measure_grasp(lifted, theta)

    async def handover(self, i: int, grasp: Grasp) -> Grasp:
        """Arm i (holding the bar as `grasp`) hands it to arm i+1. Returns arm i+1's grasp."""
        n = len(self.chain)
        a_arm, b_arm = self.chain[i], self.chain[(i + 1) % n]
        a_grip, b_grip = self.gripper_names[i], self.gripper_names[(i + 1) % n]
        label = f"{a_arm} -> {b_arm}"

        # 1. A brings the bar to the handover point, free end toward B.
        grasp = await self.carry(a_grip, grasp, self.handovers[i], self.direction(i))
        await self.check_held(f"on the way to handover {label}")
        tilt = await self.check_tilt(f"of {a_grip} on the way to handover {label}")
        LOGGER.info("%s: bar tilt %.0f deg at the handover point", label, tilt)

        # 2. B comes down on the free end (the one away from A's fingers) and closes on it.
        await asyncio.sleep(0.2)
        a_tcp = grasp.tcp
        b_tcp, b_theta = await self.grab_end(
            b_grip,
            choose_end=lambda ends: max(ends, key=lambda e: dist_xy(e, a_tcp)),
            tcp_z=lambda end: end[2] - self.grip_depth,
            label=f"handover {label}",
        )

        # 3. Only now does A let go and back away.
        await self.grippers[a_grip].open()
        await asyncio.sleep(0.4)
        await self.move(a_grip, (a_tcp[0], a_tcp[1], a_tcp[2] + self.approach), grasp.theta, linear=True)
        center, axis = await self.bar_pose()
        if center[2] < self.drop_z:
            raise TaskFailed(f"bar dropped right after handover {label} (it is at z = {center[2]:.0f} mm)")
        # 4. A goes home now, planned around the bar, so it is out of the way
        #    before B carries the bar on (the planner doesn't know B holds it).
        await self.go_home(i, world_state=self.bar_obstacle(center, axis))
        return await self.measure_grasp(b_tcp, b_theta)

    async def place(self, gripper: str, grasp: Grasp, arm_base: Optional[Sequence[float]]) -> None:
        """Set the bar down on the goal pad, its center away from the placing arm."""
        goal = (self.goal_pad[0], self.goal_pad[1])
        away = heading((goal[0] - arm_base[0], goal[1] - arm_base[1])) if arm_base else heading(goal)
        above = (goal[0], goal[1], self.bar_rest_z + 3 + self.approach)
        grasp = await self.carry(gripper, grasp, above, away)
        down = (goal[0], goal[1], self.bar_rest_z + 3)
        grasp = await self.carry(gripper, grasp, down, away, linear=True)
        await self.grippers[gripper].open()
        await asyncio.sleep(0.4)
        t = grasp.tcp
        await self.move(gripper, (t[0], t[1], t[2] + self.approach), grasp.theta, linear=True)

    async def run_task(self, max_handovers: Optional[int] = None) -> dict:
        n = len(self.chain)
        total = n if max_handovers is None else min(n, max_handovers)
        times: List[float] = []
        self.tilts: List[float] = []
        done = 0

        def metrics(**extra) -> dict:
            m = {"handovers_completed": done, "handovers_total": n, "handover_times_s": times,
                 "max_tilt_deg": max(self.tilts, default=0.0)}
            m.update(extra)
            return m
        base = lambda i: self.bases[i] if self.bases else None  # noqa: E731
        self.progress = {"step": "pick", "handovers_completed": 0, "handovers_total": n}
        if not getattr(self, "home_poses", None):
            await self.record_home_poses()  # every arm is home after reset

        try:
            grasp = await self.pick(self.gripper_names[0], base(0))
            for i in range(total):
                t0 = time.monotonic()
                self.progress.update(step=f"handover {self.chain[i]} -> {self.chain[(i + 1) % n]}")
                LOGGER.info("handover %d/%d: %s -> %s", i + 1, n, self.chain[i], self.chain[(i + 1) % n])
                grasp = await self.handover(i, grasp)
                times.append(round(time.monotonic() - t0, 1))
                done += 1
                self.progress.update(handovers_completed=done)

            if total < n:
                return {
                    "passed": False,
                    "summary": f"stopped after {done} of {n} handovers (max_handovers was set)",
                    "metrics": metrics(),
                }

            self.progress.update(step="place on the goal pad")
            # Last handover was arm-N -> arm-1, so arm-1 holds the bar again.
            await self.place(self.gripper_names[0], grasp, base(0))
            await self.go_home(0)
        except TaskFailed as e:
            return {
                "passed": False,
                "summary": str(e),
                "metrics": metrics(),
            }

        await asyncio.sleep(0.8)
        center, _ = await self.bar_pose()
        err = dist_xy(center, self.goal_pad)
        on_pad = abs(center[0] - self.goal_pad[0]) <= 60 and abs(center[1] - self.goal_pad[1]) <= 50 and center[2] < self.bar_rest_z + 20
        final = metrics(goal_error_mm=round(err, 1))
        if on_pad:
            return {"passed": True, "summary": f"bar went around all {n} arms and landed on the goal pad ({err:.0f} mm off center)", "metrics": final}
        return {
            "passed": False,
            "summary": f"bar went around all {n} arms but missed the goal pad: center at ({center[0]:.0f}, {center[1]:.0f}, {center[2]:.0f}) mm",
            "metrics": final,
        }

    async def run(self, max_handovers: Optional[int] = None) -> dict:
        """Run the task once, time it, and keep the result for `status`."""
        start = time.monotonic()
        try:
            result = await self.run_task(max_handovers)
        except Exception as e:
            LOGGER.exception("run_task failed")
            result = {"passed": False, "summary": f"run_task raised {type(e).__name__}: {e}", "metrics": {}}
        result.setdefault("metrics", {})["run_time_s"] = round(time.monotonic() - start, 2)
        self.last_result = result
        self.progress = None
        return result

    async def status(self) -> dict:
        """The result of the last run, or progress if one is running."""
        if self._task and not self._task.done() and self.progress:
            return {"running": True, **self.progress}
        return self.last_result or {"passed": None, "summary": "no run yet", "metrics": {}}

    async def do_command(
        self,
        command: Mapping[str, ValueTypes],
        *,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> Mapping[str, ValueTypes]:
        cmd = command.get("command")
        if cmd == "status":
            return await self.status()
        if self._task and not self._task.done():
            raise ValueError("a run is in progress; send {\"command\": \"status\"} to follow it")
        if cmd == "reset":
            return await self.reset()
        if cmd == "run":
            limit = command.get("max_handovers")
            limit = int(limit) if limit is not None else None
            self._task = asyncio.create_task(self.run(limit))
            if command.get("wait", True) is False:
                return {"started": True, "summary": "running; send {\"command\": \"status\"} to follow it"}
            return await asyncio.shield(self._task)
        raise ValueError(f"Unknown command {cmd!r}. Use reset, run or status.")
