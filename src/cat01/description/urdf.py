"""Generate the CAT-01 URDF from configs/robot.yaml.

Why generate instead of hand-writing? A URDF repeats every number many times
(4 legs x 3 links x inertia, limits, offsets). Generating it from the spec
means a change to ``robot.yaml`` reaches the model exactly once, and a test
fails if the committed file is stale.

Why URDF and not USD directly? URDF is plain XML that we can produce and test
on the Mac. On the GPU host, Isaac Sim / Isaac Lab's URDF importer converts it
to USD with the physics schemas filled in (Milestone 3). See ADR 0004.

Modelling simplifications (all stated in docs/kinematics.md):
* Body segments and head are uniform boxes; thigh/shank are cylinders.
* The thigh's centre of mass sits 30 % down its length (knee motor rides
  high on the thigh); other links use geometric centres.
* Effort limit = actuator stall torque; the continuous rating and the
  torque-speed curve are modelled in the actuator model (Milestone 4).

Run: ``cat01-urdf`` (writes assets/robot/cat01.urdf) or ``cat01-urdf --check``.
"""

from __future__ import annotations

import argparse
import difflib
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from cat01.config import DEFAULT_ROBOT_CONFIG, REPO_ROOT, RobotSpec, load_robot_spec
from cat01.kinematics.body import hip_in_segment

DEFAULT_URDF = REPO_ROOT / "assets" / "robot" / "cat01.urdf"

HIP_BLOCK = 0.03  # m, size of the hip bracket box
THIGH_RADIUS = 0.012
SHANK_RADIUS = 0.008
CROSS_BLOCK = 0.02
THIGH_COM_FRACTION = 0.3


def _f(x: float) -> str:
    """Deterministic, compact float formatting (keeps the golden file stable)."""
    s = f"{x:.6g}"
    return "0" if s in ("-0", "0") else s


def _vec(v) -> str:
    return " ".join(_f(float(c)) for c in v)


def box_inertia(m: float, lx: float, ly: float, lz: float) -> tuple[float, float, float]:
    """Principal inertias of a uniform box about its centre."""
    return (m * (ly**2 + lz**2) / 12, m * (lx**2 + lz**2) / 12, m * (lx**2 + ly**2) / 12)


def cylinder_inertia(m: float, r: float, h: float) -> tuple[float, float, float]:
    """Uniform cylinder along z, about its centre."""
    side = m * (3 * r**2 + h**2) / 12
    return (side, side, m * r**2 / 2)


def _inertial(link: ET.Element, mass: float, com, inertia) -> None:
    el = ET.SubElement(link, "inertial")
    ET.SubElement(el, "origin", xyz=_vec(com), rpy="0 0 0")
    ET.SubElement(el, "mass", value=_f(mass))
    ixx, iyy, izz = inertia
    ET.SubElement(el, "inertia", ixx=_f(ixx), ixy="0", ixz="0", iyy=_f(iyy), iyz="0", izz=_f(izz))


def _shape(link: ET.Element, kind: str, xyz, geom: tuple[str, dict], material: str | None) -> None:
    el = ET.SubElement(link, kind)
    ET.SubElement(el, "origin", xyz=_vec(xyz), rpy="0 0 0")
    g = ET.SubElement(el, "geometry")
    ET.SubElement(g, geom[0], **geom[1])
    if material:
        ET.SubElement(el, "material", name=material)


def _box_geom(lx, ly, lz):
    return ("box", {"size": _vec((lx, ly, lz))})


def _cyl_geom(r, h):
    return ("cylinder", {"radius": _f(r), "length": _f(h)})


def _visual_and_collision(link, xyz, geom, material="body") -> None:
    _shape(link, "visual", xyz, geom, material)
    _shape(link, "collision", xyz, geom, None)


def _joint(robot, name, kind, parent, child, xyz, axis=None, limits=None) -> None:
    j = ET.SubElement(robot, "joint", name=name, type=kind)
    ET.SubElement(j, "origin", xyz=_vec(xyz), rpy="0 0 0")
    ET.SubElement(j, "parent", link=parent)
    ET.SubElement(j, "child", link=child)
    if axis is not None:
        ET.SubElement(j, "axis", xyz=_vec(axis))
    if limits is not None:
        lower, upper, effort, velocity = limits
        ET.SubElement(
            j, "limit", lower=_f(lower), upper=_f(upper), effort=_f(effort), velocity=_f(velocity)
        )


def _limits(spec: RobotSpec, joint, mirror: bool = False):
    act = spec.actuators[joint.actuator]
    lo, hi = (-joint.upper, -joint.lower) if mirror else (joint.lower, joint.upper)
    return lo, hi, act.stall_torque, act.max_velocity


def build_urdf(spec: RobotSpec) -> ET.Element:
    robot = ET.Element("robot", name=spec.name.lower().replace("-", ""))
    for name, rgba in (("body", "0.85 0.55 0.25 1"), ("leg", "0.25 0.25 0.28 1")):
        ET.SubElement(ET.SubElement(robot, "material", name=name), "color", rgba=rgba)

    g = spec.spine_gap / 2
    fs, rs, hd = spec.front_segment, spec.rear_segment, spec.head
    j_yaw, j_pitch = spec.spine_joints

    # --- body: rear (root) -> spine cross -> front -> head ------------------
    rear = ET.SubElement(robot, "link", name="rear_segment")
    c = (-(g + rs.length / 2), 0, 0)
    _inertial(
        rear,
        spec.link_mass("rear_segment"),
        c,
        box_inertia(spec.link_mass("rear_segment"), rs.length, rs.width, rs.height),
    )
    _visual_and_collision(rear, c, _box_geom(rs.length, rs.width, rs.height))

    cross = ET.SubElement(robot, "link", name="spine_cross")
    m = spec.link_mass("spine_cross")
    _inertial(cross, m, (0, 0, 0), box_inertia(m, CROSS_BLOCK, CROSS_BLOCK, CROSS_BLOCK))
    _shape(cross, "visual", (0, 0, 0), _box_geom(CROSS_BLOCK, CROSS_BLOCK, CROSS_BLOCK), "leg")
    # no collision on the cross block: it sits inside the gap between segments

    front = ET.SubElement(robot, "link", name="front_segment")
    c = (g + fs.length / 2, 0, 0)
    _inertial(
        front,
        spec.link_mass("front_segment"),
        c,
        box_inertia(spec.link_mass("front_segment"), fs.length, fs.width, fs.height),
    )
    _visual_and_collision(front, c, _box_geom(fs.length, fs.width, fs.height))

    head = ET.SubElement(robot, "link", name="head")
    m = spec.link_mass("head")
    _inertial(head, m, (0, 0, 0), box_inertia(m, hd.length, hd.width, hd.height))
    _visual_and_collision(head, (0, 0, 0), _box_geom(hd.length, hd.width, hd.height))

    _joint(
        robot,
        j_yaw.name,
        "revolute",
        "rear_segment",
        "spine_cross",
        (0, 0, 0),
        (0, 0, 1),
        _limits(spec, j_yaw),
    )
    _joint(
        robot,
        j_pitch.name,
        "revolute",
        "spine_cross",
        "front_segment",
        (0, 0, 0),
        (0, 1, 0),
        _limits(spec, j_pitch),
    )
    _joint(
        robot, "head_fixed", "fixed", "front_segment", "head", (g + fs.length + hd.length / 2, 0, 0)
    )

    # --- legs -----------------------------------------------------------------
    legs = spec.legs
    j_abad, j_flex, j_knee = legs.joints
    l1, l2, d = legs.thigh_length, legs.shank_length, legs.hip_offset_y
    for name in legs.names:
        end, side_name = name.split("_")
        side = 1 if side_name == "left" else -1
        parent = f"{end}_segment"
        forward_knee = legs.knee_direction[end] == "forward"

        hip = ET.SubElement(robot, "link", name=f"{name}_hip")
        m = spec.link_mass("hip")
        c = (0, side * d / 2, 0)
        _inertial(hip, m, c, box_inertia(m, HIP_BLOCK, HIP_BLOCK, HIP_BLOCK))
        _shape(hip, "visual", c, _box_geom(HIP_BLOCK, HIP_BLOCK, HIP_BLOCK), "leg")

        thigh = ET.SubElement(robot, "link", name=f"{name}_thigh")
        m = spec.link_mass("thigh")
        _inertial(thigh, m, (0, 0, -THIGH_COM_FRACTION * l1), cylinder_inertia(m, THIGH_RADIUS, l1))
        _shape(thigh, "visual", (0, 0, -l1 / 2), _cyl_geom(THIGH_RADIUS, l1), "leg")
        _shape(thigh, "collision", (0, 0, -l1 / 2), _cyl_geom(THIGH_RADIUS, l1), None)

        shank = ET.SubElement(robot, "link", name=f"{name}_shank")
        m = spec.link_mass("shank")
        _inertial(shank, m, (0, 0, -l2 / 2), cylinder_inertia(m, SHANK_RADIUS, l2))
        _shape(shank, "visual", (0, 0, -l2 / 2), _cyl_geom(SHANK_RADIUS, l2), "leg")
        _shape(shank, "collision", (0, 0, -l2 / 2), _cyl_geom(SHANK_RADIUS, l2), None)
        foot = ("sphere", {"radius": _f(legs.foot_radius)})
        _shape(shank, "visual", (0, 0, -l2), foot, "body")
        _shape(shank, "collision", (0, 0, -l2), foot, None)

        _joint(
            robot,
            f"{name}_{j_abad.name}",
            "revolute",
            parent,
            f"{name}_hip",
            hip_in_segment(spec, name),
            (1, 0, 0),
            _limits(spec, j_abad),
        )
        _joint(
            robot,
            f"{name}_{j_flex.name}",
            "revolute",
            f"{name}_hip",
            f"{name}_thigh",
            (0, side * d, 0),
            (0, 1, 0),
            _limits(spec, j_flex),
        )
        _joint(
            robot,
            f"{name}_{j_knee.name}",
            "revolute",
            f"{name}_thigh",
            f"{name}_shank",
            (0, 0, -l1),
            (0, 1, 0),
            _limits(spec, j_knee, mirror=forward_knee),
        )
    return robot


def urdf_string(spec: RobotSpec) -> str:
    root = build_urdf(spec)
    ET.indent(root, space="  ")
    header = (
        '<?xml version="1.0"?>\n'
        "<!-- GENERATED by `cat01-urdf` from configs/robot.yaml. Do not edit by hand. -->\n"
    )
    return header + ET.tostring(root, encoding="unicode") + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the CAT-01 URDF from robot.yaml")
    parser.add_argument("--config", default=str(DEFAULT_ROBOT_CONFIG))
    parser.add_argument("--out", default=str(DEFAULT_URDF))
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit 1 if the file on disk differs from a fresh generation",
    )
    args = parser.parse_args(argv)
    text = urdf_string(load_robot_spec(args.config))
    out = Path(args.out)
    if args.check:
        current = out.read_text(encoding="utf-8") if out.exists() else ""
        if current != text:
            sys.stdout.writelines(
                difflib.unified_diff(
                    current.splitlines(True), text.splitlines(True), str(out), "generated"
                )
            )
            print(f"\n{out} is stale — run `cat01-urdf`.")
            return 1
        print(f"{out} is up to date.")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
