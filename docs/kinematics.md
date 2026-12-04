# Kinematics and Robot Description

*Milestone 2. Code: `src/cat01/kinematics/`, `src/cat01/description/urdf.py`.
Everything here is pure NumPy and tested on the Mac.*

## Frames

```
            z (up)
            │   x (forward)
            │  ╱
            │ ╱
   y ───────●  root frame = rear segment, origin at the spine joint centre
  (left)
```

- **Root link: the rear segment.** The chain runs
  `rear_segment → spine_yaw → spine_cross → spine_pitch → front_segment → head`.
  Choosing the rear makes the yaw axis come first, so the pitch axis always
  stays horizontal (see `mechanical_design.md`). Which link is the root
  doesn't change the physics. It only decides which coordinates are "fixed" in
  our equations.
- **Front segment orientation:** `R = Rz(yaw) · Ry(pitch)`. **Positive pitch
  tips the front nose-down, so the back arches up (flexion).**
- **Hip frame:** origin on the ab/ad axis, axes parallel to the segment the leg
  is bolted to.

## One leg

Joints `q = (hip_abad, hip_flex, knee)`. At `q = 0` the leg hangs straight
down, offset sideways by `hip_offset` (2.5 cm) from the ab/ad axis.

**Forward kinematics (FK)** answers *"where is the foot for these angles?"*
In the leg's side view, rotating a downward link of length L by angle a about
+y puts its end at `(-L sin a, -L cos a)`. The thigh uses angle `hip_flex`;
the shank uses `hip_flex + knee`, because angles add along a chain. Then the
whole leg plane is rotated about x by `hip_abad`.

**Inverse kinematics (IK)** answers the question a gait generator asks:
*"what angles put the foot here?"* (`leg.inverse`). It works in three steps:
1. **ab/ad.** Seen from the front, the foot lies on a circle around the ab/ad
   axis. Pick the angle that puts the leg plane through the foot.
2. **Knee.** The thigh, shank and hip-to-foot line form a triangle, so the law
   of cosines gives `cos(knee)`. Its sign chooses a backward or forward knee.
3. **Hip flex.** Take the direction to the foot, then subtract the angle the
   bent shank adds.

The solver only handles feet *below* the hip, which is always the case when
walking. A random-pose test found this limit; the test now samples only inside
that domain, and `leg.foot_below_hip()` checks for it explicitly.

**Jacobian and torque.** `J = ∂foot/∂q` is a 3×3 matrix that says how the foot
moves for a small joint motion. By virtual work, **τ = Jᵀ F** gives the joint
torques needed to press on the ground with force F. A test checks that this
matches Milestone 1's lever-arm knee torque to within 1e-6, so two independent
methods agree.

## Knee direction (decision)

**Cat-like, with knees pointing inward:** the front knees point backward and
the rear knees point forward. This matches feline limb layout and the common
"X" configuration on research quadrupeds. The risk is that the knees close in
on each other when the spine flexes. The check `body.knee_gap` gives 11.3 cm
between front and rear knees standing, and 7.5 cm at full flexion (+35°), so
there's room. The setting is `legs.knee_direction` in `robot.yaml`, and
everything (IK branch, URDF joint limits) follows from it.

## Finding: the segments collided at full yaw

The Milestone 1 draft had a 2 cm gap between segments and ±30° of spine yaw.
A corner-based box check (`body.segment_clearance`) showed **the segments
overlap by about 1 mm** at combined yaw and pitch extremes. This is exactly
the kind of problem to find on paper rather than in a simulator, where it would
show up as jitter or explosions, or on hardware as a broken part.

| Spine gap | Yaw ±30° | ±26° | ±23° |
|---|---|---|---|
| 2.0 cm | −1.0 mm | −0.1 mm | +0.3 mm |
| 2.5 cm | +0.3 mm | +1.0 mm | +1.3 mm |
| **3.0 cm** | +1.5 mm | **+2.0 mm** | +2.3 mm |

*(Worst clearance with pitch over its full ±35° range.)*

**Fix:** a 3.0 cm gap with yaw ±0.45 rad (±26°). Overall length goes to
30 cm, still inside the target. A test now enforces ≥ 1.5 mm clearance across
the whole spine range, and another test records the old collision. For
hardware, a tapered "waist" would give back yaw range without lengthening the
body.

## Finding (M4): the M2 check itself was wrong

MuJoCo's exact convex distance showed the segments still **overlapped by
3.2 mm** at combined yaw ±26° and pitch ±35°. The M2 check only tested box
*corners*, but two boxes can interpenetrate edge-to-edge with every corner
outside the other box. The M2 code's docstring described the corner check as
"exact for these box-on-box cases near the joint". That was never verified,
and it was wrong.

- The check now samples points along all 12 edges of each box, and a test pins
  it to MuJoCo's exact distance to within 0.5 mm at 25 spine poses.
- The limits are now **yaw ±20°, pitch ±30°**. The exact clearance at the
  worst corner is **2.08 mm**.

| Limits (gap 3 cm) | Worst exact clearance |
|---|---|
| ±26° / ±35° (M2) | −3.24 mm (overlap) |
| ±23° / ±30° | +0.19 mm |
| **±20° / ±30° (chosen)** | **+2.08 mm** |
| ±20° / ±23° | +4.59 mm |

Lesson: verify a geometric approximation against an exact method before
trusting it.

## The URDF

`cat01-urdf` writes `assets/robot/cat01.urdf` from `robot.yaml`; `cat01-urdf
--check` (and a unit test) fails if the committed file is stale.

| Link | Shape (collision) | Mass source |
|---|---|---|
| rear_segment (root), front_segment, head | boxes | `mass_budget` |
| spine_cross | none (sits inside the gap) | `mass_budget` |
| *_hip | none (visual box only) | `mass_budget` |
| *_thigh | cylinder r = 12 mm, CoM 30 % down | `mass_budget` |
| *_shank | cylinder r = 8 mm + foot sphere r = 8 mm | `mass_budget` |

- 14 revolute joints named `spine_yaw`, `spine_pitch`, `{leg}_hip_abad`,
  `{leg}_hip_flex` and `{leg}_knee`. The effort limit is the stall torque and
  the velocity limit is the no-load speed.
- Inertias come from uniform solids. They are approximations, and are replaced
  by CAD values if CAD exists later.
- **Independent verification:** a test loads the URDF with a third-party
  parser (`yourdfpy`) and checks that its foot positions match
  `cat01.kinematics` for random poses. They agree to within 1e-9 m (observed
  error ~1e-16).
- Contact sensing will be on the shank links, since the foot sphere is part
  of the shank.

**Not yet verified:** how PhysX behaves with these masses and inertias (light
links next to a heavy body can be numerically stiff). That's Milestone 4.
