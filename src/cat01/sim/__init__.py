"""Isaac Sim / Isaac Lab adapter layer. PLANNED: Milestones 3-4.

This is the ONLY package (with ``cat01.learning``) allowed to import
``isaacsim`` / ``isaaclab``. Keep it thin: it translates between the simulator
and the pure-Python modules (kinematics, control, sensors, evaluation), so the
interesting logic stays testable on a laptop.
"""
