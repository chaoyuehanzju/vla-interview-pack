# Deprecated Local UR5 Assets

These files are local handwritten teaching assets and are not used by the
official reproduction path.

Use these sources instead:

- ROS2/RViz/MoveIt: `/opt/ros/humble/share/ur_description/urdf/ur.urdf.xacro`
- MoveIt SRDF/config: `/opt/ros/humble/share/ur_moveit_config`
- MuJoCo UR5e: `third_party/mujoco_menagerie/universal_robots_ur5e/ur5e.xml`

Run the provenance check:

```bash
cd /home/ubuntu2204/projects/vla
python3 scripts/official_source_audit.py
```
