"""
Combined Go2 + D1 system centre of mass, in the Go2 body (URDF 'base') frame. 
system CoM = mass-weighted average of: dog, arm (+ gripper), optional payload,
and any extra hardware masses (mount bracket, cables, ...)
"""
import numpy as np
from dataclasses import dataclass
import DH_parameters as dh
import D1_CoM
import GO2_com

# ------------------------------------------------------------------
# D1 mount: pose of the D1 base frame in the Go2 body frame
# ------------------------------------------------------------------
def make_mount (x, y, z, roll = 0.0, pitch = 0.0, yaw = 0.0):
    """Transformation matrix of the D1 base frame in the Go2 body frame (metres, radians)."""
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = Rz @ Ry @ Rx
    T[:3, 3] = [x, y, z]
    return T

# PLACEHOLDER - a guess, NOT measured. Replace once the real arm position is measured.
#   x: forward of the body origin, y: left, z: above the hip-axis plane,
#   yaw: rotation of the D1 x-axis (forearm direction at q = 0) from the dog's forward direction.
T_MOUNT_PLACEHOLDER = make_mount(x=0.10, y=0.0, z=0.06, yaw=0.0)

# ------------------------------------------------------------------
@dataclass
class SystemCoM:
    com: np.ndarray         #system CoM, body frame (m)
    mass: float             #total mass (kg)
    dog_com: np.ndarray
    dog_mass: float
    arm_com: np.ndarray
    arm_mass: float
    payload_mass: float
    feet: np.ndarray              # 4X3 matrix of foot positions, FR FL RR RL. in body frame
    tool_pos: np.ndarray          #gripper tool point, in body frame

def system_com(q_dog, q_arm, opening = 0.0, payload_mass= 0.0, T_mount = T_MOUNT_PLACEHOLDER,
                  extra_masses = ()):
    """
    q_dog        : 12 leg joint angles (SDK order)
    q_arm        : 6 D1 joint angles (rad)
    opening      : gripper travel per finger, 0 (closed) .. 0.03 m
    payload_mass : mass held in the gripper (kg), assumed to sit at the tool point
    T_mount      : D1 base pose in the Go2 body frame
    extra_masses : iterable of (mass_kg, xyz_in_body_frame) for bracket, cables, etc.
    """
    dog_c, m_dog, feet = GO2_com.go2_com(q_dog)
    arm_c, m_arm = D1_CoM.arm_com(q_arm, opening, T_base=T_mount)
    _, T_tool = dh.fk(q_arm, T_base=T_mount)
    tool = T_tool[:3, 3]

    items = [(m_dog, dog_c), (m_arm, arm_c)]
    if payload_mass>0:
        items.append((payload_mass, tool))
    items += [(m, np.asarray(p, float)) for m, p in extra_masses]

    M = sum (m for m, _ in items)
    com = sum(m*p for m, p in items) / M
    return SystemCoM(com, M, dog_c, m_dog, arm_c, m_arm, payload_mass, feet, tool)

if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    # ---- inputs ----
    q_dog   = np.tile([0.0, 0.8, -1.5], 4)               # standing pose (rad)
    q_arm   = np.radians([0, -45, 45, 0, 30, 0])         # D1 joint angles (deg -> rad)
    opening = 0.015                                      # gripper travel per finger (m), 0..0.03
    payload = 0.0                                        # mass held in gripper (kg)
    # --------------------------------
    
    r = system_com(q_dog, q_arm, opening=opening, payload_mass=payload)
    print("system mass", round(r.mass, 3), "kg")
    print("system CoM (body frame):", r.com)
    print("dog-only CoM:           ", r.dog_com)