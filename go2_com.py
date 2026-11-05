"""
Compact Go2 kinematics + CoM model (body frame = URDF 'base' frame).
 
Only the hip / thigh / calf joints and the foot are modelled. All other URDF links
(rotors, head, calf-lower parts) are lumped into the nearest moving link so that
no mass is lost.
 
Joint vector q has 12 entries in Unitree SDK order:
    [FR_hip, FR_thigh, FR_calf, FL_hip, FL_thigh, FL_calf,
     RR_hip, RR_thigh, RR_calf, RL_hip, RL_thigh, RL_calf]  ->  q[3*leg + joint]
Rotation axes: hip = x, thigh = y, calf = y (right-hand rule).
"""
import numpy as np

LEGS = ["FR", "FL", "RR", "RL"]    #legs oindexed as per Go2 datasheet

#hip joint positions in body frame (m)
HIP_POS = {
    "FR": np.array([ 0.1934, -0.0465, 0.0]),
    "FL": np.array([ 0.1934,  0.0465, 0.0]),
    "RR": np.array([-0.1934, -0.0465, 0.0]),
    "RL": np.array([-0.1934,  0.0465, 0.0]),
}

L_THIGH_OFFSET = 0.0955      # hip to thigh joint, along +/- y
L_THIGH = 0.213              # thigh to calf joint, along -z
L_CALF  = 0.213              # calf joint to foot, along -z

# Joint limits from the URDF (rad): hip, thigh (front / rear differ), calf
Q_LIMITS_FRONT = np.array([[-1.0472, 1.0472], [-1.5708, 3.4907], [-2.7227, -0.83776]])
Q_LIMITS_REAR  = np.array([[-1.0472, 1.0472], [-0.5236, 4.5379], [-2.7227, -0.83776]])

# ---------------- mass data (URDF) ----------------
M_BASE, COM_BASE   = 6.921, np.array([0.021112, 0.0, -0.005366])
M_HIP,  M_THIGH, M_CALF = 0.678, 1.152, 0.154
M_ROTOR, M_FOOT    = 0.089, 0.040
M_HEAD = 0.001   

def _lump(items):
    """items: [(mass, xyz), ...] return (total mass, combined CoM)."""
    m = sum(i[0] for i in items)
    return m, sum(i[0] * np.asarray(i[1], float) for i in items) / m

def _leg_bodies(leg):
    """Lumped (mass, CoM) of the hip, thigh and calf bodies, each in its own joint frame."""
    s = 1.0 if leg[1] == "L" else -1.0    # side: left +, right -
    fx = 1.0 if leg[0] == "F" else -1.0   # front +. rear -
    hip   = _lump([(M_HIP,   [-0.0054 * fx,  0.00194 * s, -0.000105]),
                   (M_ROTOR, [0.0, -0.00015 * s, 0.0])])           # thigh rotor attachded to the hip
    thigh = _lump([(M_THIGH, [-0.00374, -0.0223 * s, -0.0327]),
                   (M_ROTOR, [0.0, -0.03235 * s, 0.0])])           # calf rotor attached to the thigh
    calf  = _lump([(M_CALF,  [0.00548, -0.000975 * s, -0.115]),
                   (M_FOOT,  [0.0, 0.0, -L_CALF])])           # foot link attached to the calf
    return hip, thigh, calf

# trunk = base + 4 hip rotors (fixed to the base) + head links
_trunk_items = [(M_BASE, COM_BASE),
                (M_HEAD, [0.285, 0, 0.01]), (M_HEAD, [0.293, 0, -0.06])]
for _leg in LEGS:                                   # hip rotors are fixed to the base
    _trunk_items.append((M_ROTOR, [0.11215 * (1 if _leg[0] == "F" else -1),
                                   0.04675 * (1 if _leg[1] == "L" else -1), 0.0]))
M_TRUNK, COM_TRUNK = _lump(_trunk_items)

# ---------------- kinematics ----------------
def _Rx(a):
    c, s = np.cos(a), np.sin(a); T = np.eye(4); T[1:3, 1:3] = [[c, -s], [s, c]]; return T
def _Ry(a):
    c, s = np.cos(a), np.sin(a); T = np.eye(4); T[0, 0], T[0, 2], T[2, 0], T[2, 2] = c, s, -s, c; return T
def _Tr(x, y, z):
    T = np.eye(4); T[:3, 3] = [x, y, z]; return T
def _pt(T, p):
    return T[:3, :3] @ p + T[:3, 3]
 
def leg_frames(leg, q3):
    """
    leg : "FR" | "FL" | "RR" | "RL";  q3 : (hip, thigh, calf) angles in rad
    Returns dict with 4x4 poses (body frame) of the hip, thigh and calf joint frames
    and the foot-centre position.
    """
    s = 1.0 if leg[1] == "L" else -1.0
    T_hip   = _Tr(*HIP_POS[leg]) @ _Rx(q3[0])
    T_thigh = T_hip   @ _Tr(0, s * L_THIGH_OFFSET, 0) @ _Ry(q3[1])
    T_calf  = T_thigh @ _Tr(0, 0, -L_THIGH)           @ _Ry(q3[2])
    foot    = _pt(T_calf, np.array([0.0, 0.0, -L_CALF]))
    return {"hip": T_hip, "thigh": T_thigh, "calf": T_calf, "foot": foot}

def go2_kinematics(q):
    """q: 12 joint angles (SDK order). Returns {leg: frames} and feet (4x3, FR FL RR RL)."""
    q = np.asarray(q, float)
    frames = {leg: leg_frames(leg, q[3*i:3*i+3]) for i, leg in enumerate(LEGS)}
    feet = np.array([frames[leg]["foot"] for leg in LEGS])
    return frames, feet

def go2_com(q):
    """
    CoM of the Go2 (no arm) in the body frame.
    Returns (com_xyz, total_mass, feet(4x3)).
    """
    frames, feet = go2_kinematics(q)
    masses, points = [M_TRUNK], [COM_TRUNK]
    for leg in LEGS:
        (mh, ch), (mt, ct), (mc, cc) = _leg_bodies(leg)
        f = frames[leg]
        masses += [mh, mt, mc]
        points += [_pt(f["hip"], ch), _pt(f["thigh"], ct), _pt(f["calf"], cc)]
    masses = np.array(masses); points = np.array(points)
    M = masses.sum()
    return (masses[:, None] * points).sum(axis=0) / M, M, feet

if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    stand = np.tile([0.0, 0.8, -1.5], 4)           # typical standing pose
    com, M, feet = go2_com(stand)
    print("mass", M, "kg\nCoM", com, "\nfeet (FR, FL, RR, RL):\n", feet)
