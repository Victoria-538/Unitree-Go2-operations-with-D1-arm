import numpy as np
import matplotlib.pyplot as plt
from pytransform3d import transformations as pt

np.set_printoptions(precision=4, suppress=True)

# ==========================================
# 1. KINEMATIC MATRIX DEFINITIONS
# ==========================================
def mdh_matrix(alpha, a, d, theta):
    """Modified (Craig) DH: T(i-1,i) = Rx(alpha) Dx(a) Rz(theta) Dz(d)"""
    ca = np.cos(alpha)
    sa = np.sin(alpha)

    ct = np.cos(theta)
    st = np.sin(theta)

    return np.array([
        [ct,    -st,   0,       a],
        [st*ca, ct*ca, -sa, -sa*d],
        [st*sa, ct*sa, ca,   ca*d],
        [0,     0,     0,       1],
    ])
# ============================================
# 2. D1 MODIFIED DH PARAMETERS
# ============================================
# Columns: [alpha, a, d, theta_offset]
D1_DH = np.array([
    [0,           0,       0.1096,  np.pi  ],
    [np.pi/2,     0,      -0.0280,  np.pi/2],
    [0,           0.2693,  0.0266, -np.pi  ],
    [np.pi/2,    -0.042,   0.1979, -np.pi  ],
    [np.pi/2,     0.0001,  0.0001,  0      ],
    [np.pi/2,    -0.0011, -0.0825,  np.pi  ],
])

# Joint limits from the D1 URDF (rad)
Q_LIMITS = np.array([
    [-2.35, 2.35],
    [-1.57, 1.57],
    [-1.57, 1.57],
    [-2.35, 2.35],
    [-1.57, 1.57],
    [-2.35, 2.35],
])


# ==========================================
# 3. GRIPPER (from d1_description URDF)
# ==========================================

def rpy_matrix(r, p, y):
    """URDF rpy -> rotation matrix (R = Rz(y) Ry(p) Rx(r))."""
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx
 
def urdf_transform(xyz, rpy):
    T = np.eye(4)
    T[:3, :3] = rpy_matrix(*rpy)
    T[:3, 3] = xyz
    return T

# The URDF Link6 frame has the same origin as DH frame 6 but is rotated
# 180 deg about x (y and z flipped). Checked numerically against the URDF
# at several random joint configurations: the offset is constant.
T_6_LINK6 = np.diag([1.0, -1.0, -1.0, 1.0])
 
# Finger joints, expressed in the URDF Link6 frame.
#   Joint7_1 -> Link7_1 : prismatic, axis -z (finger frame), travel  0 .. +0.03 m
#   Joint7_2 -> Link7_2 : prismatic, axis +z (finger frame), travel -0.03 .. 0 m
# Both finger x-axes point along Link6 +z (the approach direction); the finger
# z-axes lie along Link6 y. Finger 1 is at -y, finger 2 at +y. q = 0 is closed.
T_LINK6_F1 = urdf_transform((-0.0056012, -0.029636, 0.0706), (-1.5714, -1.5708, 0))
T_LINK6_F2 = urdf_transform((-0.0056388,  0.029640, 0.0706), ( 1.5702, -1.5708, 0))
FINGER_AXIS_1 = np.array([0.0, 0.0, -1.0])
FINGER_AXIS_2 = np.array([0.0, 0.0,  1.0])
FINGER_TRAVEL = 0.03          # m per finger (fully open)

# Inertial data (finger frame) for the CoM module
FINGER_MASS = 0.015046        # kg each
FINGER1_COM = np.array([0.018927,  0.006, 0.012082])
FINGER2_COM = np.array([0.018927, -0.006, 0.012082])

# Tool point = centre between the fingertips, expressed in Link6.
# FINGER_LENGTH is an ESTIMATE (URDF only gives the mesh) - measure and replace.
FINGER_LENGTH = 0.04
FINGER_BASE_Z = 0.0706
T_LINK6_TOOL = np.eye(4)
T_LINK6_TOOL[:3, 3] = [-0.0056, 0.0, FINGER_BASE_Z + FINGER_LENGTH]
T_6_TOOL = T_6_LINK6 @ T_LINK6_TOOL     # tool z-axis = approach direction

def gripper_frames(T6, opening=0.0):
    """
    Finger frames for a given flange pose T6 (= T[6] from fk).
    opening : travel of EACH finger in metres, 0 (closed) .. 0.03 (fully open)
    Returns (T_finger1, T_finger2) in the same frame as T6.
    """
    opening = float(np.clip(opening, 0.0, FINGER_TRAVEL))
    q1, q2 = opening, -opening            # URDF joint values (mirrored limits)
    T = []
    for T_link6_f, axis, qj in ((T_LINK6_F1, FINGER_AXIS_1, q1),
                                (T_LINK6_F2, FINGER_AXIS_2, q2)):
        slide = np.eye(4)
        slide[:3, 3] = axis * qj
        T.append(T6 @ T_6_LINK6 @ T_link6_f @ slide)
    return T[0], T[1]


# ============================================
# 4. FORWARD KINEMATICS
# =============================================

#input: joint angles, base frame (I for results in arm base frame, repalce for Go2 frame), DH parameters table
def fk(q, T_base=np.eye(4), dh = D1_DH, T_tool=T_6_TOOL):
    """Return [T_base_0 ... T_base_6] for joint angles q (6,)."""
    T = [T_base]
    for qi, (alpha, a, d, off) in zip(q, dh):
        """Zip() pairs each joint angle with its row of the DH table.
        Each row is unpacked into alpha, a, d, off (the theta offset), 
        and qi is the joint angle"""
        T.append(T[-1] @ mdh_matrix(alpha, a, d, qi + off))
    return T, T[-1] @ T_tool


def within_limits(q, limits=Q_LIMITS):
    q = np.asarray(q)
    return bool(np.all((q >= limits[:, 0]) & (q <= limits[:, 1])))


# ==========================================
# 5. PLOTTING
# ==========================================
def plot_frames(transforms, T_tool=None, fingers=(), title="Unitree D1 Modified DH Frames"):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
 
    for i, T in enumerate(transforms):
        pt.plot_transform(ax=ax, A2B=T, s=0.05, name=f"{i}")
 
    pts = [T[:3, 3] for T in transforms]
    if T_tool is not None:
        pt.plot_transform(ax=ax, A2B=T_tool, s=0.05, name="tool")
        pts.append(T_tool[:3, 3])
    for k, Tf in enumerate(fingers, start=1):
        pt.plot_transform(ax=ax, A2B=Tf, s=0.03, name=f"7_{k}")
    pts_arm = np.array(pts)
    pts = np.array(pts + [Tf[:3, 3] for Tf in fingers])
    ax.plot(*pts_arm.T, "k-", lw=1)      # links, flange -> tool
 
    centre = (pts.max(0) + pts.min(0)) / 2
    half = max((pts.max(0) - pts.min(0)).max() / 2, 0.1) + 0.1
    ax.set_xlim(centre[0]-half, centre[0]+half)
    ax.set_ylim(centre[1]-half, centre[1]+half)
    ax.set_zlim(centre[2]-half, centre[2]+half)
    ax.set_box_aspect((1, 1, 1))
 
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_zlabel("Z (m)")
    ax.set_title(title)
    plt.show()
 
if __name__ == "__main__":
    q0 = np.zeros(6)
    T, T_tool = fk(q0)
    for i, Ti in enumerate(T):
        print(f"\nT_0{i}:\n{Ti}")
    print(f"\nT_tool:\n{T_tool}")
    print("\nTool position (m):", T_tool[:3, 3])
 
    F1, F2 = gripper_frames(T[6], opening=0.015)   # half open
    print("\nLink7_1 origin (m):", F1[:3, 3])
    print("Link7_2 origin (m):", F2[:3, 3])
    plot_frames(T, T_tool, fingers=(F1, F2))
