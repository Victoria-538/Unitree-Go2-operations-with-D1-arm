import DH_parameters as dh
import numpy as np

# ------------------------------------------------------------------
# Link data from d1_description.csv  (mass kg, CoM xyz in the URDF link frame, m)
# ------------------------------------------------------------------
BASE_MASS = 0.568
BASE_COM  = np.array([0.0017, 0.0, 0.0295])
 
LINK_MASS = np.array([0.368, 0.477, 0.159, 0.224, 0.134, 0.238])      # Link1..Link6
LINK_COM  = np.array([
    [-0.000843, -0.000119,  0.0223535],   # Link1
    [ 0.00011,   0.184077, -0.027408 ],   # Link2
    [ 0.017869,  0.04318,  -0.0275   ],   # Link3
    [-0.000626,  0.00038,   0.105418 ],   # Link4
    [ 0.044336,  0.005481, -0.023801 ],   # Link5
    [ 7.0e-6,    3.65e-3,   0.076577 ],   # Link6
])


# ------------------------------------------------------------------
# The CoMs above are in the URDF link frames, NOT the DH frames.
# URDF_link_i = DH_frame_i @ C[i]  (constant, verified at random joint angles)
# ------------------------------------------------------------------
def _C(R, t):
    M = np.eye(4); M[:3, :3] = R; M[:3, 3] = t; return M
 
C_DH_TO_URDF = [
    None,                                                                  # base: DH frame 0 = base_link
    _C(np.eye(3),                                   [0, 0, -0.0563]),      # Link1
    _C([[0, 1, 0], [1, 0, 0], [0, 0, -1]],          [0, 0,  0     ]),      # Link2
    _C([[0, -1, 0], [-1, 0, 0], [0, 0, -1]],        [0, 0, -0.0275]),      # Link3
    _C([[-1, 0, 0], [0, -1, 0], [0, 0, 1]],         [0, 0, -0.1402]),      # Link4
    _C([[0, 1, 0], [1, 0, 0], [0, 0, -1]],          [0, 0, -0.0238]),      # Link5
    _C(np.diag([1.0, -1.0, -1.0]),                  [0, 0,  0     ]),      # Link6
]

def _pt(T, p):
    """Transform a 3-vector p by the 4x4 transform T."""
    return T[:3, :3] @ p + T[:3, 3]

def arm_com(q, opening=0.0, T_base=np.eye(4), include_gripper=True):
    """
    CoM of the D1 arm (+ gripper) for joint angles q.
    Returns (com_xyz, total_mass), expressed in the frame T_base is defined in.
    """
    T, _ = dh.fk(q, T_base=T_base)
 
    masses = [BASE_MASS]
    points = [_pt(T[0], BASE_COM)]                 # base_link frame = T_base
 
    for i in range(6):
        T_urdf = T[i + 1] @ C_DH_TO_URDF[i + 1]
        masses.append(LINK_MASS[i])
        points.append(_pt(T_urdf, LINK_COM[i]))
 
    if include_gripper:
        F1, F2 = dh.gripper_frames(T[6], opening)
        masses += [dh.FINGER_MASS, dh.FINGER_MASS]
        points += [_pt(F1, dh.FINGER1_COM), _pt(F2, dh.FINGER2_COM)]
 
    masses = np.array(masses)
    points = np.array(points)
    total = masses.sum()
    return (masses[:, None] * points).sum(axis=0) / total, total
 
if __name__ == "__main__":
    com, m = arm_com(np.zeros(6))
    print("D1 arm CoM (base frame):", com, " mass:", m, "kg")
