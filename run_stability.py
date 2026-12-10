import numpy as np
from system_CoM import system_com
from stability import margin_from_state

def g_from_slope(pitch = 0.0, roll = 0.0):
    """Gravity direction in the body frame for a body tilted nose-up by `pitch`
    and rolled by `roll` (rad, right-hand rule about x)."""
    return (-np.sin(pitch),
            -np.cos(pitch) * np.sin(roll),
            -np.cos(pitch) * np.cos(roll))

if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)

      # ---- inputs ----
    q_dog   = np.tile([0.0, 0.8, -1.5], 4)        # leg angles (rad), use the real posture on a slope
    q_arm   = np.radians([0, -45, 45, 0, 30, 0])  # D1 joint angles (deg -> rad)
    opening = 0.015                               # gripper travel per finger (m)
    payload = 0.0                                 # kg
    pitch   = np.radians(15)                      # slope, nose-up positive
    roll    = np.radians(0)                       # sideways slope
    # --------------------------------

    r = system_com(q_dog, q_arm, opening=opening, payload_mass=payload)
    m = margin_from_state(r.com, r.feet, g_body=g_from_slope(pitch, roll))

    print("system CoM:", r.com)
    print("margin (m):", m.margin, " inside:", m.inside, " limiting edge:", m.edge)