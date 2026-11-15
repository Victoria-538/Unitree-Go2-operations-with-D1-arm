"""
Static stability margin: project the CoM along gravity onto the ground plane and
measure the signed distance to the support polygon boundary.
 
    margin > 0 : CoM projection inside the polygon (stable), value = distance to nearest edge (m)
    margin = 0 : on the boundary
    margin < 0 : outside the polygon (tipping), value = -distance to the polygon
 
Inputs are in the Go2 body frame. g_body is the gravity ("down") direction expressed
in the body frame: (0, 0, -1) on level ground, from the IMU on a slope.
"""

import numpy as np
from typing import NamedTuple, Optional, Tuple

LEG_NAMES = ["FR", "FL", "RR", "RL"]

class Margin(NamedTuple):
    margin: float                     # signed distance(m)
    inside: bool
    edge: Optional[Tuple[str, str]]   # the two feet forming limiting edge (none if <2 feet)

# ------------------------------------------------------------------
def gravity_rotation(g_body):
    """Rotation R such that R @ g_body = (0, 0, -1): a frame whose z-axis is vertical."""
    g = np.asarray(g_body, float)           #g_body - gravity in Go2 body frame
    g = g/np.linalg.norm(g)                 #normalise
    down = np.array([0.0, 0.0, -1.0])       #target direction - straight down
    v = np.cross(g, down)                   #cross product between go2 down and real down - returns axis to rotate g about, length is sin(theta)
    c = float(g@down)                       #returns cos(theta)
    if np.linalg.norm(v) <1e-12:            #if g and down are parallel
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0]) #c>0: already points down (fltat floor, no rotation); c<0:points straight up(upside down), flip 180 deg
    K = np.array([[ 0,   -v[2], v[1]],      #skew-symmetrix matrix of v so K@vec is v x vec
                  [ v[2], 0,   -v[0]],
                  [-v[1], v[0], 0]])
    return np.eye(3) + K + K@K /(1.0+c) #rotation matrix from Rodrigues formula

def convex_hull(points):
    """Indices of the convex hull vertices of 2D points, counter-clockwise (monotone chain)."""
    idx = sorted(range(len(points)), key=lambda i: (points[i][0], points[i][1]))
    cross = lambda o, a, b: ((points[a][0]-points[o][0])*(points[b][1]-points[o][1])
                            -(points[a][1]-points[o][1])*(points[b][0]-points[o][0]))
    lower, upper = [], []
    for i in idx:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], i) <= 0: lower.pop()
        lower.append(i)
    for i in reversed(idx):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], i) <= 0: upper.pop()
        upper.append(i)
    return lower[:-1] + upper[:-1]
 
def _dist_to_segment(p, a, b):
    """distance from point p to line segment between a and b"""
    ab = b - a
    t = np.clip(((p - a) @ ab) / (ab @ ab), 0.0, 1.0) if ab @ ab > 0 else 0.0
    return float(np.linalg.norm(p - (a + t * ab)))

# ------------------------------------------------------------------
def stability_margin(com_xy, feet_xy, names=None):
    """
    com_xy  : (2,) CoM projected onto the horizontal plane
    feet_xy : (N,2) horizontal positions of the feet in contact
    names   : optional foot names (same order as feet_xy), used to report the limiting edge
    """
    p = np.asarray(com_xy, float)
    pts = np.asarray(feet_xy, float).reshape(-1, 2)
    names = names if names is not None else [str(i) for i in range(len(pts))]
    n = len(pts)                #number of feet in contact with the ground

    if n ==0:                   #no feet on the ground
        return Margin(-np.inf, False, None)
    hull = convex_hull(pts) if n>=3 else list(range(n)) #outline for 3 or 4 feet, points for 1 or 2 feet
    
    if len(hull) < 3:           #1 or 2 feet, no area
        if len(hull) == 1:      #1 foot
            return Margin(-float(np.linalg.norm(p - pts[hull[0]])), False, None) #margin = distance from CoM to single foot
        a, b = pts[hull[0]], pts[hull[-1]]  #2 feet
        return Margin(-_dist_to_segment(p, a, b), False, (names[hull[0]], names[hull[-1]])) #margin = distance to line segment between 2 feet
    
    signed, seg = [], []
    for k in range(len(hull)):  #3 or 4 feet, loop over each polygon edge
        a, b = pts[hull[k]], pts[hull[(k + 1) % len(hull)]]
        e = b - a               #edge vector
        signed.append((e[0]*(p[1]-a[1]) - e[1]*(p[0]-a[0])) / np.linalg.norm(e))   # >0 = inside (CCW)
        seg.append(_dist_to_segment(p, a, b))
    if min(signed) >= 0:        #if min of the distances is positive (inside the hull)
        k = int(np.argmin(signed)); margin, inside = float(signed[k]), True   #k is the nearest edge
    else:                       #if any of the distancdes is negative (outside the hull)
        k = int(np.argmin(seg));    margin, inside = -float(seg[k]), False
    return Margin(margin, inside, (names[hull[k]], names[hull[(k + 1) % len(hull)]]))

def margin_from_state(com, feet, contact=(True, True, True, True), g_body=(0.0, 0.0, -1.0)):
    """
    com     : system CoM (3,), body frame           (SystemCoM.com)
    feet    : 4x3 foot positions, body frame        (SystemCoM.feet), order FR FL RR RL
    contact : which feet are on the ground
    g_body  : gravity direction in the body frame
    """
    R = gravity_rotation(g_body)            #rotation matrix to point gravity straight down
    com_g = R @ np.asarray(com, float)      #rotate CoM to follow gravity
    feet_g = np.asarray(feet, float) @ R.T  #rotate feet for gravity
    sel = [i for i, c in enumerate(contact) if c] #only keeps the feet that are in contact with ground
    return stability_margin(com_g[:2], feet_g[sel, :2], [LEG_NAMES[i] for i in sel])