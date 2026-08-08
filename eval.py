"""
smpl_skeleton.py — Authoritative SMPL 22-joint definitions for HumanML3D
-------------------------------------------------------------------------
Import this in eval.py, extract_biom.py, and any visualisation code.
Single source of truth — never define joint indices inline elsewhere.

Source: https://github.com/Meshcapade/wiki/blob/main/wiki/SMPL.md
"""

# ──────────────────────────────────────────────────────────────
# Joint names (official SMPL order, 22-joint HumanML3D subset)
# ──────────────────────────────────────────────────────────────
JOINT_NAMES = [
    "pelvis",         #  0  ← root, NOT world origin
    "left_hip",       #  1
    "right_hip",      #  2
    "spine1",         #  3
    "left_knee",      #  4
    "right_knee",     #  5
    "spine2",         #  6
    "left_ankle",     #  7
    "right_ankle",    #  8
    "spine3",         #  9
    "left_foot",      # 10
    "right_foot",     # 11
    "neck",           # 12
    "left_collar",    # 13
    "right_collar",   # 14
    "head",           # 15
    "left_shoulder",  # 16
    "right_shoulder", # 17
    "left_elbow",     # 18
    "right_elbow",    # 19
    "left_wrist",     # 20
    "right_wrist",    # 21
]

# ──────────────────────────────────────────────────────────────
# Kinematic tree: each entry is (parent_idx, child_idx)
#
# pelvis(0) -> left_hip(1)   -> left_knee(4)   -> left_ankle(7)  -> left_foot(10)
# pelvis(0) -> right_hip(2)  -> right_knee(5)  -> right_ankle(8) -> right_foot(11)
# pelvis(0) -> spine1(3)     -> spine2(6)      -> spine3(9)
#   spine3(9) -> neck(12)    -> head(15)
#   spine3(9) -> left_collar(13)  -> left_shoulder(16)  -> left_elbow(18)  -> left_wrist(20)
#   spine3(9) -> right_collar(14) -> right_shoulder(17) -> right_elbow(19) -> right_wrist(21)
# ──────────────────────────────────────────────────────────────
SMPL_BONES = [
    # left leg
    (0, 1), (1, 4), (4, 7), (7, 10),
    # right leg
    (0, 2), (2, 5), (5, 8), (8, 11),
    # spine chain
    (0, 3), (3, 6), (6, 9),
    # neck and head
    (9, 12), (12, 15),
    # left arm chain
    (9, 13), (13, 16), (16, 18), (18, 20),
    # right arm chain
    (9, 14), (14, 17), (17, 19), (19, 21),
]

# ──────────────────────────────────────────────────────────────
# Body-side classification
# ──────────────────────────────────────────────────────────────
LEFT_JOINTS  = {1, 4, 7, 10, 13, 16, 18, 20}
RIGHT_JOINTS = {2, 5, 8, 11, 14, 17, 19, 21}
MID_JOINTS   = {0, 3, 6, 9, 12, 15}

# Convenient grouped indices for biomechanical feature extraction
LEG_LEFT   = [1, 4, 7, 10]    # hip knee ankle foot
LEG_RIGHT  = [2, 5, 8, 11]
ARM_LEFT   = [13, 16, 18, 20]  # collar shoulder elbow wrist
ARM_RIGHT  = [14, 17, 19, 21]
SPINE      = [0, 3, 6, 9, 12, 15]  # pelvis spine1 spine2 spine3 neck head

# ──────────────────────────────────────────────────────────────
# HumanML3D coordinate system
#   joint_pos comes from new_joints/ or unpacked from new_joint_vecs/
#   shape: (T, 22, 3)  where dim-2 is [X, Y, Z]
#   X = lateral   (right is +X from subject's perspective? check below)
#   Y = vertical  (up is +Y)
#   Z = sagittal  (forward is -Z or +Z depending on convention)
#
# For matplotlib 3D plotting use:
#   ax.plot(xs=joint[:,0], ys=joint[:,2], zs=joint[:,1])
#   i.e. pass  X, Z, Y  so that the vertical axis (Y) becomes the plot Z-axis
# ──────────────────────────────────────────────────────────────
JOINT_COLOR = {
    "left" : "#4C9BE8",   # blue
    "right": "#E8654C",   # coral / red
    "mid"  : "#888888",   # grey
}

def get_joint_color(joint_idx: int) -> str:
    """Return a hex colour string for a joint index."""
    if joint_idx in LEFT_JOINTS:  return JOINT_COLOR["left"]
    if joint_idx in RIGHT_JOINTS: return JOINT_COLOR["right"]
    return JOINT_COLOR["mid"]


# ──────────────────────────────────────────────────────────────
# Sanity check
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("SMPL 22-joint definitions (HumanML3D)")
    print("=" * 45)
    for i, name in enumerate(JOINT_NAMES):
        side = ("L" if i in LEFT_JOINTS else
                "R" if i in RIGHT_JOINTS else "M")
        print(f"  {i:2d}  [{side}]  {name}")

    print(f"\nBones ({len(SMPL_BONES)} total):")
    for p, c in SMPL_BONES:
        print(f"  {JOINT_NAMES[p]:20s} -> {JOINT_NAMES[c]}")

    # verify no duplicate or reversed edges
    edge_set = set()
    for p, c in SMPL_BONES:
        assert (p, c) not in edge_set, f"duplicate edge ({p},{c})"
        assert (c, p) not in edge_set, f"reversed edge ({c},{p})"
        edge_set.add((p, c))
    print("\nall edges unique ✓")
    print(f"left joints  : {sorted(LEFT_JOINTS)}")
    print(f"right joints : {sorted(RIGHT_JOINTS)}")
    print(f"mid joints   : {sorted(MID_JOINTS)}")