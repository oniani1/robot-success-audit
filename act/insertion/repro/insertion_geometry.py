"""Peg-in-socket geometry from gym-aloha insertion qpos (peg free joint at qpos[16:23], socket at qpos[23:30]).

bimanual_viperx_insertion.xml: the socket is a 120 mm square tube along its local x, open at both ends, inner
clear width 36 mm (walls at +-18 mm); the pin (80 x 20 x 20 mm) is centred in it, so its end faces sit 20 mm
inside each mouth. The peg is 120 x 20 x 20 mm.

depth (primary)   = how far the deepest corner of a peg end face that lies inside the tube cross-section has
                    passed the mouth plane: 0 at the mouth, 20 mm at the pin face (it cannot exceed ~20 mm).
                    Tilt-invariant, so a tilted peg whose corner rests on the pin counts as fully in.
centre_depth      = the same for the centre of that end face; for a peg tilted by t it is at most
                    20 - 10 sin(t) mm, so it understates tilted insertions (sensitivity check only).
Both are -inf when no part of either end face is inside the tube cross-section.
"""
import numpy as np

HALF_TUBE, HALF_PEG, HALF_W, INNER = 0.06, 0.06, 0.01, 0.018


def quat_to_mat(q):
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def _depth_of(points, s, Rs):
    loc = np.einsum('tji,tj->ti', Rs, points - s)          # Rs^T (p - s)
    inside = (np.abs(loc[:, 1]) < INNER) & (np.abs(loc[:, 2]) < INNER)
    return np.where(inside, HALF_TUBE - np.abs(loc[:, 0]), -np.inf), loc


def geometry(qpos, with_centre=False):
    """qpos: (T, 30). Returns depth (m, deepest corner), axis misalignment (deg), lateral offset of the deeper
    end-face centre from the tube axis (m), peg centre z (m), socket centre z (m) [, centre_depth (m)]."""
    p, qp, s, qs = qpos[:, 16:19], qpos[:, 19:23], qpos[:, 23:26], qpos[:, 26:30]
    Rp, Rs = quat_to_mat(qp), quat_to_mat(qs)
    u, v, w = Rp[:, :, 0], Rp[:, :, 1], Rp[:, :, 2]
    depth = np.full(len(p), -np.inf)
    centre = np.full(len(p), -np.inf)
    lateral = np.full(len(p), np.nan)
    for sign in (1, -1):
        end = p + sign * HALF_PEG * u
        dc, loc = _depth_of(end, s, Rs)
        better = dc > centre
        centre = np.where(better, dc, centre)
        lateral = np.where(better, np.hypot(loc[:, 1], loc[:, 2]), lateral)
        for a in (1, -1):
            for b in (1, -1):
                dk, _ = _depth_of(end + a * HALF_W * v + b * HALF_W * w, s, Rs)
                depth = np.maximum(depth, dk)
    cosang = np.abs(np.einsum('ti,ti->t', u, Rs[:, :, 0])).clip(0, 1)
    out = (depth, np.degrees(np.arccos(cosang)), lateral, p[:, 2], s[:, 2])
    return out + (centre,) if with_centre else out
