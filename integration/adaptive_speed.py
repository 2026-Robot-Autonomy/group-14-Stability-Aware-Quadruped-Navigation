"""Map-based forward speed scheduling along the planned path."""
import numpy as np


def reference_speed(terrain, tracker, position, yaw, maximum=0.55):
    # Preview the planned path, including a narrow footprint corridor.
    s0 = max(tracker.s_prog, tracker._project(np.asarray(position)))
    offsets = np.arange(-0.25, 0.61, 0.05)
    s = np.clip(s0 + offsets, 0.0, tracker.total)
    p = tracker._at(s)
    tangent = tracker._at(s + 0.15) - tracker._at(s - 0.15)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    samples = p[:, None, :] + normal[:, None, :] * np.array([-0.20, 0., 0.20])[None, :, None]
    x, y = samples[..., 0], samples[..., 1]
    rough = terrain.map_at("rough", x, y).max(axis=1)
    edge = terrain.map_at("edge", x, y).max(axis=1)
    slope = terrain.map_at("slope", x, y).max(axis=1)
    clearance = terrain.map_at("dist", p[:, 0], p[:, 1])
    mu = np.array([min(terrain.friction_at(float(a), float(b)) for a,b in row) for row in samples])
    limits = np.full(len(s), maximum)
    limits = np.minimum(limits, np.where((rough > 0.004) | (slope > 0.12), 0.48, maximum))
    limits = np.minimum(limits, np.where((rough > 0.010) | (edge > 0.020), 0.43, maximum))
    limits = np.minimum(limits, np.where(edge > 0.035, 0.38, maximum))
    limits = np.minimum(limits, np.where(mu < 0.7, 0.43, maximum))
    limits = np.minimum(limits, np.interp(clearance, [0.4, 0.8, 1.3], [0.35, 0.48, maximum]))
    # Compare path headings across a 0.4 m window.
    a = tracker._at(s) - tracker._at(s - 0.20)
    b = tracker._at(s + 0.20) - tracker._at(s)
    valid = (np.linalg.norm(a, axis=1) > 1e-6) & (np.linalg.norm(b, axis=1) > 1e-6)
    turn = np.abs(np.arctan2(a[:,0]*b[:,1]-a[:,1]*b[:,0], (a*b).sum(axis=1)))
    limits = np.minimum(limits, np.where(valid, np.interp(turn, [0., 0.25, 0.65], [maximum, 0.48, 0.35]), maximum))
    # Braking envelope: slow down before the upcoming restricted segment.
    braking = np.sqrt(limits**2 + 2 * 0.35 * np.maximum(offsets - 0.20, 0.0))
    direction = tracker._at(np.array([s0 + 0.30]))[0] - tracker._at(np.array([s0]))[0]
    heading = abs((np.arctan2(direction[1], direction[0]) - yaw + np.pi) % (2*np.pi) - np.pi)
    heading_limit = np.interp(heading, [0., 0.25, 0.9], [maximum, 0.50, 0.35])
    return float(min(maximum, braking.min(), heading_limit))
