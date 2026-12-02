"""CPU rasterization for the official DECA demo and the orthographic mesh viewer."""
import math

import numpy as np
from numba import njit


@njit(cache=True)
def fill_triangles(triangles, depth, triangle_id, weights, reciprocal_depth):
    height, width = depth.shape
    for face, triangle in enumerate(triangles):
        ax, ay, az = triangle[0]
        bx, by, bz = triangle[1]
        cx, cy, cz = triangle[2]
        determinant = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(determinant) < 1e-8:
            continue
        x_min = max(0, math.ceil(min(ax, bx, cx)))
        x_max = min(width - 1, math.floor(max(ax, bx, cx)))
        y_min = max(0, math.ceil(min(ay, by, cy)))
        y_max = min(height - 1, math.floor(max(ay, by, cy)))
        if min(az, bz, cz) <= 0 and reciprocal_depth:
            continue
        for y in range(y_min, y_max + 1):
            for x in range(x_min, x_max + 1):
                a = ((by - cy) * (x - cx) + (cx - bx) * (y - cy)) / determinant
                b = ((cy - ay) * (x - cx) + (ax - cx) * (y - cy)) / determinant
                c = 1.0 - a - b
                if min(a, b, c) < -1e-7:
                    continue
                z = 1.0 / (a / az + b / bz + c / cz) if reciprocal_depth else a * az + b * bz + c * cz
                if z < depth[y, x]:
                    depth[y, x] = z
                    triangle_id[y, x] = face
                    weights[y, x, 0] = a
                    weights[y, x, 1] = b
                    weights[y, x, 2] = c


def configure_standard_renderer(kind):
    from decalib.utils import renderer, util

    if kind != "standard":
        raise ValueError(f"Expected DECA's standard renderer, got {kind}")
    renderer.load_obj = util.load_obj
    renderer.standard_rasterize = rasterize_for_deca


def rasterize_for_deca(faces, depth, triangle_id, weights, height, width):
    if faces.device.type != "cpu" or faces.shape[0] != 1:
        raise ValueError("This runner uses one image at a time on CPU.")
    fill_triangles(faces[0].detach().numpy(), depth[0].numpy(), triangle_id[0].numpy(),
                   weights[0].numpy(), True)


def orthographic_view(vertices, faces, yaw, centre, scale, size=800):
    """Render the exported triangles with smooth shading, at a fixed scale."""
    angle = np.deg2rad(yaw)
    rotation = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0],
                         [-np.sin(angle), 0, np.cos(angle)]])
    canonical = vertices - centre
    normals = np.zeros_like(vertices)
    tris = canonical[faces]
    face_normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    for corner in range(3):
        np.add.at(normals, faces[:, corner], face_normals)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    nose_region = canonical[:, 2] >= np.quantile(canonical[:, 2], 0.9)
    if np.median(normals[nose_region, 2]) < 0:
        normals *= -1
    view = canonical @ rotation.T
    normal_view = normals @ rotation.T
    light = np.array([-0.40, 0.60, 0.70])
    light /= np.linalg.norm(light)
    intensity = np.clip(0.39 + 0.59 * np.maximum(normal_view @ light, 0)
                        + 0.05 * np.maximum(normal_view[:, 2], 0), 0, 1)
    screen = np.column_stack((size / 2 + scale * view[:, 0],
                              size / 2 - scale * view[:, 1], -view[:, 2])).astype(np.float32)
    depth = np.full((size, size), np.inf, np.float32)
    ids = np.full((size, size), -1, np.int32)
    bary = np.zeros((size, size, 3), np.float32)
    fill_triangles(screen[faces], depth, ids, bary, False)
    visible = ids >= 0
    if np.count_nonzero(visible) < 1000:
        raise ValueError("Insufficient visible triangles in the viewer.")
    shade = (intensity[faces[ids[visible]]] * bary[visible]).sum(axis=1)
    rgb = np.full((size, size, 3), [242, 244, 246], np.uint8)
    rgb[visible] = np.clip(shade[:, None] * [226, 218, 210], 0, 255).astype(np.uint8)
    return rgb
