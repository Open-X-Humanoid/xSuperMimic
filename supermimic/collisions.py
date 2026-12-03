"""Tiangong3 zero-density visual hulls for robot self-contact only."""
from functools import lru_cache
import os

import mujoco
import newton
import numpy as np
import warp as wp

from .robot import MJCF_PATH

EXPANDED_TCP_LINKS = ("left_tcp_link", "right_tcp_link")
EXPANDED_WRIST_LINKS = ("wrist_pitch_l_link", "wrist_pitch_r_link", "wrist_roll_l_link", "wrist_roll_r_link")
EXPANDED_EXCLUDED_LINKS = frozenset((
    "waist_yaw_link",
    "imu_waist_link",
    "camera_body_front_link",
    "imu_head_link",
    "radar_head_link",
    "head_yaw_link",
    "head_pitch_link",
    "camera_head_link",
))
EXPANDED_SCALE = 1.5


@lru_cache(maxsize=1)
def body_hull_meshes():
    """Compile every visual mesh in link coordinates, without changing CAD inertia."""
    model = mujoco.MjModel.from_xml_path(MJCF_PATH)
    meshes = {}
    for body in range(1, model.nbody):
        geoms = [int(g) for g in np.flatnonzero(model.geom_bodyid == body)
                 if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
                 and model.geom_contype[g] == model.geom_conaffinity[g] == 0]
        if not geoms:
            continue
        vertices, indices, offset = [], [], 0
        for g in geoms:
            mesh = model.geom_dataid[g]
            start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            rot = np.empty(9)
            mujoco.mju_quat2Mat(rot, model.geom_quat[g])
            vertices.append(model.mesh_vert[start:start + count] @ rot.reshape(3, 3).T + model.geom_pos[g])
            start, count = model.mesh_faceadr[mesh], model.mesh_facenum[mesh]
            indices.append(model.mesh_face[start:start + count].flatten() + offset)
            offset += len(vertices[-1])
        meshes[model.body(body).name] = newton.Mesh(
            vertices=np.concatenate(vertices), indices=np.concatenate(indices), compute_inertia=False)
    return meshes


def _expanded_hand_hull_enabled() -> bool:
    return os.environ.get("SUPERMIMIC_TIANGONG3_EXPANDED_HAND_HULL", "").strip().lower() in ("1", "true", "yes", "on")


def _tcp_bounding_sphere(mesh: newton.Mesh, scale: float = EXPANDED_SCALE) -> tuple[tuple[float, float, float], float]:
    import trimesh
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.indices, dtype=np.int64).reshape(-1, 3)
    bs = trimesh.Trimesh(vertices=verts, faces=faces, process=False).bounding_sphere
    center = tuple(float(x) for x in bs.primitive.center)
    return center, float(bs.primitive.radius) * scale


def _scaled_mesh(mesh: newton.Mesh, scale: float = EXPANDED_SCALE) -> newton.Mesh:
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    center = verts.mean(axis=0, keepdims=True)
    scaled = (verts - center) * scale + center
    return newton.Mesh(vertices=scaled, indices=mesh.indices, compute_inertia=False)


def add_body_self_hulls(builder):
    meshes = body_hull_meshes()
    expanded = _expanded_hand_hull_enabled()
    cfg = newton.ModelBuilder.ShapeConfig(density=0.0, is_visible=False, has_particle_collision=False)
    for body, label in enumerate(builder.body_label):
        name = label.rsplit("/", 1)[-1]
        if name not in meshes:
            continue
        if expanded and name in EXPANDED_EXCLUDED_LINKS:
            continue
        suffix = "ankle_self_hull" if name in ("ankle_roll_l_link", "ankle_roll_r_link") else "body_self_hull"
        if expanded and name in EXPANDED_TCP_LINKS:
            center, radius = _tcp_bounding_sphere(meshes[name], scale=EXPANDED_SCALE)
            builder.add_shape_sphere(
                body=body, xform=wp.transform(center, wp.quat_identity()), radius=radius,
                label=label + "/" + suffix, cfg=cfg,
            )
        elif expanded and name in EXPANDED_WRIST_LINKS:
            builder.add_shape_convex_hull(
                body=body, mesh=_scaled_mesh(meshes[name], scale=EXPANDED_SCALE),
                label=label + "/" + suffix, cfg=cfg,
            )
        else:
            builder.add_shape_convex_hull(
                body=body, mesh=meshes[name], label=label + "/" + suffix, cfg=cfg,
            )


def filter_ankle_hulls_from_ground(builder, world_index, position, orientation):
    """Exclude all static/world shapes after source builders have been merged."""
    start = getattr(builder, "_ankle_filter_scan_end", 0)
    ground = getattr(builder, "_ankle_ground_shapes", [])
    hulls = []
    for i in range(start, builder.shape_count):
        body = builder.shape_body[i]
        if body < 0 or builder.body_mass[body] == 0:
            ground.append(i)
        if builder.shape_label[i].endswith(("/ankle_self_hull", "/body_self_hull")):
            hulls.append(i)
    builder._ankle_filter_scan_end = builder.shape_count
    builder._ankle_ground_shapes = ground
    for h in hulls:
        builder.shape_collision_filter_pairs.extend((min(h, g), max(h, g)) for g in ground)
