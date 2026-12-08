# -*- coding: utf-8 -*-
"""对应 MATLAB `show_goal_workspace_volume.m`。"""
from __future__ import absolute_import, division, print_function

import numpy as np

from .common import make_poly3d_legend_safe, placement_to_matrix


def _points_inside_environment(points_world, obstacle, inflation):
    points_world = np.asarray(points_world, dtype=float).reshape(-1, 3)
    inside = np.zeros(points_world.shape[0], dtype=bool)
    if not bool(getattr(obstacle, "checkEnvironment", True)):
        return inside
    for environment_object in list(getattr(obstacle, "env", [])):
        object_type = str(getattr(environment_object, "type", "box"))
        if object_type not in ("box", "forbidden_box"):
            continue
        transform = np.asarray(environment_object.TWorldObject, dtype=float).reshape(4, 4)
        inverse = np.linalg.inv(transform)
        homogeneous = np.column_stack((points_world, np.ones(points_world.shape[0])))
        local = np.dot(inverse, homogeneous.T).T[:, :3]
        half_size = 0.5 * np.asarray(environment_object.planningSize, dtype=float).reshape(3) + float(inflation)
        inside |= np.all(np.abs(local) <= half_size, axis=1)
    return inside


def _rgba_tuple(rgb, alpha):
    color = np.asarray(rgb, dtype=float).reshape(-1)
    if color.size == 3:
        color = np.concatenate((color, [float(alpha)]))
    elif color.size >= 4:
        color = color[:4].copy()
        color[3] = float(alpha)
    else:
        raise ValueError("color must contain 3 or 4 values")
    return tuple(float(v) for v in color)


def _safe_plot_surface(ax, x, y, z, face_rgb, face_alpha, edge_rgb, line_width, label=None):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)
    if x.shape != y.shape or x.shape != z.shape:
        return None
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 2:
        return None
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y)) and np.all(np.isfinite(z))):
        return None
    # Matplotlib 3D on ROS Noetic can crash when an artist has an empty
    # internal _facecolor3d array.  Supplying an explicit RGBA facecolor grid
    # avoids that path and also works when the surface is very transparent.
    face_rgba = _rgba_tuple(face_rgb, face_alpha)
    facecolors = np.empty(x.shape + (4,), dtype=float)
    facecolors[...] = face_rgba
    surface = ax.plot_surface(
        x, y, z,
        facecolors=facecolors,
        edgecolor=edge_rgb,
        linewidth=float(line_width),
        shade=False,
        antialiased=True,
    )
    if label:
        try:
            surface.set_label(str(label))
        except Exception:
            pass
    make_poly3d_legend_safe(surface)
    return surface


def _safe_scatter3(ax, points, size, rgb, alpha):
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    if points.shape[0] == 0:
        return None
    points = points[np.all(np.isfinite(points), axis=1)]
    if points.shape[0] == 0:
        return None
    return ax.scatter(
        points[:, 0], points[:, 1], points[:, 2],
        s=size, color=rgb, alpha=float(alpha), depthshade=False,
    )


def show_goal_workspace_volume(ax, cfg, obstacle):
    q_home = np.asarray(cfg.qHome, dtype=float).reshape(-1)
    center_placement = cfg.robot.world_frame_placement(
        q_home, str(cfg.manufacturer.workspaceCenterBody)
    )
    center_world = np.asarray(center_placement.translation, dtype=float).reshape(3)

    if hasattr(cfg.frames, "TWorldBase"):
        rotation_world_workspace = np.asarray(cfg.frames.TWorldBase, dtype=float).reshape(4, 4)[:3, :3]
    else:
        rotation_world_workspace = placement_to_matrix(cfg.frames.worldMBase)[:3, :3]

    outer_radius = float(cfg.manufacturer.maximumReach)
    inner_radius = float(cfg.manufacturer.workspaceInnerCylinderRadius)

    radial = np.linspace(0.08, outer_radius, 15)
    polar = np.linspace(0.0, np.pi, 20)
    azimuth = np.linspace(-np.pi, np.pi, 40)
    radius_grid, polar_grid, azimuth_grid = np.meshgrid(radial, polar, azimuth, indexing="ij")
    x = radius_grid * np.sin(polar_grid) * np.cos(azimuth_grid)
    y = radius_grid * np.sin(polar_grid) * np.sin(azimuth_grid)
    z = radius_grid * np.cos(polar_grid)
    points_workspace = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    points_workspace = points_workspace[
        np.linalg.norm(points_workspace[:, :2], axis=1) >= inner_radius
    ]
    points_world = np.dot(rotation_world_workspace, points_workspace.T).T + center_world
    inflation = float(getattr(cfg.toolCollision, "radius", 0.0))
    points_world = points_world[
        ~_points_inside_environment(points_world, obstacle, inflation)
    ]

    # 外球壳。
    u = np.linspace(0.0, 2.0 * np.pi, 65)
    v = np.linspace(0.0, np.pi, 33)
    sphere_local = np.stack(
        np.meshgrid(u, v, indexing="xy"), axis=-1
    )
    longitude = sphere_local[..., 0]
    latitude = sphere_local[..., 1]
    sphere_points = outer_radius * np.column_stack((
        (np.cos(longitude) * np.sin(latitude)).ravel(),
        (np.sin(longitude) * np.sin(latitude)).ravel(),
        np.cos(latitude).ravel(),
    ))
    sphere_world = np.dot(rotation_world_workspace, sphere_points.T).T + center_world
    sx = sphere_world[:, 0].reshape(longitude.shape)
    sy = sphere_world[:, 1].reshape(longitude.shape)
    sz = sphere_world[:, 2].reshape(longitude.shape)
    outer_shell = _safe_plot_surface(
        ax, sx, sy, sz,
        face_rgb=(0.10, 0.55, 1.00),
        face_alpha=0.075,
        edge_rgb=(0.10, 0.45, 0.90),
        line_width=0.15,
        label="manufacturer outer workspace sphere",
    )
    cloud = _safe_scatter3(
        ax, points_world,
        size=7,
        rgb=(0.10, 0.55, 1.00),
        alpha=0.055,
    )
    if cloud is not None:
        try:
            cloud.set_label("workspace samples")
        except Exception:
            pass

    # 内部排除圆柱，其高度为圆柱与外球的交线高度。
    cylinder_half_height = np.sqrt(max(0.0, outer_radius ** 2 - inner_radius ** 2))
    theta = np.linspace(0.0, 2.0 * np.pi, 65)
    height = np.linspace(-cylinder_half_height, cylinder_half_height, 2)
    theta_grid, height_grid = np.meshgrid(theta, height)
    cylinder_local = np.column_stack((
        (inner_radius * np.cos(theta_grid)).ravel(),
        (inner_radius * np.sin(theta_grid)).ravel(),
        height_grid.ravel(),
    ))
    cylinder_world = np.dot(rotation_world_workspace, cylinder_local.T).T + center_world
    cx = cylinder_world[:, 0].reshape(theta_grid.shape)
    cy = cylinder_world[:, 1].reshape(theta_grid.shape)
    cz = cylinder_world[:, 2].reshape(theta_grid.shape)
    cylinder_surface = _safe_plot_surface(
        ax, cx, cy, cz,
        face_rgb=(1.00, 0.78, 0.05),
        face_alpha=0.28,
        edge_rgb=(0.85, 0.55, 0.00),
        line_width=0.4,
        label="excluded inner cylinder",
    )

    return {
        "outerShell": outer_shell,
        "pointCloud": cloud,
        "excludedCylinder": cylinder_surface,
        "centerWorld": center_world,
        "outerRadius": outer_radius,
        "innerRadius": inner_radius,
    }
