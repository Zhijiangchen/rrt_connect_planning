# -*- coding: utf-8 -*-
"""可视化子包共享工具。

这里仅放绘图基础设施，不放某个 MATLAB 主函数的业务逻辑。
Matplotlib、Pinocchio、trimesh 均延迟导入，避免没有图形环境时影响规划节点。
"""
from __future__ import absolute_import, division, print_function

import math
import os

import numpy as np


_MATPLOTLIB_BACKEND_CONFIGURED = False
_MATPLOTLIB_BACKEND_REPORT = None


def _display_connectable(display_name):
    """Return (ok, reason) without importing matplotlib.pyplot.

    In Docker the DISPLAY variable can be present while X11 rejects the
    container because xhost/Xauthority is not configured.  Matplotlib only
    discovers that at plt.figure(), so we probe Tk once and fall back to Agg
    before pyplot is imported.
    """
    if not display_name:
        return False, "DISPLAY is empty"
    try:
        # Tk is the default backend in the ROS Noetic desktop image used by
        # this project.  This probe catches the exact TclError shown by the
        # user: couldn't connect to display ':0'.
        try:
            import tkinter as tk  # Python 3
        except ImportError:
            import Tkinter as tk  # Python 2
        root = tk.Tk()
        root.withdraw()
        root.update_idletasks()
        root.destroy()
        return True, "display_ready"
    except Exception as exc:
        return False, str(exc)




def _matplotlib_use(matplotlib_module, backend_name):
    try:
        matplotlib_module.use(backend_name, force=True)
    except TypeError:
        matplotlib_module.use(backend_name)


def configure_matplotlib_backend(show_window=True, prefer_backend="TkAgg"):
    """Select a safe Matplotlib backend before pyplot is imported.

    Returns a small report dictionary:
      interactive_requested: user asked for a GUI window
      interactive_available: GUI backend can connect to X11
      backend: selected/requested backend
      reason: diagnostic reason for fallback

    The function is idempotent.  If an environment already forced MPLBACKEND,
    it is respected.
    """
    global _MATPLOTLIB_BACKEND_CONFIGURED, _MATPLOTLIB_BACKEND_REPORT
    if _MATPLOTLIB_BACKEND_CONFIGURED and _MATPLOTLIB_BACKEND_REPORT is not None:
        return dict(_MATPLOTLIB_BACKEND_REPORT)

    report = {
        "interactive_requested": bool(show_window),
        "interactive_available": False,
        "backend": "",
        "reason": "",
    }
    try:
        import matplotlib
    except ImportError as exc:
        raise ImportError("Visualization requires matplotlib: {}".format(exc))

    forced_backend = os.environ.get("MPLBACKEND", "").strip()
    if forced_backend:
        report["backend"] = forced_backend
        report["interactive_available"] = forced_backend.lower() not in ("agg", "pdf", "svg", "ps", "cairo")
        report["reason"] = "MPLBACKEND environment variable is set"
        _MATPLOTLIB_BACKEND_CONFIGURED = True
        _MATPLOTLIB_BACKEND_REPORT = dict(report)
        return dict(report)

    if not bool(show_window):
        _matplotlib_use(matplotlib, "Agg")
        report["backend"] = "Agg"
        report["reason"] = "show_window is false"
        _MATPLOTLIB_BACKEND_CONFIGURED = True
        _MATPLOTLIB_BACKEND_REPORT = dict(report)
        return dict(report)

    ok, reason = _display_connectable(os.environ.get("DISPLAY", ""))
    if ok:
        try:
            _matplotlib_use(matplotlib, prefer_backend)
            report["backend"] = prefer_backend
            report["interactive_available"] = True
            report["reason"] = "display_ready"
        except Exception as exc:
            _matplotlib_use(matplotlib, "Agg")
            report["backend"] = "Agg"
            report["reason"] = "failed to activate {}: {}".format(prefer_backend, exc)
    else:
        _matplotlib_use(matplotlib, "Agg")
        report["backend"] = "Agg"
        report["reason"] = reason

    _MATPLOTLIB_BACKEND_CONFIGURED = True
    _MATPLOTLIB_BACKEND_REPORT = dict(report)
    return dict(report)


def require_matplotlib():
    # Safe default for library calls that did not explicitly configure the
    # backend first.  If DISPLAY is usable this will keep GUI behavior;
    # otherwise it will silently choose Agg instead of crashing at plt.figure().
    configure_matplotlib_backend(show_window=bool(os.environ.get("DISPLAY", "")))
    try:
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    except ImportError as exc:
        raise ImportError(
            "Visualization requires matplotlib: {}".format(exc)
        )
    return plt, Poly3DCollection



def _poly3d_collection_class():
    try:
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        return Poly3DCollection
    except Exception:
        return None


def is_poly3d_collection(artist):
    """Return true for Matplotlib 3D polygon/surface artists.

    ROS Noetic ships an older Matplotlib where Poly3DCollection is fragile
    when used directly as a legend handle.  In particular, legend() may call
    get_edgecolor() before art3d has created _edgecolors2d, causing:
        AttributeError: 'Poly3DCollection' object has no attribute '_edgecolors2d'
    Keep those artists out of automatic legends.
    """
    cls = _poly3d_collection_class()
    if cls is not None and isinstance(artist, cls):
        return True
    return artist.__class__.__name__ == "Poly3DCollection"


def make_poly3d_legend_safe(collection):
    """Best-effort compatibility shim for old Matplotlib 3D collections.

    The preferred fix is still to exclude Poly3DCollection from legends, but
    setting these legacy private aliases prevents crashes if third-party code
    accidentally passes a 3D polygon collection to legend().
    """
    if not is_poly3d_collection(collection):
        return collection
    try:
        face = getattr(collection, "_facecolors3d")
    except Exception:
        try:
            face = getattr(collection, "_facecolor3d")
        except Exception:
            try:
                face = getattr(collection, "_facecolors")
            except Exception:
                face = np.asarray([[0.0, 0.0, 0.0, 0.0]])
    try:
        edge = getattr(collection, "_edgecolors3d")
    except Exception:
        try:
            edge = getattr(collection, "_edgecolor3d")
        except Exception:
            try:
                edge = getattr(collection, "_edgecolors")
            except Exception:
                edge = np.asarray([[0.0, 0.0, 0.0, 0.0]])
    try:
        collection._facecolors2d = face
        collection._edgecolors2d = edge
    except Exception:
        pass
    return collection


def set_no_legend(artist):
    try:
        artist.set_label("_nolegend_")
    except Exception:
        pass
    return artist


def _first_rgba_from_artist(artist, fallback=(0.55, 0.55, 0.55, 0.35)):
    """Return a safe RGBA color without calling fragile 3D color accessors."""
    candidates = []
    for name in (
            "_facecolors2d", "_facecolors3d", "_facecolor3d",
            "_facecolors", "_facecolor"):
        try:
            candidates.append(getattr(artist, name))
        except Exception:
            pass
    for value in candidates:
        try:
            array = np.asarray(value, dtype=float)
        except Exception:
            continue
        if array.size == 0:
            continue
        array = array.reshape(-1, array.shape[-1] if array.ndim > 1 else array.size)
        if array.shape[1] >= 4:
            rgba = array[0, :4].copy()
        elif array.shape[1] == 3:
            rgba = np.concatenate((array[0, :3], [float(fallback[3])]))
        else:
            continue
        if np.all(np.isfinite(rgba)):
            return tuple(float(v) for v in rgba)
    return tuple(float(v) for v in fallback)


def _first_edge_rgba_from_artist(artist, fallback=(0.20, 0.20, 0.20, 0.75)):
    candidates = []
    for name in (
            "_edgecolors2d", "_edgecolors3d", "_edgecolor3d",
            "_edgecolors", "_edgecolor"):
        try:
            candidates.append(getattr(artist, name))
        except Exception:
            pass
    for value in candidates:
        try:
            array = np.asarray(value, dtype=float)
        except Exception:
            continue
        if array.size == 0:
            continue
        array = array.reshape(-1, array.shape[-1] if array.ndim > 1 else array.size)
        if array.shape[1] >= 4:
            rgba = array[0, :4].copy()
        elif array.shape[1] == 3:
            rgba = np.concatenate((array[0, :3], [float(fallback[3])]))
        else:
            continue
        if np.all(np.isfinite(rgba)):
            return tuple(float(v) for v in rgba)
    return tuple(float(v) for v in fallback)


def _proxy_for_poly3d_artist(artist, label):
    """Create a 2D legend proxy for a visible 3D surface/mesh artist.

    The original Poly3DCollection remains in the axes, so the robot mesh,
    transparent obstacles, workspace shell, excluded cylinder and harvest box
    are still drawn.  Only the legend handle is replaced by a 2D Patch because
    ROS Noetic Matplotlib may crash when Poly3DCollection is used directly in
    legend().
    """
    try:
        from matplotlib.patches import Patch
    except Exception:
        return None
    make_poly3d_legend_safe(artist)
    face = _first_rgba_from_artist(artist)
    edge = _first_edge_rgba_from_artist(artist)
    return Patch(facecolor=face, edgecolor=edge, label=label)


def safe_3d_legend(ax, loc="best", **kwargs):
    """Create a Matplotlib 3D legend without hiding any 3D object.

    Important distinction:
        - 3D artists stay visible in the axes.
        - Poly3DCollection handles are replaced only inside the legend by
          ordinary 2D proxy patches.

    This avoids the ROS Noetic/Matplotlib error:
        AttributeError: 'Poly3DCollection' object has no attribute '_edgecolors2d'
    while still documenting robot meshes, transparent boxes, shells, cylinders
    and harvest regions in the legend.
    """
    handles, labels = ax.get_legend_handles_labels()
    safe_handles = []
    safe_labels = []
    seen = set()
    for handle, label in zip(handles, labels):
        if label is None:
            continue
        label = str(label)
        if not label or label.startswith("_"):
            continue
        key = label
        if key in seen:
            continue
        seen.add(key)

        if is_poly3d_collection(handle):
            proxy = _proxy_for_poly3d_artist(handle, label)
            if proxy is None:
                continue
            safe_handles.append(proxy)
            safe_labels.append(label)
            continue

        safe_handles.append(handle)
        safe_labels.append(label)
    if not safe_handles:
        return None
    return ax.legend(safe_handles, safe_labels, loc=loc, **kwargs)

def as_vector(value, name, length=None):
    array = np.asarray(value, dtype=float).reshape(-1)
    if length is not None and array.size != int(length):
        raise ValueError(
            "{} must contain {} values; got {}.".format(
                name, int(length), array.size
            )
        )
    if not np.all(np.isfinite(array)):
        raise ValueError("{} contains NaN or Inf.".format(name))
    return array


def rotation_matrix_from_rpy(rpy):
    roll, pitch, yaw = as_vector(rpy, "rpy", 3)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.asarray([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=float)
    ry = np.asarray([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=float)
    rz = np.asarray([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=float)
    return np.dot(np.dot(rz, ry), rx)


def pose_matrix_from_xyz_rpy(xyz, rpy):
    matrix = np.eye(4, dtype=float)
    matrix[:3, :3] = rotation_matrix_from_rpy(rpy)
    matrix[:3, 3] = as_vector(xyz, "xyz", 3)
    return matrix


def placement_to_matrix(placement):
    if isinstance(placement, np.ndarray):
        matrix = np.asarray(placement, dtype=float)
        if matrix.shape != (4, 4):
            raise ValueError("Placement matrix must be 4x4.")
        return matrix.copy()
    if hasattr(placement, "homogeneous"):
        matrix = np.asarray(placement.homogeneous, dtype=float)
        return matrix.reshape(4, 4).copy()
    if hasattr(placement, "rotation") and hasattr(placement, "translation"):
        matrix = np.eye(4, dtype=float)
        matrix[:3, :3] = np.asarray(placement.rotation, dtype=float).reshape(3, 3)
        matrix[:3, 3] = np.asarray(placement.translation, dtype=float).reshape(3)
        return matrix
    raise TypeError("Unsupported placement type: {}".format(type(placement)))


def transform_points(transform, points):
    transform = placement_to_matrix(transform)
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    homogeneous = np.column_stack((points, np.ones(points.shape[0])))
    return np.dot(transform, homogeneous.T).T[:, :3]


def box_vertices(size_vector, transform):
    size_vector = as_vector(size_vector, "size", 3)
    if np.any(size_vector <= 0.0):
        raise ValueError("Box size values must be positive.")
    half = 0.5 * size_vector
    local = np.asarray([
        [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
    ], dtype=float) * half
    return transform_points(transform, local)


BOX_FACES = np.asarray([
    [0, 1, 2, 3], [4, 7, 6, 5], [0, 4, 5, 1],
    [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0],
], dtype=int)


def draw_box(ax, size_vector, transform, face_color=(0.6, 0.6, 0.6),
             face_alpha=0.35, edge_color=None, edge_alpha=0.9,
             line_width=1.0, label=None):
    _, Poly3DCollection = require_matplotlib()
    vertices = box_vertices(size_vector, transform)
    polygons = [vertices[indices] for indices in BOX_FACES]
    if edge_color is None:
        edge_color = tuple(max(0.0, 0.65 * c) for c in face_color)
    collection = Poly3DCollection(
        polygons,
        facecolors=[face_color],
        edgecolors=[edge_color],
        linewidths=line_width,
        alpha=face_alpha,
        label=label,
    )
    make_poly3d_legend_safe(collection)
    try:
        collection.set_edgecolor(edge_color)
        collection.set_alpha(face_alpha)
    except Exception:
        pass
    ax.add_collection3d(collection)
    return collection


def environment_object_fields(environment_object, metadata=None):
    name = str(getattr(environment_object, "name", "obstacle"))
    object_type = str(getattr(environment_object, "type", "box"))
    size_vector = getattr(environment_object, "planningSize", None)
    transform = getattr(environment_object, "TWorldObject", None)
    if metadata is not None:
        name = str(getattr(metadata, "name", name))
        object_type = str(getattr(metadata, "type", object_type))
        size_vector = getattr(metadata, "planningSize", size_vector)
        transform = getattr(metadata, "TWorldObject", transform)
    if size_vector is None or transform is None:
        raise ValueError("Environment object '{}' lacks planningSize/TWorldObject.".format(name))
    return name, object_type, np.asarray(size_vector, dtype=float), np.asarray(transform, dtype=float)


def draw_environment(ax, obstacle, show_names=True):
    handles = []
    environment = list(getattr(obstacle, "env", []))
    metadata = list(getattr(getattr(obstacle, "fixed", object()), "metadata", []))
    for index, item in enumerate(environment):
        meta = metadata[index] if index < len(metadata) else None
        name, object_type, size_vector, transform = environment_object_fields(item, meta)
        if object_type == "forbidden_box":
            face_color = (1.0, 0.10, 0.10)
            face_alpha = 0.22
            edge_color = (0.70, 0.0, 0.0)
        else:
            face_color = (0.58, 0.68, 0.78)
            face_alpha = 0.40
            edge_color = (0.22, 0.32, 0.42)
        handle = draw_box(
            ax, size_vector, transform,
            face_color=face_color,
            face_alpha=face_alpha,
            edge_color=edge_color,
            edge_alpha=0.9,
            line_width=1.2,
            label=name,
        )
        handles.append(handle)
        if show_names:
            center = transform[:3, 3]
            ax.text(
                center[0], center[1], center[2], "  " + name,
                fontsize=9, fontweight="bold",
                color=(0.15, 0.15, 0.25),
            )
    return handles


def calculate_tcp_positions(cfg, path, frame_name=None):
    path = np.asarray(path, dtype=float)
    if path.ndim == 1:
        path = path.reshape(1, -1)
    if path.ndim != 2 or path.shape[1] != int(cfg.nq):
        raise ValueError("path must have shape N x cfg.nq.")
    if frame_name is None:
        frame_name = cfg.eeName
    result = np.zeros((path.shape[0], 3), dtype=float)
    for index, q in enumerate(path):
        placement = cfg.robot.world_frame_placement(q, str(frame_name))
        result[index] = np.asarray(placement.translation, dtype=float).reshape(3)
    return result


def densify_joint_path(path, maximum_joint_step):
    path = np.asarray(path, dtype=float)
    if path.ndim != 2 or path.shape[0] < 1:
        raise ValueError("path must be a non-empty two-dimensional matrix.")
    maximum_joint_step = float(maximum_joint_step)
    if not np.isfinite(maximum_joint_step) or maximum_joint_step <= 0.0:
        raise ValueError("maximum_joint_step must be finite and positive.")
    dense = [path[0].copy()]
    for index in range(path.shape[0] - 1):
        q_from = path[index]
        q_to = path[index + 1]
        count = max(1, int(np.ceil(np.max(np.abs(q_to - q_from)) / maximum_joint_step)))
        for segment_index in range(1, count + 1):
            alpha = float(segment_index) / float(count)
            dense.append(q_from + alpha * (q_to - q_from))
    return np.asarray(dense, dtype=float)


def format_joint_angle_text(q):
    degrees = np.rad2deg(np.asarray(q, dtype=float).reshape(-1))
    values = ["q{} = {:7.2f}°".format(index + 1, value) for index, value in enumerate(degrees)]
    return "joint angle:   " + "   ".join(values)


def validate_plot_limits(plot_limits):
    plot_limits = np.asarray(plot_limits, dtype=float)
    if plot_limits.shape != (3, 2) or not np.all(np.isfinite(plot_limits)):
        raise ValueError("plotLimits must be a finite 3x2 matrix.")
    if np.any(plot_limits[:, 1] <= plot_limits[:, 0]):
        raise ValueError("Each plot limit maximum must exceed its minimum.")
    return plot_limits


def calculate_path_plot_limits(tcp_positions):
    tcp_positions = np.asarray(tcp_positions, dtype=float).reshape(-1, 3)
    minimum = np.min(tcp_positions, axis=0)
    maximum = np.max(tcp_positions, axis=0)
    span = maximum - minimum
    margin = max(0.12, 0.15 * float(np.max(span)))
    return np.asarray([
        [minimum[0] - margin, maximum[0] + margin],
        [minimum[1] - margin, maximum[1] + margin],
        [minimum[2] - margin, maximum[2] + margin],
    ], dtype=float)


def calculate_environment_plot_limits(obstacle, tcp_positions):
    tcp_positions = np.asarray(tcp_positions, dtype=float).reshape(-1, 3)
    minimum = np.min(tcp_positions, axis=0)
    maximum = np.max(tcp_positions, axis=0)
    environment = list(getattr(obstacle, "env", []))
    metadata = list(getattr(getattr(obstacle, "fixed", object()), "metadata", []))
    for index, item in enumerate(environment):
        meta = metadata[index] if index < len(metadata) else None
        _, _, size_vector, transform = environment_object_fields(item, meta)
        vertices = box_vertices(size_vector, transform)
        minimum = np.minimum(minimum, np.min(vertices, axis=0))
        maximum = np.maximum(maximum, np.max(vertices, axis=0))
    span = maximum - minimum
    margin = max(0.08, 0.08 * float(np.max(span)))
    return np.column_stack((minimum - margin, maximum + margin))


def calculate_workspace_plot_limits(cfg, tcp_positions):
    tcp_positions = np.asarray(tcp_positions, dtype=float).reshape(-1, 3)
    center_placement = cfg.robot.world_frame_placement(
        np.asarray(cfg.qHome, dtype=float),
        str(cfg.manufacturer.workspaceCenterBody),
    )
    center = np.asarray(center_placement.translation, dtype=float).reshape(3)
    flange = cfg.robot.world_frame_placement(np.asarray(cfg.qHome, dtype=float), str(cfg.flangeName))
    tcp = cfg.robot.world_frame_placement(np.asarray(cfg.qHome, dtype=float), str(cfg.eeName))
    flange_tcp_offset = np.linalg.norm(
        np.asarray(tcp.translation, dtype=float).reshape(3)
        - np.asarray(flange.translation, dtype=float).reshape(3)
    )
    radius = float(cfg.manufacturer.maximumReach) + float(flange_tcp_offset)
    minimum = np.min(np.vstack((tcp_positions, center - radius)), axis=0)
    maximum = np.max(np.vstack((tcp_positions, center + radius)), axis=0)
    return np.column_stack((minimum - 0.05, maximum + 0.05))




def calculate_full_scene_plot_limits(cfg, obstacle, tcp_positions=None, joint_path=None,
                                     include_workspace=True, include_environment=True,
                                     include_harvest_workspace=True,
                                     margin_ratio=0.10, minimum_margin=0.12):
    """Return fixed global scene limits for MATLAB-like GIF playback.

    The old GIF camera could collapse to a local TCP-path box when the path was
    short.  For planning/debugging we want a stable world view containing the
    full robot scene: TCP path, environment boxes, manufacturer workspace
    sphere, excluded inner cylinder, harvest region and representative robot
    frames.  This function only computes axis limits; it does not hide any
    artist.
    """
    points = []

    def _append_points(value):
        if value is None:
            return
        array = np.asarray(value, dtype=float)
        if array.size == 0:
            return
        array = array.reshape(-1, 3)
        array = array[np.all(np.isfinite(array), axis=1)]
        if array.shape[0] > 0:
            points.append(array)

    if tcp_positions is not None:
        _append_points(tcp_positions)

    if include_environment and obstacle is not None:
        environment = list(getattr(obstacle, "env", []))
        metadata = list(getattr(getattr(obstacle, "fixed", object()), "metadata", []))
        for index, item in enumerate(environment):
            meta = metadata[index] if index < len(metadata) else None
            try:
                _, _, size_vector, transform = environment_object_fields(item, meta)
                _append_points(box_vertices(size_vector, transform))
            except Exception:
                continue

    if include_workspace:
        try:
            center_placement = cfg.robot.world_frame_placement(
                np.asarray(cfg.qHome, dtype=float),
                str(cfg.manufacturer.workspaceCenterBody),
            )
            center = np.asarray(center_placement.translation, dtype=float).reshape(3)
            flange = cfg.robot.world_frame_placement(np.asarray(cfg.qHome, dtype=float), str(cfg.flangeName))
            tcp = cfg.robot.world_frame_placement(np.asarray(cfg.qHome, dtype=float), str(cfg.eeName))
            flange_tcp_offset = np.linalg.norm(
                np.asarray(tcp.translation, dtype=float).reshape(3)
                - np.asarray(flange.translation, dtype=float).reshape(3)
            )
            radius = float(cfg.manufacturer.maximumReach) + float(flange_tcp_offset)
            # Axis-aligned bounding cube of the visible outer workspace shell.
            _append_points(np.vstack((center - radius, center + radius)))
            # Also add the excluded cylinder radius/height extents so it cannot
            # be clipped when a custom/manufacturer model uses a small sphere.
            inner_radius = float(cfg.manufacturer.workspaceInnerCylinderRadius)
            cylinder_half_height = math.sqrt(max(0.0, float(cfg.manufacturer.maximumReach) ** 2 - inner_radius ** 2))
            _append_points(np.asarray([
                center + [ inner_radius, 0.0,  cylinder_half_height],
                center + [-inner_radius, 0.0, -cylinder_half_height],
                center + [0.0,  inner_radius,  cylinder_half_height],
                center + [0.0, -inner_radius, -cylinder_half_height],
            ], dtype=float))
        except Exception:
            pass

    if include_harvest_workspace:
        try:
            if hasattr(cfg, "environment") and hasattr(cfg.environment, "harvestRegion"):
                region = cfg.environment.harvestRegion
                if bool(getattr(region, "enabled", False)):
                    size_vector = np.asarray(region.size, dtype=float).reshape(3)
                    xyz = np.asarray(region.xyz, dtype=float).reshape(3)
                    rpy = np.asarray(region.rpy, dtype=float).reshape(3)
                    transform = pose_matrix_from_xyz_rpy(xyz, rpy)
                    _append_points(box_vertices(size_vector, transform))
        except Exception:
            pass

    # Representative robot poses.  This makes sure the whole arm is visible even
    # when the TCP moves only a few centimetres near the target.
    if joint_path is None:
        candidate_joint_path = []
    else:
        candidate_joint_path = np.asarray(joint_path, dtype=float)
        if candidate_joint_path.ndim == 1:
            candidate_joint_path = candidate_joint_path.reshape(1, -1)
    try:
        samples = []
        for q_candidate in (
                np.asarray(getattr(cfg, "qHome", []), dtype=float).reshape(-1),
                np.asarray(getattr(cfg, "qPlanningStart", []), dtype=float).reshape(-1)):
            if q_candidate.size == int(cfg.nq) and np.all(np.isfinite(q_candidate)):
                samples.append(q_candidate)
        if isinstance(candidate_joint_path, np.ndarray) and candidate_joint_path.size:
            if candidate_joint_path.ndim == 2 and candidate_joint_path.shape[1] == int(cfg.nq):
                # Use a few path samples, not every frame, to keep this cheap.
                sample_indices = np.linspace(0, candidate_joint_path.shape[0] - 1,
                                             min(8, candidate_joint_path.shape[0])).astype(int)
                for sample_index in sample_indices:
                    samples.append(candidate_joint_path[sample_index, :])
        frame_names = []
        for name in (getattr(cfg, "baseName", ""), getattr(cfg, "flangeName", ""), getattr(cfg, "eeName", "")):
            if name and str(name) not in frame_names:
                frame_names.append(str(name))
        if hasattr(cfg, "manufacturer") and hasattr(cfg.manufacturer, "workspaceCenterBody"):
            name = str(cfg.manufacturer.workspaceCenterBody)
            if name not in frame_names:
                frame_names.append(name)
        robot_points = []
        for q_sample in samples:
            for frame_name in frame_names:
                try:
                    placement = cfg.robot.world_frame_placement(q_sample, frame_name)
                    robot_points.append(np.asarray(placement.translation, dtype=float).reshape(3))
                except Exception:
                    continue
        if robot_points:
            _append_points(np.asarray(robot_points, dtype=float))
    except Exception:
        pass

    if not points:
        if tcp_positions is not None:
            return calculate_path_plot_limits(tcp_positions)
        return np.asarray([[-1.0, 1.0], [-1.0, 1.0], [-0.2, 1.2]], dtype=float)

    cloud = np.vstack(points)
    minimum = np.min(cloud, axis=0)
    maximum = np.max(cloud, axis=0)
    span = maximum - minimum
    max_span = float(np.max(span))
    if not np.isfinite(max_span) or max_span <= 0.0:
        max_span = 1.0
    margin = max(float(minimum_margin), float(margin_ratio) * max_span)
    limits = np.column_stack((minimum - margin, maximum + margin))
    return validate_plot_limits(limits)

def set_axes_equal_limits(ax, plot_limits):
    limits = validate_plot_limits(plot_limits)
    ax.set_xlim(limits[0])
    ax.set_ylim(limits[1])
    ax.set_zlim(limits[2])
    try:
        ax.set_box_aspect((
            limits[0, 1] - limits[0, 0],
            limits[1, 1] - limits[1, 0],
            limits[2, 1] - limits[2, 0],
        ))
    except Exception:
        pass


def _mesh_color(geometry_object):
    color = getattr(geometry_object, "meshColor", None)
    if color is None:
        return (0.65, 0.68, 0.72, 1.0)
    color = np.asarray(color, dtype=float).reshape(-1)
    if color.size >= 4:
        return tuple(color[:4])
    if color.size == 3:
        return tuple(color.tolist() + [1.0])
    return (0.65, 0.68, 0.72, 1.0)


class RobotArtist(object):
    """Matplotlib 机器人绘制器。

    优先读取 URDF visual mesh。若 trimesh 不可用、meshPath 无效或模型没有
    visual 几何，则自动退化为 Pinocchio 关节骨架，不影响 GIF/场景生成。
    """

    def __init__(self, ax, cfg, q, show_frames=False, prefer_meshes=True):
        self.ax = ax
        self.cfg = cfg
        self.robot = cfg.robot
        self.show_frames = bool(show_frames)
        self.prefer_meshes = bool(prefer_meshes)
        self.mesh_items = []
        self.skeleton_line = None
        self.frame_artists = []
        self.render_mode = "skeleton"
        if self.prefer_meshes:
            self._build_mesh_artists()
        if not self.mesh_items:
            self._build_skeleton_artist()
        self.update(q)

    def _build_mesh_artists(self):
        visual_model = getattr(self.robot, "visual_model", None)
        if visual_model is None or not getattr(visual_model, "geometryObjects", []):
            return
        try:
            import trimesh
        except Exception as exc:
            # Trimesh is optional.  In ROS Docker images it may fail to import
            # when pip-installed NumPy is incompatible with the apt SciPy
            # package, for example: numpy has no attribute typeDict.  Do not
            # let an optional visual-mesh helper crash planning/scene tests;
            # fall back to the kinematic skeleton instead.
            try:
                import warnings
                warnings.warn(
                    "trimesh unavailable or incompatible; falling back to "
                    "kinematic skeleton visualization: {}".format(exc),
                    RuntimeWarning,
                )
            except Exception:
                pass
            return
        _, Poly3DCollection = require_matplotlib()
        for geometry_id, geometry_object in enumerate(visual_model.geometryObjects):
            mesh_path = str(getattr(geometry_object, "meshPath", "") or "")
            if not mesh_path or not os.path.isfile(mesh_path):
                continue
            try:
                loaded = trimesh.load(mesh_path, force="scene", process=False)
                if isinstance(loaded, trimesh.Scene):
                    meshes = []
                    for geometry in loaded.geometry.values():
                        if hasattr(geometry, "vertices") and hasattr(geometry, "faces"):
                            meshes.append(geometry)
                    if not meshes:
                        continue
                    mesh = trimesh.util.concatenate(meshes)
                else:
                    mesh = loaded
                vertices = np.asarray(mesh.vertices, dtype=float)
                faces = np.asarray(mesh.faces, dtype=int)
                if (
                        vertices.ndim != 2 or vertices.shape[0] == 0 or vertices.shape[1] < 3 or
                        faces.ndim != 2 or faces.shape[0] == 0 or faces.shape[1] < 3):
                    # Some DAE/STL assets load as an empty mesh in trimesh.  Do not
                    # create an empty Poly3DCollection: older Matplotlib 3D versions
                    # used by ROS Noetic may crash while sorting such artists.
                    continue
                scale = np.asarray(getattr(geometry_object, "meshScale", [1, 1, 1]), dtype=float).reshape(-1)
                if scale.size == 1:
                    scale = np.repeat(scale, 3)
                vertices = vertices[:, :3] * scale[:3]
                color = _mesh_color(geometry_object)
                polygons = [vertices[face[:3]] for face in faces if len(face) >= 3]
                if not polygons:
                    continue
                mesh_label = "robot visual mesh" if not self.mesh_items else "_nolegend_"
                collection = Poly3DCollection(
                    polygons,
                    facecolors=[color], edgecolors="none",
                    linewidths=0.0, alpha=float(color[3]),
                    label=mesh_label,
                )
                make_poly3d_legend_safe(collection)
                self.ax.add_collection3d(collection)
                self.mesh_items.append({
                    "geometry_id": int(geometry_id),
                    "vertices": vertices,
                    "faces": faces[:, :3].copy(),
                    "artist": collection,
                })
            except Exception:
                continue
        if self.mesh_items:
            self.render_mode = "visual_mesh"

    def _build_skeleton_artist(self):
        line, = self.ax.plot([], [], [], "o-", linewidth=3.0, markersize=4.0, color=(0.18, 0.35, 0.68))
        self.skeleton_line = line
        self.render_mode = "kinematic_skeleton"

    def _update_placements(self, q):
        try:
            import pinocchio as pin
        except ImportError as exc:
            raise ImportError("Robot visualization requires Pinocchio: {}".format(exc))
        q = as_vector(q, "q", self.robot.model.nq)
        pin.forwardKinematics(self.robot.model, self.robot.data, q)
        pin.updateFramePlacements(self.robot.model, self.robot.data)
        if self.mesh_items:
            pin.updateGeometryPlacements(
                self.robot.model,
                self.robot.data,
                self.robot.visual_model,
                self.robot.visual_data,
                q,
            )
        return q

    def update(self, q):
        q = self._update_placements(q)
        world_m_model = placement_to_matrix(self.robot.world_M_model)
        if self.mesh_items:
            for item in self.mesh_items:
                model_m_geometry = self.robot.visual_data.oMg[item["geometry_id"]]
                world_m_geometry = np.dot(world_m_model, placement_to_matrix(model_m_geometry))
                world_vertices = transform_points(world_m_geometry, item["vertices"])
                polygons = [world_vertices[face] for face in item["faces"] if len(face) >= 3]
                if polygons:
                    item["artist"].set_verts(polygons)
        if self.skeleton_line is not None:
            positions = []
            model = self.robot.model
            for joint_id in range(1, int(model.njoints)):
                model_m_joint = self.robot.data.oMi[joint_id]
                world_m_joint = np.dot(world_m_model, placement_to_matrix(model_m_joint))
                positions.append(world_m_joint[:3, 3])
            tcp = self.robot.world_frame_placement(q, str(self.cfg.eeName))
            positions.append(np.asarray(tcp.translation, dtype=float).reshape(3))
            positions = np.asarray(positions, dtype=float)
            self.skeleton_line.set_data(positions[:, 0], positions[:, 1])
            self.skeleton_line.set_3d_properties(positions[:, 2])
        return self
