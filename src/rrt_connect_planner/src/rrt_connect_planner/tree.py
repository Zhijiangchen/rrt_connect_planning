# -*- coding: utf-8 -*-
"""
RRT 树结构、最近节点和根路径回溯。

对应 MATLAB：
    RRT_Nearest.m
    RRT_TracePath.m

Python 内部统一使用 0-based 索引：

    根节点 index = 0
    根节点 parent_index = -1

为了逐步迁移旧 MATLAB 调用，额外提供：

    RRT_Nearest(...)
        返回 MATLAB 风格 1-based 索引。

    RRT_TracePath(G,nodeIndex)
        接受 MATLAB 风格 1-based nodeIndex 和 parent，其中根 parent=0。
"""

from __future__ import absolute_import, division, print_function

import numpy as np

from .metric import weighted_distance


class Node(object):
    """单个树节点。"""

    def __init__(self, state, parent_index):
        self.state = np.asarray(
            state,
            dtype=float,
        ).reshape(-1).copy()
        self.parent_index = int(parent_index)


class Tree(object):
    """
    Python RRT 树。

    nodes:
        Node 列表。

    V:
        只读组合属性，返回 N x nq 顶点矩阵。

    parent:
        返回 0-based parent 数组，根节点为 -1。
    """

    def __init__(self, root_state):
        root_state = np.asarray(
            root_state,
            dtype=float,
        ).reshape(-1)

        if (
            root_state.size == 0
            or not np.all(np.isfinite(root_state))
        ):
            raise ValueError(
                "root_state must be a non-empty finite vector."
            )

        self.nodes = [
            Node(root_state, -1)
        ]

    @property
    def V(self):
        return np.vstack(
            [node.state for node in self.nodes]
        )

    @property
    def parent(self):
        return np.asarray(
            [
                node.parent_index
                for node in self.nodes
            ],
            dtype=int,
        )

    def add(self, state, parent_index):
        state = np.asarray(
            state,
            dtype=float,
        ).reshape(-1)
        parent_index = int(parent_index)

        if (
            state.size != self.nodes[0].state.size
            or not np.all(np.isfinite(state))
        ):
            raise ValueError(
                "New tree state has an invalid dimension/value."
            )

        if (
            parent_index < 0
            or parent_index >= len(self.nodes)
        ):
            raise IndexError(
                "parent_index is outside the existing tree."
            )

        self.nodes.append(
            Node(state, parent_index)
        )
        return len(self.nodes) - 1

    def nearest(self, target, weight):
        return rrt_nearest(
            self,
            target,
            weight,
        )

    def path_from_root(self, node_index):
        return [
            row.copy()
            for row in rrt_trace_path(
                self,
                node_index,
            )
        ]


def _graph_vertices(graph):
    if isinstance(graph, Tree):
        return graph.V

    if hasattr(graph, "V"):
        vertices = graph.V
    elif isinstance(graph, dict) and "V" in graph:
        vertices = graph["V"]
    else:
        raise ValueError(
            "Graph has no V field."
        )

    vertices = np.asarray(
        vertices,
        dtype=float,
    )

    if vertices.ndim != 2:
        raise ValueError(
            "G.V must be a two-dimensional array."
        )

    return vertices


def rrt_nearest(graph, q_target, weight):
    """
    返回加权距离下最近顶点的 Python 0-based 索引和距离。

    返回：
        nearest_index, nearest_distance
    """
    vertices = _graph_vertices(graph)
    q_target = np.asarray(
        q_target,
        dtype=float,
    ).reshape(-1)
    weight = np.asarray(
        weight,
        dtype=float,
    ).reshape(-1)

    if (
        vertices.shape[0] == 0
        or vertices.shape[1] != q_target.size
        or not np.all(np.isfinite(vertices))
        or not np.all(np.isfinite(q_target))
    ):
        raise ValueError(
            "G.V is empty or has an invalid dimension/value."
        )

    if (
        weight.size != vertices.shape[1]
        or not np.all(np.isfinite(weight))
        or np.any(weight <= 0.0)
    ):
        raise ValueError(
            "weight has an invalid dimension/value."
        )

    difference = (
        vertices
        - q_target.reshape(1, -1)
    )
    distance_squared = np.sum(
        difference
        * difference
        * weight.reshape(1, -1),
        axis=1,
    )

    nearest_index = int(
        np.argmin(distance_squared)
    )
    nearest_distance = float(
        np.sqrt(
            distance_squared[nearest_index]
        )
    )

    return nearest_index, nearest_distance


def rrt_trace_path(tree, node_index):
    """
    返回从根到 node_index 的路径，node_index 为 Python 0-based。
    """
    if not isinstance(tree, Tree):
        raise TypeError(
            "rrt_trace_path expects a Tree instance. "
            "Use RRT_TracePath for a MATLAB-style G struct."
        )

    node_index = int(node_index)

    if (
        node_index < 0
        or node_index >= len(tree.nodes)
    ):
        raise IndexError(
            "Tree node index is invalid."
        )

    indices = []
    current = node_index
    visited = set()

    while current != -1:
        if (
            current < 0
            or current >= len(tree.nodes)
        ):
            raise IndexError(
                "Tree parent index is invalid."
            )

        if current in visited:
            raise RuntimeError(
                "Tree parent chain contains a cycle."
            )

        visited.add(current)
        indices.append(current)
        current = tree.nodes[current].parent_index

    indices.reverse()

    return np.vstack(
        [
            tree.nodes[index].state
            for index in indices
        ]
    )


def RRT_Nearest(graph, qTarget, weight):
    """
    MATLAB 兼容包装：仅返回 1-based nearestIndex。
    """
    index, _ = rrt_nearest(
        graph,
        qTarget,
        weight,
    )
    return index + 1


def RRT_TracePath(graph, nodeIndex):
    """
    MATLAB 兼容包装。

    输入：
        graph.V      N x nq
        graph.parent 长度 N；根 parent=0；其他 parent 为 1-based。
        nodeIndex    1-based
    """
    vertices = _graph_vertices(graph)

    if hasattr(graph, "parent"):
        parent = graph.parent
    elif isinstance(graph, dict) and "parent" in graph:
        parent = graph["parent"]
    else:
        raise ValueError(
            "Graph has no parent field."
        )

    parent = np.asarray(
        parent,
        dtype=int,
    ).reshape(-1)

    if parent.size != vertices.shape[0]:
        raise ValueError(
            "G.parent length does not match G.V."
        )

    node_index = int(nodeIndex)
    indices = []
    visited = set()

    while node_index != 0:
        if (
            node_index < 1
            or node_index > vertices.shape[0]
        ):
            raise IndexError(
                "Tree parent index is invalid."
            )

        if node_index in visited:
            raise RuntimeError(
                "Tree parent chain contains a cycle."
            )

        visited.add(node_index)
        indices.append(node_index - 1)
        node_index = int(
            parent[node_index - 1]
        )

    indices.reverse()

    if not indices:
        return np.zeros(
            (0, vertices.shape[1]),
            dtype=float,
        )

    return vertices[
        np.asarray(indices, dtype=int),
        :
    ].copy()
