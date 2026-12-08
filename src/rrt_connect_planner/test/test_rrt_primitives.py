# -*- coding: utf-8 -*-
from __future__ import absolute_import, division, print_function

import unittest

import numpy as np

from rrt_connect_planner.metric import (
    path_length,
    weighted_distance,
)
from rrt_connect_planner.sampling import (
    make_random_state,
    rrt_sample,
)
from rrt_connect_planner.steering import (
    rrt_steer,
)
from rrt_connect_planner.tree import (
    RRT_Nearest,
    RRT_TracePath,
    Tree,
    rrt_nearest,
    rrt_trace_path,
)


class RRTPrimitiveTest(unittest.TestCase):
    def test_distance_and_path_length(self):
        weight = np.asarray([1.0, 1.0])
        self.assertAlmostEqual(
            weighted_distance(
                [0.0, 0.0],
                [3.0, 4.0],
                weight,
            ),
            5.0,
        )
        self.assertAlmostEqual(
            path_length(
                [
                    [0.0, 0.0],
                    [3.0, 4.0],
                    [6.0, 8.0],
                ],
                weight,
            ),
            10.0,
        )

    def test_steer(self):
        q_new = rrt_steer(
            [0.0, 0.0],
            [3.0, 4.0],
            2.5,
            [1.0, 1.0],
        )
        np.testing.assert_allclose(
            q_new,
            [1.5, 2.0],
        )

    def test_goal_bias(self):
        random_state = make_random_state(1)
        q = rrt_sample(
            1,
            [-1.0, -1.0],
            [1.0, 1.0],
            [0.2, -0.3],
            1.0,
            random_state,
        )
        np.testing.assert_allclose(
            q,
            [0.2, -0.3],
        )

    def test_tree_indices(self):
        tree = Tree([0.0, 0.0])
        first = tree.add([1.0, 0.0], 0)
        second = tree.add([1.0, 1.0], first)

        index, _ = rrt_nearest(
            tree,
            [0.9, 0.1],
            [1.0, 1.0],
        )
        self.assertEqual(index, 1)

        path = rrt_trace_path(
            tree,
            second,
        )
        np.testing.assert_allclose(
            path,
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [1.0, 1.0],
            ],
        )

        graph = {
            "V": tree.V,
            "parent": np.asarray(
                [0, 1, 2],
                dtype=int,
            ),
        }
        self.assertEqual(
            RRT_Nearest(
                graph,
                [0.9, 0.1],
                [1.0, 1.0],
            ),
            2,
        )
        np.testing.assert_allclose(
            RRT_TracePath(graph, 3),
            path,
        )


if __name__ == "__main__":
    unittest.main()
