# -*- coding: utf-8 -*-
from __future__ import absolute_import, division, print_function

import math
import numpy as np


def resample_path(path, max_joint_step):
    if len(path) < 2:
        return [state.copy() for state in path]

    output = [path[0].copy()]

    for segment_index in range(len(path) - 1):
        q_from = np.asarray(path[segment_index], dtype=float)
        q_to = np.asarray(path[segment_index + 1], dtype=float)
        delta = q_to - q_from

        max_delta = float(np.max(np.abs(delta)))
        sample_count = max(
            1, int(math.ceil(max_delta / float(max_joint_step)))
        )

        for sample_index in range(1, sample_count + 1):
            alpha = float(sample_index) / float(sample_count)
            output.append(q_from + alpha * delta)

    return output
