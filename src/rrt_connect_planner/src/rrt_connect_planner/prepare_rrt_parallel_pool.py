# -*- coding: utf-8 -*-
"""预热 RRT 进程池。

对应 MATLAB ``prepare_rrt_parallel_pool.m``。

重要：进程池必须在规划服务器启动阶段创建，而不是每次在线规划时创建。
本模块只管理独立的 portfolio 进程池，不修改普通 RRT 或预算型 RRT。
"""
from __future__ import absolute_import, division, print_function

import os
import threading

from .config_node import ConfigNode

try:
    from concurrent.futures import ProcessPoolExecutor
except ImportError:
    ProcessPoolExecutor = None

_EXECUTOR = None
_WORKER_COUNT = 0
_LOCK = threading.Lock()


def _warm_worker(index):
    return int(os.getpid()), int(index)


def prepare_rrt_parallel_pool(worker_count=4):
    if not isinstance(worker_count, int) or worker_count <= 0:
        raise ValueError("worker_count must be a positive integer.")

    global _EXECUTOR, _WORKER_COUNT
    report = ConfigNode.from_mapping({
        "available": False,
        "created": False,
        "workerCount": 0,
        "reason": "",
        "workerPids": [],
    })

    if ProcessPoolExecutor is None:
        report.reason = "concurrent_futures_unavailable"
        return report

    with _LOCK:
        if _EXECUTOR is None:
            try:
                _EXECUTOR = ProcessPoolExecutor(max_workers=worker_count)
                futures = [_EXECUTOR.submit(_warm_worker, i) for i in range(worker_count)]
                worker_pids = [future.result() for future in futures]
                _WORKER_COUNT = worker_count
                report.created = True
                report.workerPids = [int(item[0]) for item in worker_pids]
            except Exception as exc:
                if _EXECUTOR is not None:
                    try:
                        _EXECUTOR.shutdown(wait=False)
                    except Exception:
                        pass
                _EXECUTOR = None
                _WORKER_COUNT = 0
                report.reason = "parallel_pool_creation_failed:{}".format(exc)
                return report
        elif _WORKER_COUNT < worker_count:
            report.reason = "existing_pool_has_fewer_workers"
            report.workerCount = int(_WORKER_COUNT)
            return report

        report.available = True
        report.workerCount = int(_WORKER_COUNT)
        report.reason = "ready"
        return report


def get_rrt_parallel_pool():
    return _EXECUTOR, int(_WORKER_COUNT)


def shutdown_rrt_parallel_pool(wait=True):
    global _EXECUTOR, _WORKER_COUNT
    with _LOCK:
        if _EXECUTOR is not None:
            _EXECUTOR.shutdown(wait=bool(wait))
        _EXECUTOR = None
        _WORKER_COUNT = 0


prepareRRTParallelPool = prepare_rrt_parallel_pool
