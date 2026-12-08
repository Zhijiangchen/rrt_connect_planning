# -*- coding: utf-8 -*-
"""
尚未转换的规划阶段依赖管理。

当前已完整转换：
    机器人模型、配置、FK、IK、碰撞、状态/边/路径验证、Shortcut；
    check_goal_workspace；预算型/Portfolio RRT；B样条；时间参数化；
    固定周期重采样与世界目标总入口。

本模块继续用于未来可选算法依赖的显式解析。

本模块的原则是：
    不伪造算法；
    不静默跳过安全检查；
    缺少依赖时返回明确、可定位的错误。
"""

from __future__ import absolute_import, division, print_function

import importlib


class MissingPlannerDependency(RuntimeError):
    """规划链路所需模块尚未转换或不可导入。"""

    def __init__(self, dependency_name, detail=""):
        self.dependency_name = str(dependency_name)
        self.detail = str(detail)

        message = (
            "Required planner dependency '{}' is not available."
        ).format(self.dependency_name)

        if self.detail:
            message = "{} {}".format(message, self.detail)

        RuntimeError.__init__(self, message)


def resolve_callable(
    explicit_callable,
    module_name,
    function_name,
    dependency_name=None,
):
    """
    优先使用调用者显式传入的函数，否则尝试导入包内后续模块。
    """
    if explicit_callable is not None:
        if not callable(explicit_callable):
            raise TypeError(
                "{} must be callable.".format(function_name)
            )
        return explicit_callable

    if dependency_name is None:
        dependency_name = function_name

    try:
        module = importlib.import_module(
            module_name,
            package=__package__,
        )
    except Exception as exc:
        raise MissingPlannerDependency(
            dependency_name,
            "Import failed: {}".format(exc),
        )

    callback = getattr(module, function_name, None)
    if callback is None or not callable(callback):
        raise MissingPlannerDependency(
            dependency_name,
            "Function '{}.{}' was not found.".format(
                module_name,
                function_name,
            ),
        )

    if bool(getattr(callback, "_is_placeholder", False)):
        raise MissingPlannerDependency(
            dependency_name,
            getattr(
                callback,
                "_placeholder_reason",
                "The current implementation is a placeholder.",
            ),
        )

    return callback
