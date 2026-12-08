#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
轻量级嵌套配置容器。

MATLAB 中可以直接使用：
    cfg.rrt.maxIterations

普通 Python 字典需要写：
    cfg["rrt"]["maxIterations"]

为了让后续 MATLAB 文件迁移时尽量保持字段路径一致，本模块提供
ConfigNode，使 Python 代码也可以继续使用 cfg.rrt.maxIterations。

本模块不依赖 ROS，可在 Ubuntu 24.04 主机上单独测试。
"""

from __future__ import absolute_import, division, print_function

import copy


class ConfigNode(dict):
    """支持属性访问的递归字典。"""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(
                "Config field '{}' does not exist.".format(name)
            )

    def __setattr__(self, name, value):
        self[name] = _convert_value(value)

    def __delattr__(self, name):
        try:
            del self[name]
        except KeyError:
            raise AttributeError(
                "Config field '{}' does not exist.".format(name)
            )

    def copy(self):
        """返回递归深拷贝，避免数组和嵌套字段共享引用。"""
        return ConfigNode.from_mapping(copy.deepcopy(dict(self)))

    @classmethod
    def from_mapping(cls, mapping):
        node = cls()
        if mapping is None:
            return node

        for key, value in mapping.items():
            node[str(key)] = _convert_value(value)
        return node

    def deep_update(self, overrides):
        """
        递归覆盖配置。

        只覆盖用户明确提供的字段；未提供字段保留默认值。
        """
        if overrides is None:
            return self

        if isinstance(overrides, ConfigNode):
            overrides = dict(overrides)

        if not isinstance(overrides, dict):
            raise TypeError("Config overrides must be a dictionary.")

        for key, value in overrides.items():
            key = str(key)
            if (
                key in self
                and isinstance(self[key], ConfigNode)
                and isinstance(value, dict)
            ):
                self[key].deep_update(value)
            else:
                self[key] = _convert_value(value)

        return self

    def to_dict(self):
        """转换为普通 Python 字典，便于日志、YAML 或 JSON 输出。"""
        output = {}
        for key, value in self.items():
            output[key] = _to_plain_value(value)
        return output


def _convert_value(value):
    if isinstance(value, ConfigNode):
        return value

    if isinstance(value, dict):
        return ConfigNode.from_mapping(value)

    if isinstance(value, list):
        return [_convert_value(item) for item in value]

    if isinstance(value, tuple):
        return tuple(_convert_value(item) for item in value)

    return value


def _to_plain_value(value):
    if isinstance(value, ConfigNode):
        return value.to_dict()

    if isinstance(value, list):
        return [_to_plain_value(item) for item in value]

    if isinstance(value, tuple):
        return tuple(_to_plain_value(item) for item in value)

    return value
