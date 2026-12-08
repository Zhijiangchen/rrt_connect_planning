#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
E03 解析 IK 一次性准备器。

对应 MATLAB：prepare_au_i5_analytical_ik.m

MATLAB 可通过 analyticalInverseKinematics/generateIKFunction 直接生成 .m
闭式函数；Pinocchio 没有等价自动生成 API。ROS1 中官方常见解析路线是
MoveIt IKFast，因此本模块提供：

1. python_module：验证/复用用户已有 Python 解析模块；
2. moveit_ikfast_plugin：调用 MoveIt 官方 IKFast 生成脚本。

任何失败都只关闭解析 IK；现有 Pinocchio 数值 IK 继续可用。
"""
from __future__ import absolute_import, division, print_function

try:
    import importlib.util as importlib_util
except ImportError:
    importlib_util = None

try:
    import imp
except ImportError:
    imp = None

import keyword
import os
import re
import shutil
import subprocess

from .config_node import ConfigNode

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _is_identifier(name):
    text = str(name)
    return bool(_IDENTIFIER.match(text) and not keyword.iskeyword(text))


def _find_callable(module, module_name):
    for name in ("solve", "inverse_kinematics", str(module_name).split(".")[-1]):
        callback = getattr(module, name, None)
        if callable(callback):
            return callback, name
    return None, ""


def _validate_python_module(function_name, output_folder):
    output_file = os.path.join(output_folder, str(function_name) + ".py")
    if not os.path.isfile(output_file):
        return False, output_file, "python_module_not_found"
    try:
        unique_name = "_rrt_generated_{}_{}".format(
            function_name, abs(hash(os.path.abspath(output_file))))

        if importlib_util is not None:
            specification = importlib_util.spec_from_file_location(
                unique_name, output_file)
            if specification is None or specification.loader is None:
                raise ImportError(
                    "Unable to create an import specification.")
            module = importlib_util.module_from_spec(specification)
            specification.loader.exec_module(module)
        elif imp is not None:
            module = imp.load_source(unique_name, output_file)
        else:
            raise ImportError(
                "No compatible source-module loader is available.")
    except Exception as exc:
        return False, output_file, "python_module_import_failed:{}".format(exc)
    callback, callback_name = _find_callable(module, function_name)
    if callback is None:
        return False, output_file, "analytical_callable_not_found"
    return True, output_file, callback_name



def _which(executable):
    for folder in os.environ.get("PATH", "").split(os.pathsep):
        candidate = os.path.join(folder, executable)
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None




def _find_plugin_package(output_folder, preferred_name, planning_group):
    preferred_path = os.path.join(output_folder, preferred_name)
    if os.path.isdir(preferred_path):
        return preferred_name, preferred_path

    suffix = "_{}_ikfast_plugin".format(str(planning_group))
    try:
        entries = sorted(os.listdir(output_folder))
    except OSError:
        entries = []

    for entry in entries:
        path = os.path.join(output_folder, entry)
        if entry.endswith(suffix) and os.path.isdir(path):
            return entry, path

    return preferred_name, preferred_path


def _run(command, cwd):
    process = subprocess.Popen(
        command,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,
    )
    output, _ = process.communicate()
    return int(process.returncode), str(output)


def _cfg_text(cfg, name, default):
    value = getattr(cfg.ik, name, default)
    if value is None or not str(value).strip():
        return str(default)
    return str(value).strip()


def prepare_e03_analytical_ik(
    cfg,
    output_folder=None,
    force_regenerate=False,
    backend=None,
):
    """准备 Python 解析模块或 MoveIt IKFast 插件。"""
    if not isinstance(force_regenerate, bool):
        raise ValueError("force_regenerate must be bool.")

    function_name = str(cfg.ik.analyticalFunctionName).strip()
    if not _is_identifier(function_name):
        raise ValueError(
            "Invalid Python analytical IK identifier: {}.".format(function_name))

    if backend is None:
        backend = _cfg_text(cfg, "analyticalPreparationBackend", "python_module")
    backend = str(backend).lower().strip()

    if output_folder is None:
        output_folder = (
            os.path.dirname(os.path.abspath(__file__))
            if backend == "python_module"
            else os.getcwd()
        )
    output_folder = os.path.abspath(os.path.expanduser(str(output_folder)))
    if not os.path.isdir(output_folder):
        raise ValueError("output_folder must be an existing directory.")

    report = ConfigNode.from_mapping({
        "success": False,
        "generated": False,
        "reusedExisting": False,
        "functionName": function_name,
        "outputFolder": output_folder,
        "outputFile": os.path.join(output_folder, function_name + ".py"),
        "backend": backend,
        "isValidGroupForIK": False,
        "kinematicGroup": {
            "BaseName": str(cfg.baseName),
            "EndEffectorBodyName": str(cfg.eeName),
        },
        "kinematicGroupConfigIdx": [],
        "message": "",
        "fallbackToNumericIK": True,
        "pythonDirectCallable": False,
        "pythonCallableName": "",
        "generatorCommand": [],
        "generatorOutput": "",
        "pluginPackageName": "",
        "pluginPackagePath": "",
        "moveitPlanningGroup": "",
        "moveitBaseLink": "",
        "moveitTipLink": "",
        "urdfPath": str(cfg.robot.urdf_path),
    })

    if backend == "python_module":
        valid, output_file, detail = _validate_python_module(
            function_name, output_folder)
        if valid and not force_regenerate:
            report.success = True
            report.reusedExisting = True
            report.outputFile = output_file
            report.isValidGroupForIK = True
            report.kinematicGroupConfigIdx = list(range(int(cfg.nq)))
            report.message = "existing_python_analytical_ik_module_reused"
            report.pythonDirectCallable = True
            report.pythonCallableName = detail
            report.fallbackToNumericIK = False
            return report

        raw_command = getattr(cfg.ik, "analyticalPythonGeneratorCommand", [])
        command = [str(item) for item in raw_command] if isinstance(
            raw_command, (list, tuple)) else []
        if not command:
            if valid:
                report.success = True
                report.reusedExisting = True
                report.outputFile = output_file
                report.isValidGroupForIK = True
                report.kinematicGroupConfigIdx = list(range(int(cfg.nq)))
                report.message = (
                    "existing_python_module_reused_no_regenerator_configured")
                report.pythonDirectCallable = True
                report.pythonCallableName = detail
                report.fallbackToNumericIK = False
            else:
                report.message = "python_analytical_generator_not_configured:{}".format(
                    detail)
            return report

        replacements = {
            "{urdf}": str(cfg.robot.urdf_path),
            "{base}": str(cfg.baseName),
            "{tip}": str(cfg.eeName),
            "{output}": report.outputFile,
            "{module}": function_name,
        }
        expanded = []
        for item in command:
            value = item
            for key, replacement in replacements.items():
                value = value.replace(key, replacement)
            expanded.append(value)
        report.generatorCommand = expanded
        return_code, output = _run(expanded, output_folder)
        report.generatorOutput = output
        valid, output_file, detail = _validate_python_module(
            function_name, output_folder)
        report.generated = bool(return_code == 0 and valid)
        report.success = report.generated
        report.outputFile = output_file
        report.pythonDirectCallable = valid
        report.pythonCallableName = detail if valid else ""
        report.isValidGroupForIK = valid
        report.kinematicGroupConfigIdx = list(range(int(cfg.nq))) if valid else []
        report.fallbackToNumericIK = not report.success
        if report.success:
            report.message = "python_analytical_ik_module_ready"
        elif return_code != 0:
            report.message = "python_analytical_generator_failed:return_code={}".format(
                return_code)
        else:
            report.message = "generated_python_solver_validation_failed:{}".format(
                detail)
        return report

    if backend != "moveit_ikfast_plugin":
        raise ValueError("Unsupported analytical backend: {}.".format(backend))

    planning_group = _cfg_text(cfg, "analyticalMoveItPlanningGroup", "manipulator")
    base_link = _cfg_text(cfg, "analyticalIKFastBaseLink", cfg.baseName)
    # gripper_tcp 是动态 Python Frame，默认使用原 URDF 中的法兰生成 IKFast。
    tip_link = _cfg_text(cfg, "analyticalIKFastTipLink", cfg.flangeName)
    robot_name = _cfg_text(cfg, "analyticalIKFastRobotName", "e03")
    preferred_package_name = "{}_{}_ikfast_plugin".format(
        robot_name, planning_group)
    package_name, package_path = _find_plugin_package(
        output_folder, preferred_package_name, planning_group)

    report.pluginPackageName = package_name
    report.pluginPackagePath = package_path
    report.moveitPlanningGroup = planning_group
    report.moveitBaseLink = base_link
    report.moveitTipLink = tip_link
    report.kinematicGroup = ConfigNode.from_mapping({
        "BaseName": base_link,
        "EndEffectorBodyName": tip_link,
    })

    if os.path.isdir(package_path) and not force_regenerate:
        report.success = True
        report.reusedExisting = True
        report.isValidGroupForIK = True
        report.kinematicGroupConfigIdx = list(range(int(cfg.nq)))
        report.message = "existing_moveit_ikfast_plugin_reused"
        report.fallbackToNumericIK = False
        return report

    if _which("rosrun") is None:
        report.message = "rosrun_not_found_moveit_ikfast_generation_unavailable"
        return report
    if not os.path.isfile(str(cfg.robot.urdf_path)):
        report.message = "urdf_file_not_found:{}".format(cfg.robot.urdf_path)
        return report

    command = [
        "rosrun", "moveit_kinematics", "auto_create_ikfast_moveit_plugin.sh",
        "--iktype", "Transform6D", str(cfg.robot.urdf_path), planning_group,
        base_link, tip_link,
    ]
    report.generatorCommand = command
    return_code, output = _run(command, output_folder)
    report.generatorOutput = output
    package_name, package_path = _find_plugin_package(
        output_folder, preferred_package_name, planning_group)
    report.pluginPackageName = package_name
    report.pluginPackagePath = package_path
    report.generated = bool(
        return_code == 0 and os.path.isdir(package_path))
    report.success = report.generated
    report.isValidGroupForIK = report.generated
    report.kinematicGroupConfigIdx = (
        list(range(int(cfg.nq))) if report.generated else [])
    report.fallbackToNumericIK = not report.success
    if report.success:
        report.message = "moveit_ikfast_plugin_ready"
    elif return_code != 0:
        report.message = "moveit_ikfast_generation_failed:return_code={}".format(
            return_code)
    else:
        report.message = "generated_moveit_ikfast_package_not_found"
    return report


prepare_au_i5_analytical_ik = prepare_e03_analytical_ik
