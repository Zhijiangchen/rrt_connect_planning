#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
E03 机器人模型加载模块。

对应 MATLAB 文件：
    loadauborobot.m

主要替代关系：
    importrobot(...)              -> pin.buildModelFromUrdf(...)
    robot.Gravity                 -> model.gravity.linear[:]
    rigidBody / rigidBodyJoint    -> Pinocchio Frame
    trvec2tform(...)              -> pin.SE3(...)
    addVisual / addCollision      -> GeometryObject + GeometryModel
    showdetails(robot)            -> print_model_details(...)

兼容目标：
    ROS Melodic：通常为 Python 2.7 + Pinocchio 2.x
    ROS Noetic ：通常为 Python 3.x + Pinocchio 2.x
    新版开发环境：Pinocchio 3.x（碰撞库可能由 hppfcl 改名为 coal）

注意：
    这里动态添加的夹爪和 TCP 只存在于 Pinocchio 模型中。
    robot_state_publisher、RViz 和 MoveIt 不会自动看到这些动态添加内容。
    后续正式接入 MoveIt 时，建议把夹爪 link/joint 和 TCP 写入 URDF/Xacro。
"""

from __future__ import absolute_import, division, print_function

import os

import numpy as np
import pinocchio as pin

try:
    import rospkg
except ImportError:
    rospkg = None

# Pinocchio 2.x 通常使用 hppfcl；Pinocchio 3.x 新环境可能使用 coal。
try:
    import hppfcl as collision_lib
except ImportError:
    try:
        import coal as collision_lib
    except ImportError:
        collision_lib = None


class RobotModelBundle(object):
    """
    保存 Pinocchio 模型及其计算缓存。

    Pinocchio 将“不会随计算变化的模型参数”和“每次计算产生的数据”分开：
        model / collision_model / visual_model：模型
        data / collision_data / visual_data：计算缓存

    这与 MATLAB rigidBodyTree 只返回一个 robot 对象不同，所以 Python
    版本使用一个容器统一返回。
    """

    def __init__(
        self,
        model,
        data,
        collision_model,
        collision_data,
        visual_model,
        visual_data,
        urdf_path,
        package_dirs,
        flange_frame_name,
        gripper_body_frame_name,
        tcp_frame_name,
        tcp_source="unknown",
        virtual_gripper_added=False,
    ):
        self.model = model
        self.data = data

        self.collision_model = collision_model
        self.collision_data = collision_data

        self.visual_model = visual_model
        self.visual_data = visual_data

        self.urdf_path = urdf_path
        self.package_dirs = list(package_dirs)

        self.flange_frame_name = flange_frame_name
        self.gripper_body_frame_name = gripper_body_frame_name
        self.tcp_frame_name = tcp_frame_name
        self.tcp_source = str(tcp_source)
        self.virtual_gripper_added = bool(virtual_gripper_added)

        self.flange_frame_id = model.getFrameId(flange_frame_name)
        if (
            gripper_body_frame_name
            and model.existFrame(gripper_body_frame_name)
        ):
            self.gripper_body_frame_id = model.getFrameId(
                gripper_body_frame_name
            )
        else:
            self.gripper_body_frame_id = None
        self.tcp_frame_id = model.getFrameId(tcp_frame_name)

        self.joint_names = _configuration_joint_names(model)
        self.lower_position_limit = np.asarray(
            model.lowerPositionLimit, dtype=float
        ).reshape(-1)
        self.upper_position_limit = np.asarray(
            model.upperPositionLimit, dtype=float
        ).reshape(-1)

        # 固定基座机器人在 ROS 世界坐标系中的外部安装位姿。
        # 默认 model/universe 与 world 重合；e03_config.py 会根据
        # baseXYZWorld/baseRPYWorld 设置实际 world_M_model。
        self.world_M_model = pin.SE3.Identity()

    def refresh_limit_cache(self):
        """在修改 Pinocchio 关节限制后刷新便捷缓存。"""
        self.lower_position_limit = np.asarray(
            self.model.lowerPositionLimit, dtype=float
        ).reshape(-1).copy()
        self.upper_position_limit = np.asarray(
            self.model.upperPositionLimit, dtype=float
        ).reshape(-1).copy()

    def set_world_model_placement(self, world_m_model):
        """设置 ROS world 到 Pinocchio model/universe 的固定变换。"""
        if not isinstance(world_m_model, pin.SE3):
            raise TypeError("world_m_model must be pin.SE3.")
        self.world_M_model = world_m_model.copy()

    def neutral_configuration(self):
        """返回 Pinocchio 模型的中性/零配置，形状为 (nq,)。"""
        return np.asarray(pin.neutral(self.model), dtype=float).reshape(-1)

    def frame_placement(self, q, frame_name=None):
        """
        计算指定 frame 相对于 Pinocchio model/universe 的位姿。

        参数：
            q:
                关节配置向量，长度必须等于 model.nq。
                Pinocchio 使用一维 NumPy 数组，不区分 MATLAB 的 row/column。
            frame_name:
                默认使用 gripper_tcp。

        返回：
            pin.SE3，包含：
                placement.rotation     3x3 旋转矩阵
                placement.translation  3x1 平移向量
        """
        if frame_name is None:
            frame_name = self.tcp_frame_name

        q = np.asarray(q, dtype=float).reshape(-1)
        if q.size != self.model.nq:
            raise ValueError(
                "q length is {}, but model.nq is {}.".format(
                    q.size, self.model.nq
                )
            )

        if not self.model.existFrame(frame_name):
            raise ValueError(
                "Frame '{}' does not exist in the model.".format(
                    frame_name
                )
            )

        # 正运动学：先计算所有关节位姿，再更新所有 frame 位姿。
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)

        frame_id = self.model.getFrameId(frame_name)
        return self.data.oMf[frame_id].copy()

    def world_frame_placement(self, q, frame_name=None):
        """
        计算指定 frame 相对于 ROS world 的位姿。

        world_M_frame = world_M_model * model_M_frame
        """
        model_m_frame = self.frame_placement(q, frame_name)
        return self.world_M_model * model_m_frame


def _frame_type(type_name):
    """
    兼容 Pinocchio 2.x 和 3.x 的 FrameType 枚举访问方式。
    """
    if hasattr(pin, "FrameType"):
        return getattr(pin.FrameType, type_name)
    return getattr(pin, type_name)


def _parent_joint_id(frame):
    """
    兼容旧版 frame.parent 和新版 frame.parentJoint。
    """
    if hasattr(frame, "parentJoint"):
        return int(frame.parentJoint)
    return int(frame.parent)


def _add_frame_compat(model, frame):
    """
    将 frame 添加到模型。

    新版接口允许第二个参数 append_inertia。这里传 False，因为原 MATLAB
    代码没有为夹爪设置质量和惯量，等价于只增加运动学 frame，不增加惯量。
    """
    try:
        return int(model.addFrame(frame, False))
    except TypeError:
        return int(model.addFrame(frame))


def _make_geometry_object(
    name,
    parent_joint_id,
    parent_frame_id,
    placement,
    geometry,
):
    """
    创建 GeometryObject，并兼容 Pinocchio 不同版本的构造参数顺序。

    placement 必须是几何体相对于“父关节坐标系”的位姿，而不是相对于
    parent_frame 的位姿。
    """
    try:
        # 新版顺序：
        # GeometryObject(name, parent_joint, placement, geometry)
        geometry_object = pin.GeometryObject(
            name,
            parent_joint_id,
            placement,
            geometry,
        )
    except TypeError:
        # 旧版顺序：
        # GeometryObject(name, parent_joint, geometry, placement)
        geometry_object = pin.GeometryObject(
            name,
            parent_joint_id,
            geometry,
            placement,
        )

    # parentFrame 主要用于记录 frame 树关系。旧版若不允许写入，不影响
    # placement 基于 parentJoint 的几何计算。
    try:
        geometry_object.parentFrame = parent_frame_id
    except (AttributeError, TypeError):
        pass

    return geometry_object


def _build_geometry_model_compat(
    model,
    urdf_path,
    geometry_type,
    package_dirs,
):
    """
    兼容 Pinocchio 2.x/3.x 中 buildGeomFromUrdf 的参数顺序差异。

    新版常见顺序：
        buildGeomFromUrdf(model, urdf, geometry_type, package_dirs)

    较旧版本示例中常见顺序：
        buildGeomFromUrdf(model, urdf, package_dirs, geometry_type)
    """
    try:
        return pin.buildGeomFromUrdf(
            model,
            urdf_path,
            geometry_type,
            package_dirs,
        )
    except TypeError:
        pass

    try:
        return pin.buildGeomFromUrdf(
            model,
            urdf_path,
            package_dirs,
            geometry_type,
        )
    except TypeError:
        pass

    # 某些旧版绑定只接受单个字符串，而不接受字符串列表。
    if len(package_dirs) == 1:
        package_directory = package_dirs[0]
    else:
        package_directory = package_dirs[0]

    try:
        return pin.buildGeomFromUrdf(
            model,
            urdf_path,
            geometry_type,
            package_directory,
        )
    except TypeError:
        return pin.buildGeomFromUrdf(
            model,
            urdf_path,
            package_directory,
            geometry_type,
        )


def _resolve_urdf(
    urdf_path,
    description_package,
    urdf_relative_path,
):
    """
    获得 URDF 绝对路径和 Pinocchio 查找 package:// 网格所需目录。

    推荐：
        description_package = "elfin_description"
        urdf_relative_path  = "urdf/elfin3.urdf"

    如果在 Ubuntu 24.04 上只测试纯 Python，也可以直接传 urdf_path。
    """
    if urdf_path:
        absolute_urdf_path = os.path.abspath(
            os.path.expanduser(urdf_path)
        )
        if not os.path.isfile(absolute_urdf_path):
            raise IOError(
                "URDF file does not exist: {}".format(
                    absolute_urdf_path
                )
            )

        # 假定结构为：
        # description_package/urdf/elfin3.urdf
        description_root = os.path.dirname(
            os.path.dirname(absolute_urdf_path)
        )
        package_parent = os.path.dirname(description_root)
        return absolute_urdf_path, [package_parent]

    if rospkg is None:
        raise ImportError(
            "rospkg is not installed. Pass an absolute urdf_path, "
            "or install/source the ROS environment."
        )

    rospack = rospkg.RosPack()
    try:
        description_root = rospack.get_path(description_package)
    except rospkg.ResourceNotFound:
        raise IOError(
            "ROS package '{}' was not found. Put the package under "
            "your catkin workspace src directory and source the "
            "workspace.".format(description_package)
        )

    absolute_urdf_path = os.path.join(
        description_root,
        urdf_relative_path,
    )
    absolute_urdf_path = os.path.abspath(absolute_urdf_path)

    if not os.path.isfile(absolute_urdf_path):
        raise IOError(
            "URDF file does not exist: {}".format(
                absolute_urdf_path
            )
        )

    # package://elfin_description/... 要从 elfin_description 的父目录查找。
    package_parent = os.path.dirname(description_root)
    return absolute_urdf_path, [package_parent]


def _configuration_joint_names(model):
    """
    返回参与配置向量 q 的关节名称。

    model.names[0] 是 universe，不属于机械臂关节。
    固定关节通常不会占用 nq，因此只保留 joint.nq > 0 的关节。
    """
    names = []
    for joint_id in range(1, model.njoints):
        joint_model = model.joints[joint_id]
        if int(joint_model.nq) > 0:
            names.append(str(model.names[joint_id]))
    return names


def print_model_details(robot):
    """
    替代 MATLAB showdetails(robot)，在终端打印模型信息。
    """
    model = robot.model

    print("")
    print("================ E03 Pinocchio model ================")
    print("URDF: {}".format(robot.urdf_path))
    print("Pinocchio version: {}".format(
        getattr(pin, "__version__", "unknown")
    ))
    print("model.name: {}".format(model.name))
    print("nq: {}".format(model.nq))
    print("nv: {}".format(model.nv))
    print("njoints (including universe): {}".format(model.njoints))
    print("number of frames: {}".format(len(model.frames)))
    print("configuration joint names: {}".format(robot.joint_names))
    print("flange frame: {} (id={})".format(
        robot.flange_frame_name,
        robot.flange_frame_id,
    ))
    print("gripper body frame: {} (id={})".format(
        robot.gripper_body_frame_name,
        robot.gripper_body_frame_id,
    ))
    print("TCP frame: {} (id={})".format(
        robot.tcp_frame_name,
        robot.tcp_frame_id,
    ))
    print("TCP source: {}".format(robot.tcp_source))
    print("virtual gripper added: {}".format(
        robot.virtual_gripper_added
    ))

    print("")
    print("Frames:")
    for frame_id, frame in enumerate(model.frames):
        print(
            "  [{:3d}] {:30s} parentJoint={:3d} type={}".format(
                frame_id,
                str(frame.name),
                _parent_joint_id(frame),
                str(frame.type),
            )
        )

    if robot.visual_model is not None:
        print("")
        print(
            "visual geometry count: {}".format(
                len(robot.visual_model.geometryObjects)
            )
        )

    if robot.collision_model is not None:
        print(
            "collision geometry count: {}".format(
                len(robot.collision_model.geometryObjects)
            )
        )
        print(
            "collision pair count: {}".format(
                len(robot.collision_model.collisionPairs)
            )
        )

    print("======================================================")
    print("")


def load_e03_robot(
    urdf_path=None,
    description_package="elfin_description",
    urdf_relative_path="urdf/elfin3.urdf",
    flange_frame_name="elfin_end_link",
    gripper_length=0.08,
    gripper_width=0.04,
    gripper_height=0.03,
    gripper_body_frame_name="gripper_body",
    tcp_frame_name="gripper_tcp",
    use_urdf_tcp_if_available=True,
    add_virtual_gripper_if_missing=True,
    load_visual_model=True,
    load_collision_model=True,
    add_all_collision_pairs=False,
    verbose=True,
):
    """
    加载 E03 URDF，并优先使用 URDF 中的真实夹爪 TCP。

    规则：
        1. URDF 已含 tcp_frame_name：直接使用真实夹爪和真实碰撞几何；
        2. URDF 不含 TCP 且 add_virtual_gripper_if_missing=True：
           才添加临时等效长方体夹爪；
        3. 绝不在真实 URDF TCP 已存在时重复延长工具。

    对应 MATLAB：
        function robot = loadauborobot()

    参数：
        urdf_path:
            可选绝对/相对路径。为 None 时，通过 rospkg 查找
            description_package。
        description_package:
            ROS 描述包名称，默认 elfin_description。
        urdf_relative_path:
            URDF 在描述包内的相对路径。
        flange_frame_name:
            原机械臂末端法兰 frame/link 名称。
        gripper_length, gripper_width, gripper_height:
            等效长方体夹爪尺寸，单位 m。
        use_urdf_tcp_if_available:
            URDF 已存在 tcp_frame_name 时直接使用。应保持 True。
        add_virtual_gripper_if_missing:
            旧 URDF 没有 tcp_frame_name 时是否添加临时等效夹爪。
        add_all_collision_pairs:
            是否立即添加所有自碰撞组合。默认 False。
            正式项目中应结合 SRDF/允许碰撞矩阵删除相邻 link 的无效组合。
        verbose:
            是否打印 showdetails 类似信息。

    返回：
        RobotModelBundle
    """
    if collision_lib is None and (
        load_visual_model or load_collision_model
    ):
        raise ImportError(
            "Neither hppfcl nor coal can be imported. "
            "Install the Pinocchio collision Python bindings."
        )

    length = float(gripper_length)
    width = float(gripper_width)
    height = float(gripper_height)

    if length <= 0.0 or width <= 0.0 or height <= 0.0:
        raise ValueError("Gripper dimensions must all be positive.")

    resolved_urdf_path, package_dirs = _resolve_urdf(
        urdf_path,
        description_package,
        urdf_relative_path,
    )

    # MATLAB:
    #   robot = importrobot(urdfFile);
    #
    # 不传 free-flyer root joint，表示固定基座机械臂。
    model = pin.buildModelFromUrdf(resolved_urdf_path)

    # MATLAB:
    #   robot.Gravity = [0 0 -9.81];
    #
    # 使用切片原位赋值，兼容较旧的 Boost.Python 绑定。
    model.gravity.linear[:] = np.asarray(
        [0.0, 0.0, -9.81],
        dtype=float,
    )

    visual_model = None
    collision_model = None

    if load_visual_model:
        visual_model = _build_geometry_model_compat(
            model,
            resolved_urdf_path,
            pin.GeometryType.VISUAL,
            package_dirs,
        )

    if load_collision_model:
        collision_model = _build_geometry_model_compat(
            model,
            resolved_urdf_path,
            pin.GeometryType.COLLISION,
            package_dirs,
        )

    if not model.existFrame(flange_frame_name):
        raise ValueError(
            "Flange frame '{}' was not found in URDF '{}'. "
            "Check the exact link/frame name.".format(
                flange_frame_name,
                resolved_urdf_path,
            )
        )

    flange_frame_id = int(model.getFrameId(flange_frame_name))
    flange_frame = model.frames[flange_frame_id]
    parent_joint_id = _parent_joint_id(flange_frame)

    urdf_tcp_exists = bool(model.existFrame(tcp_frame_name))
    virtual_gripper_added = False

    if urdf_tcp_exists and bool(use_urdf_tcp_if_available):
        # 新 URDF 已经包含真实夹爪末端。Visual/Collision 模型也已经由
        # buildGeomFromUrdf 读入，因此这里绝不能再增加 8 cm 虚拟工具。
        tcp_source = "urdf"
        if not model.existFrame(gripper_body_frame_name):
            # 真实 URDF 不要求使用固定的 gripper_body 名称。该字段仅用于
            # 日志；TCP、FK、IK 和碰撞均由 tcp_frame_name/URDF 几何决定。
            gripper_body_frame_name = None

    else:
        if urdf_tcp_exists and not bool(use_urdf_tcp_if_available):
            raise ValueError(
                "URDF already contains TCP frame '{}', but "
                "use_urdf_tcp_if_available is False. Refusing to add a "
                "second TCP/gripper.".format(tcp_frame_name)
            )

        if not bool(add_virtual_gripper_if_missing):
            raise ValueError(
                "TCP frame '{}' is absent from URDF '{}', and virtual "
                "gripper fallback is disabled.".format(
                    tcp_frame_name, resolved_urdf_path
                )
            )

        tcp_source = "virtual_fallback"
        virtual_gripper_added = True

        # MATLAB:
        #   T_flange_gripper = trvec2tform([0 0 L/2]);
        # gripper_body 原点位于长方体中心。
        flange_M_gripper = pin.SE3(
            np.eye(3),
            np.asarray([0.0, 0.0, length / 2.0]),
        )
        joint_M_gripper = flange_frame.placement * flange_M_gripper

        gripper_frame = pin.Frame(
            gripper_body_frame_name,
            parent_joint_id,
            flange_frame_id,
            joint_M_gripper,
            _frame_type("BODY"),
        )
        gripper_body_frame_id = _add_frame_compat(
            model, gripper_frame
        )

        if visual_model is not None:
            visual_box = collision_lib.Box(width, height, length)
            visual_object = _make_geometry_object(
                "gripper_body_visual",
                parent_joint_id,
                gripper_body_frame_id,
                joint_M_gripper,
                visual_box,
            )
            visual_object.meshColor = np.asarray(
                [0.2, 0.6, 0.8, 1.0], dtype=float
            )
            visual_model.addGeometryObject(visual_object)

        if collision_model is not None:
            collision_box = collision_lib.Box(width, height, length)
            collision_object = _make_geometry_object(
                "gripper_body_collision",
                parent_joint_id,
                gripper_body_frame_id,
                joint_M_gripper,
                collision_box,
            )
            collision_model.addGeometryObject(collision_object)

        # TCP 相对法兰总平移为 L，与原 MATLAB 临时工具完全一致。
        gripper_M_tcp = pin.SE3(
            np.eye(3),
            np.asarray([0.0, 0.0, length / 2.0]),
        )
        joint_M_tcp = joint_M_gripper * gripper_M_tcp
        tcp_frame = pin.Frame(
            tcp_frame_name,
            parent_joint_id,
            gripper_body_frame_id,
            joint_M_tcp,
            _frame_type("OP_FRAME"),
        )
        _add_frame_compat(model, tcp_frame)

    # 添加完 frame 和 geometry 后再创建 Data，保证缓存尺寸正确。
    data = model.createData()

    if collision_model is not None:
        if add_all_collision_pairs:
            collision_model.addAllCollisionPairs()
        collision_data = pin.GeometryData(collision_model)
    else:
        collision_data = None

    if visual_model is not None:
        visual_data = pin.GeometryData(visual_model)
    else:
        visual_data = None

    robot = RobotModelBundle(
        model=model,
        data=data,
        collision_model=collision_model,
        collision_data=collision_data,
        visual_model=visual_model,
        visual_data=visual_data,
        urdf_path=resolved_urdf_path,
        package_dirs=package_dirs,
        flange_frame_name=flange_frame_name,
        gripper_body_frame_name=gripper_body_frame_name,
        tcp_frame_name=tcp_frame_name,
        tcp_source=tcp_source,
        virtual_gripper_added=virtual_gripper_added,
    )

    if verbose:
        print("机器人模型加载完成！")
        print("TCP名称：{}".format(tcp_frame_name))
        print("TCP来源：{}".format(tcp_source))
        print_model_details(robot)

    return robot


# 兼容原 MATLAB 文件的误命名：
# 文件名叫 loadauborobot，但实际加载的是 Elfin E03。
# 新代码应优先调用 load_e03_robot()。
load_aubo_robot = load_e03_robot
