# -*- coding: utf-8 -*-
"""将时间参数化轨迹按固定控制周期重采样。"""
from __future__ import absolute_import, division, print_function
import datetime, os
import numpy as np
from .config_node import ConfigNode
from .path_validation import rrt_validate_path


def _get(obj, name, default=None):
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


def _as_node(options):
    if options is None: return ConfigNode()
    if isinstance(options, ConfigNode): return options.copy()
    if isinstance(options, dict): return ConfigNode.from_mapping(options)
    raise TypeError("options must be dict/ConfigNode.")


def _normalize_arrays(traj):
    time = np.asarray(_get(traj, "time"), dtype=float).reshape(-1)
    position = np.asarray(_get(traj, "position"), dtype=float)
    velocity = np.asarray(_get(traj, "velocity"), dtype=float)
    acceleration = np.asarray(_get(traj, "acceleration"), dtype=float)
    if time.size < 2 or not np.all(np.isfinite(time)) or np.any(np.diff(time) <= 0):
        raise ValueError("trajectory.time must contain at least two finite increasing values.")
    if position.ndim != 2 or velocity.ndim != 2 or acceleration.ndim != 2:
        raise ValueError("position/velocity/acceleration must be 2-D.")
    transposed = False
    if position.shape[0] != time.size and position.shape[1] == time.size:
        position, velocity, acceleration = position.T, velocity.T, acceleration.T
        transposed = True
    if position.shape[0] != time.size or velocity.shape != position.shape or acceleration.shape != position.shape:
        raise ValueError("time and trajectory array dimensions are inconsistent.")
    if not (np.all(np.isfinite(position)) and np.all(np.isfinite(velocity)) and np.all(np.isfinite(acceleration))):
        raise ValueError("trajectory arrays contain NaN/Inf.")
    return time, position, velocity, acceleration, transposed


def _expand(value, n):
    arr = np.asarray(value, dtype=float).reshape(-1)
    return np.repeat(arr, n) if arr.size == 1 else arr


def _defaults(options, cfg, obstacle, n, source_time):
    options = _as_node(options)
    defaults = {
        "sampleTime": _get(cfg, "controlPeriod", 0.01),
        "outputFile": os.path.join(os.getcwd(), "aubo_i5_toppra_control_reference.mat"),
        "saveOutput": True, "checkCollision": obstacle is not None,
        "collisionTimeBudget": float("inf"), "failOnInvalid": True,
        "velocityLimits": _get(cfg, "qdPlanMax", _get(cfg, "qdMax", np.full(n, np.inf))),
        "accelerationLimits": _get(cfg, "qddSoftMax", np.full(n, np.inf)),
        "positionLowerLimits": _get(cfg, "qPlanMin", _get(cfg, "qMin", np.full(n, -np.inf))),
        "positionUpperLimits": _get(cfg, "qPlanMax", _get(cfg, "qMax", np.full(n, np.inf))),
        "feasibilityTolerance": 5e-3, "boundaryTolerance": 1e-6,
        "timeGridTolerance": max(1e-10, 1e-8 * max(source_time[-1] - source_time[0], 1.0)),
        "printSummary": True,
    }
    for k,v in defaults.items():
        if not hasattr(options,k) or getattr(options,k) is None: setattr(options,k,v)
    for k in ("velocityLimits","accelerationLimits","positionLowerLimits","positionUpperLimits"):
        setattr(options,k,_expand(getattr(options,k),n))
    if float(options.sampleTime) <= 0 or float(options.collisionTimeBudget) <= 0: raise ValueError("sample/collision time must be positive.")
    if any(getattr(options,k).size != n for k in ("velocityLimits","accelerationLimits","positionLowerLimits","positionUpperLimits")):
        raise ValueError("all limits must have one value per joint.")
    if np.any(options.positionLowerLimits >= options.positionUpperLimits): raise ValueError("position lower limits must be less than upper limits.")
    if bool(options.checkCollision) and obstacle is None: raise ValueError("obstacle is required when collision checking is enabled.")
    return options


def _quintic(source_time, q, dq, ddq, query):
    nq=q.shape[1]; out_q=np.zeros((query.size,nq)); out_dq=np.zeros_like(out_q); out_ddq=np.zeros_like(out_q); assigned=np.zeros(query.size,dtype=bool)
    for i in range(source_time.size-1):
        t0,t1=source_time[i],source_time[i+1]; h=t1-t0
        mask=(query>=t0)&(query<(t1 if i<source_time.size-2 else t1+np.finfo(float).eps))
        if not np.any(mask): continue
        u=((query[mask]-t0)/h).reshape(-1,1)
        q0,q1=q[i],q[i+1]; v0,v1=dq[i],dq[i+1]; a0,a1=ddq[i],ddq[i+1]
        delta=q1-q0; sv0=h*v0; sv1=h*v1; sa0=h*h*a0; sa1=h*h*a1
        c0=q0; c1=sv0; c2=.5*sa0
        c3=10*delta-6*sv0-4*sv1-1.5*sa0+.5*sa1
        c4=-15*delta+8*sv0+7*sv1+1.5*sa0-sa1
        c5=6*delta-3*sv0-3*sv1-.5*sa0+.5*sa1
        u2,u3,u4,u5=u*u,u*u*u,u*u*u*u,u*u*u*u*u
        out_q[mask]=c0+u*c1+u2*c2+u3*c3+u4*c4+u5*c5
        out_dq[mask]=(c1+2*u*c2+3*u2*c3+4*u3*c4+5*u4*c5)/h
        out_ddq[mask]=(2*c2+6*u*c3+12*u2*c4+20*u3*c5)/(h*h)
        assigned[mask]=True
    if not np.all(assigned): raise RuntimeError("uniform query time is not covered by source intervals.")
    return out_q,out_dq,out_ddq


def _uniform(time, sample, tol):
    steps=np.diff(time); return bool(steps.size and np.max(np.abs(steps-sample))<=tol)


def _evaluate(traj, source_q, source_dq, cfg, obstacle, options):
    max_v=np.max(np.abs(traj.velocity),axis=0); max_a=np.max(np.abs(traj.acceleration),axis=0)
    vr=max_v/options.velocityLimits; ar=max_a/options.accelerationLimits
    low_margin=np.min(traj.position-options.positionLowerLimits,axis=0)
    high_margin=np.min(options.positionUpperLimits-traj.position,axis=0)
    pos_ok=bool(np.all(low_margin>=-options.boundaryTolerance) and np.all(high_margin>=-options.boundaryTolerance))
    vel_ok=bool(np.max(vr)<=1+options.feasibilityTolerance); acc_ok=bool(np.max(ar)<=1+options.feasibilityTolerance)
    spe=float(np.max(np.abs(traj.position[0]-source_q[0]))); gpe=float(np.max(np.abs(traj.position[-1]-source_q[-1])))
    sve=float(np.max(np.abs(traj.velocity[0]-source_dq[0]))); gve=float(np.max(np.abs(traj.velocity[-1]-source_dq[-1])))
    svm=float(np.max(np.abs(traj.velocity[0]))); gvm=float(np.max(np.abs(traj.velocity[-1])))
    boundary=bool(max(spe,gpe,sve,gve,svm,gvm)<=options.boundaryTolerance)
    collision=True; collision_report=ConfigNode.from_mapping({"reason":"collision_check_disabled"})
    if options.checkCollision: collision,collision_report=rrt_validate_path(traj.position,obstacle,options.collisionTimeBudget)
    uniform=_uniform(traj.time,options.sampleTime,options.timeGridTolerance)
    feasible=bool(uniform and pos_ok and vel_ok and acc_ok and collision and boundary)
    return ConfigNode.from_mapping({
        "isUniformTime":uniform,"positionFeasible":pos_ok,"velocityFeasible":vel_ok,"accelerationFeasible":acc_ok,
        "collisionFree":bool(collision),"boundaryConditionsSatisfied":boundary,"isFeasible":feasible,
        "maximumVelocityPerJoint":max_v,"maximumAccelerationPerJoint":max_a,"velocityRatioPerJoint":vr,
        "accelerationRatioPerJoint":ar,"maximumVelocityRatio":float(np.max(vr)),"maximumAccelerationRatio":float(np.max(ar)),
        "positionLowerMarginPerJoint":low_margin,"positionUpperMarginPerJoint":high_margin,"collisionReport":collision_report,
        "startPositionError":spe,"goalPositionError":gpe,"startVelocityError":sve,"goalVelocityError":gve,
        "startVelocityMagnitude":svm,"goalVelocityMagnitude":gvm,"configurationJointCount":int(_get(cfg,"nq",traj.position.shape[1])),
        "validationMessage": "均匀控制轨迹通过时间、位置、速度、加速度、碰撞和边界复检。" if feasible else
            "均匀控制轨迹复检失败：uniform={}, position={}, velocity={}, acceleration={}, collision={}, boundary={}。".format(int(uniform),int(pos_ok),int(vel_ok),int(acc_ok),int(collision),int(boundary)),
    })


def _reference(name,time,data):
    return ConfigNode.from_mapping({"Name":name,"time":time.copy(),"data":data.copy()})


def resample_toppra_for_control(toppra_trajectory, cfg, obstacle=None, options=None):
    source_time,q,dq,ddq,transposed=_normalize_arrays(toppra_trajectory)
    n=q.shape[1]
    if hasattr(cfg,"nq") and int(cfg.nq)!=n: raise ValueError("trajectory joint count differs from cfg.nq.")
    options=_defaults(options,cfg,obstacle,n,source_time)
    start=float(source_time[0]); source_time=source_time-start; duration=float(source_time[-1])
    intervals=int(round(duration/options.sampleTime)); alignment=abs(duration-intervals*options.sampleTime)
    if intervals<1 or alignment>options.timeGridTolerance: raise ValueError("trajectory duration is not an integer multiple of sampleTime.")
    uniform_time=np.arange(intervals+1,dtype=float)*options.sampleTime; uniform_time[-1]=duration
    reuse=source_time.size==uniform_time.size and np.max(np.abs(source_time-uniform_time))<=options.timeGridTolerance
    uq,udq,uddq=(q.copy(),dq.copy(),ddq.copy()) if reuse else _quintic(source_time,q,dq,ddq,uniform_time)
    uq[0],uq[-1]=q[0],q[-1]; udq[0],udq[-1]=dq[0],dq[-1]; uddq[0],uddq[-1]=ddq[0],ddq[-1]
    joint_names=list(_get(toppra_trajectory,"jointNames",_get(cfg,"jointNames",["joint_{}".format(i+1) for i in range(n)])))
    control=ConfigNode.from_mapping({"time":uniform_time,"position":uq,"velocity":udq,"acceleration":uddq,
        "q":uq,"dq":udq,"ddq":uddq,"sampleTime":float(options.sampleTime),"actualTime":duration,
        "isUniformTime":_uniform(uniform_time,options.sampleTime,options.timeGridTolerance),"jointNames":joint_names,
        "source":"uniform control resampling of parameterized trajectory"})
    simulink=ConfigNode.from_mapping({"qDesiredRef":_reference("qDesiredRef",uniform_time,uq),
        "dqDesiredRef":_reference("dqDesiredRef",uniform_time,udq),"ddqDesiredRef":_reference("ddqDesiredRef",uniform_time,uddq)})
    report=_evaluate(control,q,dq,cfg,obstacle,options)
    report.sourceSampleCount=source_time.size; report.controlSampleCount=uniform_time.size; report.sourceStartTime=start
    report.sourceDuration=duration; report.requestedSampleTime=float(options.sampleTime); report.timeAlignmentError=float(alignment)
    report.inputWasTransposed=bool(transposed); report.sourceGridReused=bool(reuse)
    report.interpolationMethod="exact source-grid reuse" if reuse else "piecewise quintic Hermite using q, dq and ddq"
    report.outputFile=""
    if options.failOnInvalid and not report.isFeasible: raise RuntimeError(report.validationMessage)
    if options.saveOutput:
        output_file=os.path.abspath(os.path.expanduser(str(options.outputFile)))
        if not os.path.isdir(os.path.dirname(output_file) or os.getcwd()): raise ValueError("output directory does not exist.")
        try:
            from scipy.io import savemat
        except ImportError:
            raise ImportError("scipy is required when saveOutput=True.")
        matrix=np.column_stack([uniform_time,uq,udq,uddq])
        columns=["time"]+["q_{}".format(x) for x in joint_names]+["dq_{}".format(x) for x in joint_names]+["ddq_{}".format(x) for x in joint_names]
        savemat(output_file,{"controlTrajectory":control.to_dict(),"resampleReport":report.to_dict(),
            "qDesiredRef":simulink.qDesiredRef.to_dict(),"dqDesiredRef":simulink.dqDesiredRef.to_dict(),"ddqDesiredRef":simulink.ddqDesiredRef.to_dict(),
            "referenceMatrix":matrix,"referenceColumnNames":np.asarray(columns,dtype=object),
            "metadata":{"units":{"time":"s","position":"rad","velocity":"rad/s","acceleration":"rad/s^2"},
                "generatedBy":"resample_toppra_for_control","generatedAt":datetime.datetime.now().isoformat(),"sourceTrajectory":"parameterized_trajectory"}})
        report.outputFile=output_file
    if options.printSummary:
        print("\n------------ 均匀控制轨迹输出 ------------")
        print("控制周期：{:.6f} s（{:.2f} Hz）".format(options.sampleTime,1.0/options.sampleTime))
        print("轨迹总时间：{:.6f} s".format(duration)); print("原时间参数化点数：{}".format(source_time.size))
        print("均匀控制点数：{}".format(uniform_time.size)); print("时间采样是否均匀：{}".format(int(control.isUniformTime)))
        print("最大速度限制占比：{:.4f}".format(report.maximumVelocityRatio)); print("最大加速度限制占比：{:.4f}".format(report.maximumAccelerationRatio))
        print("最终均匀轨迹综合可行：{}".format(int(report.isFeasible))); print("------------------------------------------")
    return control,report,simulink

resampleToppraForControl = resample_toppra_for_control
