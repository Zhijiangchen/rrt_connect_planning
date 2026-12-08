# -*- coding: utf-8 -*-
"""带细粒度时间预算的独立双向 RRT-Connect 实现。

这是独立算法文件，不修改 ``rrt_connect.py``。
"""
from __future__ import absolute_import, division, print_function
import time
import numpy as np
from .config_node import ConfigNode
from .state_validity import rrt_state_valid

_PRIMES=np.asarray([2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71],dtype=int)

def _node(x):
    if x is None:return ConfigNode()
    if isinstance(x,ConfigNode):return x.copy()
    if isinstance(x,dict):return ConfigNode.from_mapping(x)
    raise TypeError("options must be dict/ConfigNode.")

def _state(q,obstacle):
    if hasattr(obstacle,"is_state_valid"): return obstacle.is_state_valid(q)
    if hasattr(obstacle,"stateValidityCallback"):
        result=obstacle.stateValidityCallback(np.asarray(q,dtype=float)); return result if isinstance(result,tuple) else (bool(result),ConfigNode.from_mapping({"reason":"valid" if result else "invalid"}))
    return rrt_state_valid(q,obstacle)

def _dist(a,b,w):
    d=np.asarray(b)-np.asarray(a); return float(np.sqrt(np.sum(w*d*d)))

def _defaults(options,obstacle):
    o=_node(options)
    defaults={"maxPlanningTime":getattr(obstacle,"maxPlanningTime",float("inf")),"randomSeed":getattr(obstacle,"randomSeed",1),
        "storeTrees":False,"printSummary":False,"adaptivePartialExtension":True,"minimumPartialProgress":0.0,
        "guideConfigurations":np.zeros((0,len(obstacle.qMin))),"startRetractionOffsets":np.zeros((0,len(obstacle.qMin))),
        "guideSampleRate":.20,"oppositeTreeSampleRate":.08,"repairSampleRate":.25,"informedSampleRate":.25,
        "informedCorridorRadius":.25,"localTreeSampleRate":.30,"localTreeSampleRadius":.08,
        "maximumGoalBias":min(.25,max(getattr(obstacle,"goalBias",.10),2*getattr(obstacle,"goalBias",.10))),
        "repairRadius":.08,"repairQueueLimit":32,"repairsPerFailure":2,"useLowDiscrepancySampling":True,
        "adaptiveStepReduction":.65,"failurePenaltyDistance":.035,"maximumFailurePenaltyCount":12,
        "directEdgeTimePerGoal":getattr(obstacle,"directEdgeTimePerGoal",.08),"maximumDirectGoalChecks":4,
        "maximumConnectExtensionsPerSlice":5,"maximumConnectTimePerSlice":.12}
    for k,v in defaults.items():
        if not hasattr(o,k) or getattr(o,k) is None:setattr(o,k,v)
    if o.minimumPartialProgress<=0:o.minimumPartialProgress=.5*getattr(obstacle,"validationStep",.03)
    if not hasattr(o,"minimumAdaptiveStep") or o.minimumAdaptiveStep is None:o.minimumAdaptiveStep=max(2*o.minimumPartialProgress,.30*getattr(obstacle,"stepSize",.08))
    if not hasattr(o,"duplicateNodeTolerance") or o.duplicateNodeTolerance is None:o.duplicateNodeTolerance=max(1e-8,.25*o.minimumPartialProgress)
    n=len(obstacle.qMin)
    if not hasattr(o,"lowDiscrepancyShift") or o.lowDiscrepancyShift is None:
        o.lowDiscrepancyShift=np.mod((np.arange(1,n+1)*.618033988749895)+o.randomSeed*.414213562373095,1.0)
    o.guideConfigurations=np.asarray(o.guideConfigurations,dtype=float).reshape((-1,n)) if np.asarray(o.guideConfigurations).size else np.zeros((0,n))
    o.startRetractionOffsets=np.asarray(o.startRetractionOffsets,dtype=float).reshape((-1,n)) if np.asarray(o.startRetractionOffsets).size else np.zeros((0,n))
    o.lowDiscrepancyShift=np.asarray(o.lowDiscrepancyShift,dtype=float).reshape(-1)
    return o

def _normalize(obstacle,n,options):
    obstacle.qMin=np.asarray(obstacle.qMin,dtype=float).reshape(-1); obstacle.qMax=np.asarray(obstacle.qMax,dtype=float).reshape(-1)
    if obstacle.qMin.size!=n or obstacle.qMax.size!=n:raise ValueError("q limits dimension mismatch.")
    if not hasattr(obstacle,"weight"): obstacle.weight=np.asarray(getattr(obstacle,"Weight",1.0/(obstacle.qMax-obstacle.qMin)**2),dtype=float)
    obstacle.weight=np.asarray(obstacle.weight,dtype=float).reshape(-1); obstacle.Weight=obstacle.weight.copy()
    obstacle.stepSize=float(getattr(obstacle,"stepSize",.08)); obstacle.goalBias=float(getattr(obstacle,"goalBias",.10))
    obstacle.zeroDistanceTolerance=float(getattr(obstacle,"zeroDistanceTolerance",getattr(obstacle,"zeroEdgeTolerance",1e-14)))
    mjs=np.asarray(getattr(obstacle,"maxJointStep",np.deg2rad(2.0)),dtype=float).reshape(-1); obstacle.maxJointStep=np.repeat(mjs,n) if mjs.size==1 else mjs
    obstacle.validationStep=float(getattr(obstacle,"validationStep",.03)); obstacle.maxEdgeSamples=int(getattr(obstacle,"maxEdgeSamples",1000)); obstacle.maxPlanningTime=float(options.maxPlanningTime); obstacle.nq=n
    dyn=_node(getattr(obstacle,"dynamicDomain",{}));
    for k,v in {"enabled":False,"radius":.28,"shrinkFactor":.82,"minimumRadius":.08}.items():
        if not hasattr(dyn,k) or getattr(dyn,k) is None:setattr(dyn,k,v)
    dyn.enabled=bool(dyn.enabled); obstacle.dynamicDomain=dyn
    bridge=_node(getattr(obstacle,"bridgeTest",{}));
    for k,v in {"enabled":False,"period":20,"radius":.10,"attempts":1,"failureCooldownThreshold":24,"cooldownMultiplier":4}.items():
        if not hasattr(bridge,k) or getattr(bridge,k) is None:setattr(bridge,k,v)
    bridge.enabled=bool(bridge.enabled); obstacle.bridgeTest=bridge
    if np.any(obstacle.weight<=0) or obstacle.weight.size!=n:raise ValueError("weight invalid.")
    if obstacle.maxJointStep.size!=n or np.any(obstacle.maxJointStep<=0) or obstacle.stepSize<=0 or obstacle.validationStep<=0:raise ValueError("search resolution invalid.")
    guided=options.maximumGoalBias+options.guideSampleRate+options.oppositeTreeSampleRate+options.repairSampleRate+options.informedSampleRate
    if guided>1+1e-12:raise ValueError("guided sampling probabilities exceed 1.")
    return obstacle

def _tree(roots,root_type,goal_indices):
    roots=np.asarray(roots,dtype=float); roots=roots.reshape(1,-1) if roots.ndim==1 else roots
    return ConfigNode.from_mapping({"V":roots.copy(),"parent":np.full(roots.shape[0],-1,dtype=int),"E":np.zeros((0,2),dtype=int),
        "rootType":root_type,"failureCount":np.zeros(roots.shape[0],dtype=int),"domainRadius":np.full(roots.shape[0],np.inf),
        "goalIndex":np.asarray(goal_indices,dtype=int).reshape(-1) if root_type=="goal" else np.zeros(roots.shape[0],dtype=int)})

def _add(tree,q,parent):
    idx=tree.V.shape[0]; tree.V=np.vstack([tree.V,np.asarray(q,dtype=float)]); tree.parent=np.append(tree.parent,int(parent)); tree.E=np.vstack([tree.E,[parent,idx]])
    tree.failureCount=np.append(tree.failureCount,0); tree.domainRadius=np.append(tree.domainRadius,np.inf); tree.goalIndex=np.append(tree.goalIndex,tree.goalIndex[parent]); return idx

def _trace(tree,index):
    ids=[int(index)]
    while tree.parent[ids[0]]!=-1:ids.insert(0,int(tree.parent[ids[0]]))
    return tree.V[ids,:]

def _nearest(tree,q,w,penalty,max_count,dynamic=True):
    diff=tree.V-q; ds=np.sum(diff*diff*w,axis=1); score=ds+np.minimum(tree.failureCount,max_count)*(penalty**2)
    if dynamic:
        eligible=np.logical_or(~np.isfinite(tree.domainRadius),np.sqrt(ds)<=tree.domainRadius)
        if not np.any(eligible):return -1
        score[~eligible]=np.inf
    return int(np.argmin(score))

def _edge(q0,q1,obstacle,start,max_time):
    q0=np.asarray(q0); q1=np.asarray(q1); delta=q1-q0
    detail=ConfigNode.from_mapping({"numberOfCheckedStates":0,"failedAlpha":float("nan"),"failedConfiguration":np.zeros(0),"stateDetail":None,
        "reason":"","lastValidAlpha":0.0,"lastValidConfiguration":np.zeros(0),"numberOfSegments":0})
    if np.max(np.abs(delta))<=obstacle.zeroDistanceTolerance:detail.reason="zero_length_edge";return True,detail,False
    joint=int(np.max(np.ceil(np.abs(delta)/obstacle.maxJointStep))); weighted=int(np.ceil(_dist(q0,q1,obstacle.weight)/obstacle.validationStep)); segments=max(1,joint,weighted); detail.numberOfSegments=segments
    if segments>obstacle.maxEdgeSamples:detail.reason="too_many_edge_samples";return False,detail,False
    if time.time()-start>=max_time:detail.reason="time_budget_exceeded";return False,detail,True
    valid,state_detail=_state(q1,obstacle); detail.numberOfCheckedStates+=1
    if not valid:detail.failedAlpha=1.0;detail.failedConfiguration=q1.copy();detail.stateDetail=state_detail;detail.reason=str(state_detail.reason);return False,detail,False
    for k in range(1,segments):
        if time.time()-start>=max_time:detail.reason="time_budget_exceeded";return False,detail,True
        alpha=float(k)/segments; q=q0+alpha*delta; valid,state_detail=_state(q,obstacle);detail.numberOfCheckedStates+=1
        if not valid:detail.failedAlpha=alpha;detail.failedConfiguration=q.copy();detail.stateDetail=state_detail;detail.reason=str(state_detail.reason);return False,detail,False
        detail.lastValidAlpha=alpha;detail.lastValidConfiguration=q.copy()
    detail.reason="free";detail.lastValidAlpha=1.0;detail.lastValidConfiguration=q1.copy();return True,detail,False

def _radical(index,base):
    value=0.0;factor=1.0/base;integer=int(index)
    while integer>0:value+=(integer%base)*factor;integer//=base;factor/=base
    return value

def _halton(index,n,shift):
    if n>len(_PRIMES):raise ValueError("low discrepancy dimension too large.")
    return np.mod(np.asarray([_radical(index,int(_PRIMES[i])) for i in range(n)])+np.asarray(shift).reshape(-1),1.0)

def _informed(qmin,qmax,qstart,qgoal,radius,shift,index):
    n=qmin.size;rng=qmax-qmin;us=(qstart-qmin)/rng;ug=(qgoal-qmin)/rng;extra=np.mod(np.sum(shift)+.381966011250105,1.0);p=_halton(index,n+1,np.r_[shift,extra]);alpha=p[0]
    direction=2*p[1:]-1;axis=ug-us;norm2=np.sum(axis*axis)
    if norm2>1e-14:direction=direction-np.dot(direction,axis)/norm2*axis
    dn=np.linalg.norm(direction)
    if dn<=1e-12:direction=np.zeros(n);direction[int(np.argmin(np.abs(axis)))]=1;dn=1
    direction/=dn;radial=p[-1]**(1.0/max(1,n-1));cross=np.sqrt(max(0.0,1-(2*alpha-1)**2));u=(1-alpha)*us+alpha*ug+radius*radial*cross*direction
    return qmin+np.clip(u,0,1)*rng

def _sample(tree,qmin,qmax,qstart,qgoal,opposite,guides,queue,goal_bias,o,rng,index):
    draw=rng.rand();gr=o.guideSampleRate if guides.size else 0;rr=o.repairSampleRate if queue else 0
    if draw<goal_bias:
        roots=np.where(opposite.parent==-1)[0];return opposite.V[int(rng.choice(roots))].copy(),"root_bias",queue
    if draw<goal_bias+gr:return guides[rng.randint(guides.shape[0])].copy(),"guide",queue
    if draw<goal_bias+gr+o.oppositeTreeSampleRate:return opposite.V[rng.randint(opposite.V.shape[0])].copy(),"opposite_tree",queue
    if queue and draw<goal_bias+gr+o.oppositeTreeSampleRate+rr:return queue.pop(),"boundary_repair",queue
    if draw<goal_bias+gr+o.oppositeTreeSampleRate+rr+o.informedSampleRate:return _informed(qmin,qmax,qstart,qgoal,o.informedCorridorRadius,o.lowDiscrepancyShift,index),"informed_corridor",queue
    if o.useLowDiscrepancySampling:return qmin+_halton(index,qmin.size,o.lowDiscrepancyShift)*(qmax-qmin),"low_discrepancy",queue
    return qmin+rng.rand(qmin.size)*(qmax-qmin),"uniform",queue

def _local(tree,qmin,qmax,radius,rng):
    idx=rng.randint(tree.V.shape[0]);direction=2*rng.rand(qmin.size)-1;dn=np.linalg.norm(direction)
    if dn<=1e-12:direction[0]=1;dn=1
    direction/=dn;radial=rng.rand()**(1.0/qmin.size);return np.clip(tree.V[idx]+radius*radial*direction*(qmax-qmin),qmin,qmax)

def _bridge(obstacle,start,max_time,index,shift):
    report=ConfigNode.from_mapping({"attempts":0,"stateChecks":0})
    for a in range(1,int(obstacle.bridgeTest.attempts)+1):
        if time.time()-start>=max_time:return False,None,report,True
        report.attempts+=1;base=_halton(index+a,obstacle.nq,shift);d=2*_halton(index+101*a,obstacle.nq,np.mod(shift+.381966011250105,1))-1;dn=np.linalg.norm(d)
        if dn<=1e-12:continue
        d/=dn;q1=obstacle.qMin+base*(obstacle.qMax-obstacle.qMin);q2=obstacle.qMin+np.clip(base+obstacle.bridgeTest.radius*d,0,1)*(obstacle.qMax-obstacle.qMin)
        v1,_=_state(q1,obstacle);report.stateChecks+=1
        if v1:continue
        if time.time()-start>=max_time:return False,None,report,True
        v2,_=_state(q2,obstacle);report.stateChecks+=1
        if v2:continue
        mid=.5*(q1+q2);vm,_=_state(mid,obstacle);report.stateChecks+=1
        if vm:return True,mid,report,False
    return False,None,report,False

def _partial(qfrom,detail,w,min_progress):
    q=getattr(detail,"lastValidConfiguration",np.zeros(0));
    if np.asarray(q).size and _dist(qfrom,q,w)>=min_progress:return True,np.asarray(q).copy()
    return False,None

def _adaptive(step,fail,o):return max(o.minimumAdaptiveStep,step*(o.adaptiveStepReduction**min(max(0,int(fail)),o.maximumFailurePenaltyCount)))
def _duplicate(tree,q,w,tol):return bool(np.any(np.sum((tree.V-q)**2*w,axis=1)<=tol*tol))
def _restrict(tree,idx,obs):
    if obs.dynamicDomain.enabled:tree.domainRadius[idx]=max(obs.dynamicDomain.minimumRadius,tree.domainRadius[idx]*obs.dynamicDomain.shrinkFactor) if np.isfinite(tree.domainRadius[idx]) else obs.dynamicDomain.radius

def _relax(tree,idx,obs):
    if obs.dynamicDomain.enabled and np.isfinite(tree.domainRadius[idx]):
        r=tree.domainRadius[idx]/obs.dynamicDomain.shrinkFactor;tree.domainRadius[idx]=np.inf if r>=obs.dynamicDomain.radius else r

def _repairs(queue,qfrom,detail,obs,o):
    if np.asarray(getattr(detail,"failedConfiguration",np.zeros(0))).size==0:return queue
    center=np.asarray(getattr(detail,"lastValidConfiguration",qfrom)); failed=np.asarray(detail.failedConfiguration);jr=obs.qMax-obs.qMin;direction=(failed-center)/jr;dn=np.linalg.norm(direction)
    if dn<=obs.zeroDistanceTolerance:direction=(failed-qfrom)/jr;dn=np.linalg.norm(direction)
    if dn<=obs.zeroDistanceTolerance:return queue
    direction/=dn;unit=(center-obs.qMin)/jr;axes=np.argsort(np.abs(direction))
    for r in range(1,int(o.repairsPerFailure)+1):
        axis=axes[((r+1)//2-1)%axes.size];t=np.zeros_like(direction);t[axis]=1 if r%2 else -1;candidate=obs.qMin+np.clip(unit+o.repairRadius*t,0,1)*jr
        if _dist(center,candidate,obs.weight)<o.minimumPartialProgress:continue
        if queue and any(_dist(x,candidate,obs.weight)<=o.duplicateNodeTolerance for x in queue):continue
        queue.append(candidate)
    return queue[-int(o.repairQueueLimit):]

def _failure_counts():return ConfigNode.from_mapping({"selfCollision":0,"environmentCollision":0,"safetyDistanceViolation":0,"jointLimitViolation":0,"backendFailure":0,"other":0})
def _record(counts,detail):
    reason=str(getattr(detail,"reason",""));name={"self_collision":"selfCollision","environment_collision":"environmentCollision","safety_distance_violation":"safetyDistanceViolation","joint_limit_violation":"jointLimitViolation","collision_backend_failed":"backendFailure","collision_backend_exception":"backendFailure"}.get(reason,"other");setattr(counts,name,int(getattr(counts,name))+1)

def _final(info,g1,g2,path,status,obs,o,start,qs=None,qg=None):
    qs=[] if qs is None else qs;qg=[] if qg is None else qg;st,gt=(g1,g2) if g1.rootType=="start" else (g2,g1);info.searchTime=time.time()-start;info.startTreeNodes=st.V.shape[0];info.goalTreeNodes=gt.V.shape[0];info.totalTreeNodes=info.startTreeNodes+info.goalTreeNodes
    if info.startTreeNodes*info.goalTreeNodes<=40000:
        best=np.inf
        for q in st.V:best=min(best,float(np.min(np.sqrt(np.sum((gt.V-q)**2*obs.weight,axis=1)))))
        info.minimumTreeDistance=best;info.minimumTreeDistanceIsExact=True
    else:info.minimumTreeDistanceIsExact=False
    info.startTreeExtent=float(np.max(np.sqrt(np.sum((st.V-st.V[0])**2*obs.weight,axis=1))));info.goalTreeExtent=float(np.max(np.sqrt(np.sum((gt.V-gt.V[0])**2*obs.weight,axis=1))))
    info.repairQueueRemaining=len(qs)+len(qg);info.dynamicDomainRestrictedNodes=int(np.count_nonzero(np.isfinite(st.domainRadius))+np.count_nonzero(np.isfinite(gt.domainRadius)))
    info.pathNodeCount=path.shape[0] if status else 0;info.pathLength=float(np.sum(np.sqrt(np.sum(np.diff(path,axis=0)**2*obs.weight,axis=1)))) if status and path.shape[0]>1 else (0.0 if status else np.inf)
    if o.storeTrees:info.GStart=st;info.GGoal=gt
    return info

def rrt_planning_budgeted(q_start,q_goal,obstacle,max_iterations,options=None):
    q_start=np.asarray(q_start,dtype=float).reshape(-1);goals=np.asarray(q_goal,dtype=float);goals=goals.reshape(1,-1) if goals.ndim==1 else goals
    if goals.ndim!=2 or goals.shape[0]==0 or goals.shape[1]!=q_start.size:raise ValueError("q_goal must be non-empty M x nq.")
    if int(max_iterations)<1:raise ValueError("max_iterations must be positive.")
    o=_defaults(options,obstacle);obs=_normalize(obstacle,q_start.size,o);rng=np.random.RandomState(int(o.randomSeed));start=time.time();path=np.zeros((0,q_start.size));status=False
    info=ConfigNode.from_mapping({"iterations":0,"searchTime":0.0,"stateChecks":0,"edgeChecks":0,"directEdgeTimeouts":0,"pathNodeCount":0,"pathLength":np.inf,"failureReason":"","timedOut":False,
        "startTreeNodes":0,"goalTreeNodes":0,"totalTreeNodes":0,"GStart":None,"GGoal":None,"startDetail":None,"goalDetail":None,"goalDetails":[],"connectedGoalIndex":float("nan"),"connectedGoalCandidatePythonIndex":float("nan"),
        "numberOfGoalRoots":goals.shape[0],"lastEdgeDetail":None,"fullExtensionsAccepted":0,"partialExtensionsAccepted":0,"connectNodesAccepted":0,"connectSliceYields":0,"maximumConnectExtensionsObserved":0,
        "rootBiasSamples":0,"guideSamples":0,"oppositeTreeSamples":0,"uniformSamples":0,"validGuideCount":0,"ignoredGuideCount":0,"boundaryRepairSamples":0,"boundaryBridgeSamples":0,
        "trueBridgeAttempts":0,"trueBridgeSamples":0,"bridgeCooldownActivations":0,"bridgeEffectivePeriod":int(obs.bridgeTest.period),"dynamicDomainRejectedSamples":0,"dynamicDomainRestrictedNodes":0,
        "informedSamples":0,"localTreeSamples":0,"startRetractionNodes":0,"lowDiscrepancySamples":0,"adaptiveStepReductions":0,"duplicateNodesRejected":0,"minimumTreeDistance":np.inf,
        "minimumTreeDistanceIsExact":False,"startTreeExtent":0.0,"goalTreeExtent":0.0,"repairQueueRemaining":0,"edgeFailureCounts":_failure_counts()})
    sv,sd=_state(q_start,obs);info.stateChecks+=1;info.startDetail=sd
    if not sv:info.failureReason="起点无效：{}".format(sd.reason);info.searchTime=time.time()-start;return False,path,info
    original=np.arange(goals.shape[0]);valid=[];details=[]
    for i,g in enumerate(goals):v,d=_state(g,obs);info.stateChecks+=1;details.append(d);valid.append(v)
    info.goalDetails=details;info.goalDetail=details[0]
    if not any(valid):info.failureReason="全部终点无效：{}".format(details[0].reason);info.searchTime=time.time()-start;return False,path,info
    mask=np.asarray(valid,dtype=bool);goals=goals[mask];original=original[mask];info.numberOfGoalRoots=goals.shape[0]
    g1=_tree(q_start,"start",[0]);g2=_tree(goals,"goal",original+1);qs=[];qg=[];info.minimumTreeDistance=float(np.min(np.sqrt(np.sum((goals-q_start)**2*obs.weight,axis=1))));info.minimumTreeDistanceIsExact=True
    # start retraction chain
    for offset in o.startRetractionOffsets:
        if time.time()-start>=o.maxPlanningTime:info.failureReason="验证起点脱困链时超过RRT时间预算。";info.timedOut=True;return False,path,_final(info,g1,g2,path,False,obs,o,start,qs,qg)
        cand=np.clip(q_start+offset,obs.qMin,obs.qMax);qfrom=g1.V[-1]
        if _dist(qfrom,cand,obs.weight)<=obs.zeroDistanceTolerance:continue
        free,detail,to=_edge(qfrom,cand,obs,start,o.maxPlanningTime);info.edgeChecks+=1;info.stateChecks+=detail.numberOfCheckedStates
        if to or not free:return False,path,_final(info,g1,g2,path,False,obs,o,start,qs,qg)
        _add(g1,cand,g1.V.shape[0]-1);info.startRetractionNodes+=1
    # guides
    guides=[]
    for q in np.unique(o.guideConfigurations,axis=0) if o.guideConfigurations.size else []:
        if time.time()-start>=o.maxPlanningTime:info.failureReason="验证RRT引导构型时超过时间预算";info.timedOut=True;return False,path,_final(info,g1,g2,path,False,obs,o,start,qs,qg)
        if _dist(q,q_start,obs.weight)<=obs.zeroDistanceTolerance or np.any([_dist(q,g,obs.weight)<=obs.zeroDistanceTolerance for g in goals]):info.ignoredGuideCount+=1;continue
        v,_=_state(q,obs);info.stateChecks+=1
        if v:guides.append(q)
        else:info.ignoredGuideCount+=1
    guides=np.asarray(guides,dtype=float).reshape((-1,q_start.size)) if guides else np.zeros((0,q_start.size));info.validGuideCount=guides.shape[0]
    direct=np.argsort(np.sqrt(np.sum((goals-q_start)**2*obs.weight,axis=1)))[:int(o.maximumDirectGoalChecks)]
    for gi in direct:
        deadline=min(o.maxPlanningTime,(time.time()-start)+o.directEdgeTimePerGoal);free,detail,to=_edge(q_start,goals[gi],obs,start,deadline);info.edgeChecks+=1;info.stateChecks+=detail.numberOfCheckedStates;info.lastEdgeDetail=detail
        if to:
            if time.time()-start>=o.maxPlanningTime:info.failureReason="多目标直接边检查期间超过RRT时间预算";info.timedOut=True;return False,path,_final(info,g1,g2,path,False,obs,o,start,qs,qg)
            info.directEdgeTimeouts+=1;continue
        if free:
            path=np.vstack([q_start,goals[gi]]);status=True;info.connectedGoalCandidatePythonIndex=int(original[gi]);info.connectedGoalIndex=int(original[gi]+1);return True,path,_final(info,g1,g2,path,True,obs,o,start,qs,qg)
        _record(info.edgeFailureCounts,detail)
    bridge_fail=0;bridge_mult=1
    for iteration in range(1,int(max_iterations)+1):
        info.iterations=iteration
        if time.time()-start>=o.maxPlanningTime:info.failureReason="超过RRT时间预算";info.timedOut=True;break
        active=qs if g1.rootType=="start" else qg;opposite=qg if g1.rootType=="start" else qs
        progress=min(1,max(0,(time.time()-start)/max(o.maxPlanningTime,np.finfo(float).eps)));goal_bias=obs.goalBias+(o.maximumGoalBias-obs.goalBias)*np.sqrt(progress);goal=goals[(iteration-1)%goals.shape[0]]
        accepted=False;sample_type="";period=int(obs.bridgeTest.period)*bridge_mult;info.bridgeEffectivePeriod=period
        if obs.bridgeTest.enabled and iteration%period==0:
            accepted,qrand,br,to=_bridge(obs,start,o.maxPlanningTime,iteration,o.lowDiscrepancyShift);info.trueBridgeAttempts+=br.attempts;info.stateChecks+=br.stateChecks
            if to:info.failureReason="Bridge-test期间超过RRT时间预算";info.timedOut=True;break
            if accepted:sample_type="true_bridge";info.trueBridgeSamples+=1;bridge_fail=0;bridge_mult=1
            else:
                bridge_fail+=br.attempts
                if bridge_fail>=obs.bridgeTest.failureCooldownThreshold and bridge_mult==1:bridge_mult=int(obs.bridgeTest.cooldownMultiplier);info.bridgeCooldownActivations+=1
        if not accepted and rng.rand()<o.localTreeSampleRate:qrand=_local(g1,obs.qMin,obs.qMax,o.localTreeSampleRadius,rng);sample_type="local_tree"
        elif not accepted:qrand,sample_type,active=_sample(g1,obs.qMin,obs.qMax,q_start,goal,g2,guides,active,goal_bias,o,rng,iteration)
        if g1.rootType=="start":qs=active
        else:qg=active
        field={"root_bias":"rootBiasSamples","guide":"guideSamples","opposite_tree":"oppositeTreeSamples","boundary_repair":"boundaryRepairSamples","informed_corridor":"informedSamples","local_tree":"localTreeSamples","low_discrepancy":"lowDiscrepancySamples"}.get(sample_type,"uniformSamples");setattr(info,field,int(getattr(info,field))+1)
        ni=_nearest(g1,qrand,obs.weight,o.failurePenaltyDistance,o.maximumFailurePenaltyCount,True)
        if ni<0:info.dynamicDomainRejectedSamples+=1;g1,g2=(g2,g1) if g2.V.shape[0]<g1.V.shape[0] else (g1,g2);continue
        qnearest=g1.V[ni];local_step=_adaptive(obs.stepSize,g1.failureCount[ni],o)
        if local_step<obs.stepSize:info.adaptiveStepReductions+=1
        d=_dist(qnearest,qrand,obs.weight);qnew=qrand.copy() if d<=local_step else qnearest+(local_step/d)*(qrand-qnearest)
        if _dist(qnearest,qnew,obs.weight)<=obs.zeroDistanceTolerance:continue
        free,detail,to=_edge(qnearest,qnew,obs,start,o.maxPlanningTime);info.edgeChecks+=1;info.stateChecks+=detail.numberOfCheckedStates;info.lastEdgeDetail=detail
        if to:info.failureReason="扩展第一棵树时超过RRT时间预算";info.timedOut=True;break
        partial=False
        if not free:
            g1.failureCount[ni]+=1;_restrict(g1,ni,obs);_record(info.edgeFailureCounts,detail)
            if g1.rootType=="start":qs=_repairs(qs,qnearest,detail,obs,o)
            else:qg=_repairs(qg,qnearest,detail,obs,o)
        else:g1.failureCount[ni]=max(0,g1.failureCount[ni]-1);_relax(g1,ni,obs)
        if not free and o.adaptivePartialExtension:partial,qnew=_partial(qnearest,detail,obs.weight,o.minimumPartialProgress)
        if not free and not partial:
            if g2.V.shape[0]<g1.V.shape[0]:g1,g2=g2,g1
            continue
        if _duplicate(g1,qnew,obs.weight,o.duplicateNodeTolerance):info.duplicateNodesRejected+=1;continue
        new1=_add(g1,qnew,ni);info.partialExtensionsAccepted+=int(partial);info.fullExtensionsAccepted+=int(not partial)
        ni2=_nearest(g2,qnew,obs.weight,o.failurePenaltyDistance,o.maximumFailurePenaltyCount,False);qcur=g2.V[ni2].copy();conn=ni2;info.minimumTreeDistance=min(info.minimumTreeDistance,_dist(qcur,qnew,obs.weight));reached=_dist(qcur,qnew,obs.weight)<=obs.zeroDistanceTolerance;slice_start=time.time();extensions=0
        while not reached:
            if time.time()-start>=o.maxPlanningTime:info.failureReason="贪婪Connect阶段超过RRT时间预算";info.timedOut=True;break
            if extensions>=o.maximumConnectExtensionsPerSlice or time.time()-slice_start>=o.maximumConnectTimePerSlice:info.connectSliceYields+=1;break
            step=_adaptive(obs.stepSize,g2.failureCount[conn],o);d=_dist(qcur,qnew,obs.weight);qnext=qnew.copy() if d<=step else qcur+(step/d)*(qnew-qcur)
            if _dist(qcur,qnext,obs.weight)<=obs.zeroDistanceTolerance:break
            cf,cd,to=_edge(qcur,qnext,obs,start,o.maxPlanningTime);info.edgeChecks+=1;info.stateChecks+=cd.numberOfCheckedStates;info.lastEdgeDetail=cd
            if to:info.failureReason="贪婪Connect边检查期间超过RRT时间预算";info.timedOut=True;break
            if not cf:
                g2.failureCount[conn]+=1;_restrict(g2,conn,obs);_record(info.edgeFailureCounts,cd)
                if g2.rootType=="start":qs=_repairs(qs,qcur,cd,obs,o)
                else:qg=_repairs(qg,qcur,cd,obs,o)
                pc,qp=_partial(qcur,cd,obs.weight,o.minimumPartialProgress) if o.adaptivePartialExtension else (False,None)
                if pc and not _duplicate(g2,qp,obs.weight,o.duplicateNodeTolerance):conn=_add(g2,qp,conn);info.partialExtensionsAccepted+=1;info.connectNodesAccepted+=1;qcur=qp
                break
            g2.failureCount[conn]=max(0,g2.failureCount[conn]-1);_relax(g2,conn,obs)
            if _duplicate(g2,qnext,obs.weight,o.duplicateNodeTolerance):info.duplicateNodesRejected+=1;break
            conn=_add(g2,qnext,conn);info.fullExtensionsAccepted+=1;info.connectNodesAccepted+=1;extensions+=1;info.maximumConnectExtensionsObserved=max(info.maximumConnectExtensionsObserved,extensions);qcur=qnext;info.minimumTreeDistance=min(info.minimumTreeDistance,_dist(qcur,qnew,obs.weight));reached=_dist(qcur,qnew,obs.weight)<=obs.zeroDistanceTolerance
        if info.timedOut:break
        if reached:
            p1=_trace(g1,new1);p2=_trace(g2,conn)
            if g1.rootType=="start":path=np.vstack([p1,np.flipud(p2[:-1])]);goal_index=int(g2.goalIndex[conn])
            else:path=np.vstack([p2,np.flipud(p1[:-1])]);goal_index=int(g1.goalIndex[new1])
            status=True;info.failureReason="";info.connectedGoalIndex=goal_index;info.connectedGoalCandidatePythonIndex=goal_index-1;break
        if g2.V.shape[0]<g1.V.shape[0]:g1,g2=g2,g1
    if not status and not info.failureReason:info.failureReason="达到最大迭代次数，仍未找到候选路径"
    info=_final(info,g1,g2,path,status,obs,o,start,qs,qg)
    if o.printSummary:print("RRT-Connect：成功={}，迭代={}，状态检查={}，耗时={:.3f} s".format(int(status),info.iterations,info.stateChecks,info.searchTime))
    return status,path,info

RRT_planning_budgeted = rrt_planning_budgeted
