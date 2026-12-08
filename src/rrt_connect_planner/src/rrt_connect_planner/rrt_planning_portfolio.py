# -*- coding: utf-8 -*-
"""独立多进程 RRT portfolio，不修改预算型或普通 RRT。"""
from __future__ import absolute_import, division, print_function
import copy,pickle,time
import numpy as np
from .config_node import ConfigNode
from .path_validation import rrt_validate_path
from .prepare_rrt_parallel_pool import get_rrt_parallel_pool
from .rrt_planning_budgeted import rrt_planning_budgeted
try:
    from concurrent.futures import wait,FIRST_COMPLETED
except ImportError:
    wait=FIRST_COMPLETED=None

def _copy_obstacle(obstacle):
    result=copy.copy(obstacle)
    for name in ("dynamicDomain","bridgeTest"):
        if hasattr(result,name):setattr(result,name,getattr(result,name).copy())
    return result

def _specialize(obstacle,options,index):
    obs=_copy_obstacle(obstacle);opt=options.copy();mode=1+(index%4)
    if mode==2:
        obs.stepSize=min(obs.stepSize,.085);obs.dynamicDomain.enabled=False;obs.bridgeTest.enabled=False;opt.maximumGoalBias=.08;opt.oppositeTreeSampleRate=.05;opt.repairSampleRate=.05;opt.informedSampleRate=.03;opt.localTreeSampleRate=.05
    elif mode==3:
        obs.stepSize=min(obs.stepSize,.055);opt.minimumAdaptiveStep=min(opt.minimumAdaptiveStep,.018);obs.dynamicDomain.enabled=True;obs.bridgeTest.enabled=False;opt.repairSampleRate=.16;opt.localTreeSampleRate=.18
    elif mode==4:
        obs.stepSize=min(obs.stepSize,.075);obs.dynamicDomain.enabled=False;obs.bridgeTest.enabled=True;opt.maximumGoalBias=.08;opt.oppositeTreeSampleRate=.06;opt.repairSampleRate=.08;opt.informedSampleRate=.04;opt.localTreeSampleRate=.06
    return obs,opt

def _worker(args):return rrt_planning_budgeted(*args)
def _trace(tree,index):
    ids=[int(index)]
    while int(tree.parent[ids[0]])!=-1:ids.insert(0,int(tree.parent[ids[0]]))
    return tree.V[ids,:]
def _scalar(info,name,fallback):
    value=getattr(info,name,fallback)
    try:return float(value) if np.isfinite(value) else fallback
    except Exception:return fallback

def _stitch(infos,obstacle,budget,max_candidates):
    start=time.time();report=ConfigNode.from_mapping({"success":False,"failureReason":"portfolio_forest_stitch_failed","connectedGoalIndex":float("nan"),"connectedGoalCandidatePythonIndex":float("nan"),"checkedCandidates":0,"candidateCount":0,"searchTime":0.0,"portfolioFusion":{}});path=np.zeros((0,len(obstacle.qMin)))
    starts=[];goals=[]
    for info in infos:
        if info is not None and getattr(info,"GStart",None) is not None and getattr(info,"GGoal",None) is not None:starts.append(info.GStart);goals.append(info.GGoal)
    if not starts or not goals or budget<=0:report.searchTime=time.time()-start;return False,path,report
    w=np.asarray(getattr(obstacle,"weight",obstacle.Weight),dtype=float);c=[]
    for si,st in enumerate(starts):
        for gi,gt in enumerate(goals):
            for sn,q in enumerate(st.V):
                d=np.sqrt(np.sum((gt.V-q)**2*w,axis=1));gn=int(np.argmin(d));c.append((float(d[gn]),si,sn,gi,gn))
    c=sorted(c,key=lambda x:x[0])[:int(max_candidates)];report.candidateCount=len(c)
    for idx,item in enumerate(c,1):
        remaining=budget-(time.time()-start)
        if remaining<=0:break
        dist,si,sn,gi,gn=item;report.checkedCandidates=idx;st,gt=starts[si],goals[gi]
        free,_=rrt_validate_path(np.vstack([st.V[sn],gt.V[gn]]),obstacle,min(remaining,.20))
        if not free:continue
        path=np.vstack([_trace(st,sn),np.flipud(_trace(gt,gn))]);report.success=True;report.failureReason="";report.connectedGoalIndex=int(gt.goalIndex[gn]);report.connectedGoalCandidatePythonIndex=report.connectedGoalIndex-1;report.startTreeNodes=st.V.shape[0];report.goalTreeNodes=gt.V.shape[0];report.totalTreeNodes=st.V.shape[0]+gt.V.shape[0];report.minimumTreeDistance=dist;report.portfolioFusion=ConfigNode.from_mapping({"used":True,"connectorDistance":dist,"checkedCandidates":idx});break
    report.searchTime=time.time()-start;return bool(report.success),path,report

def _attach(info,parallel,workers,seeds,status):
    info.portfolioEnabled=workers>1;info.portfolioParallelUsed=bool(parallel);info.portfolioWorkerCount=int(workers);info.portfolioSeeds=np.asarray(seeds,dtype=int);info.portfolioSuccess=bool(status)
    if not hasattr(info,"portfolioWinner"):info.portfolioWinner=int(bool(status))
    return info

def rrt_planning_portfolio(q_start,q_goal,obstacle,max_iterations,options):
    workers=max(1,int(np.floor(options.portfolioWorkerCount)));start=time.time();executor,count=get_rrt_parallel_pool();ready=bool(options.useParallelPortfolio and executor is not None and count>=workers and wait is not None)
    if not ready or workers==1:
        status,path,base=rrt_planning_budgeted(q_start,q_goal,obstacle,max_iterations,options);info=_attach(base,False,1,[options.randomSeed],status);info.portfolioFallbackReason="pool_not_ready_or_single_worker";return status,path,info
    seeds=[int(options.randomSeed+options.portfolioSeedStride*i) for i in range(workers)];futures=[]
    try:
        # ProcessPoolExecutor always pickles task payload; test before online search.
        pickle.dumps((q_start,q_goal,obstacle,max_iterations,options))
        for i in range(workers):
            opt=options.copy();opt.randomSeed=seeds[i];opt.storeTrees=True;opt.maxPlanningTime=max(.05,options.maxPlanningTime-options.portfolioFusionTime);obs,opt=_specialize(obstacle,opt,i);futures.append(executor.submit(_worker,(q_start,q_goal,obs,max_iterations,opt)))
    except Exception as exc:
        status,path,base=rrt_planning_budgeted(q_start,q_goal,obstacle,max_iterations,options);info=_attach(base,False,1,[options.randomSeed],status);info.portfolioFallbackReason="parallel_payload_unavailable:{}".format(exc);return status,path,info
    infos=[None]*workers;completed=np.zeros(workers,dtype=bool);winner=float("nan");status=False;path=np.zeros((0,len(q_start)))
    pending=set(futures)
    while pending:
        done,pending=wait(pending,return_when=FIRST_COMPLETED)
        for future in done:
            idx=futures.index(future);completed[idx]=True
            try:ws,wp,wi=future.result()
            except Exception as exc:wi=ConfigNode.from_mapping({"failureReason":"portfolio_worker_exception:{}".format(exc),"minimumTreeDistance":np.inf});ws=False;wp=np.zeros((0,len(q_start)))
            infos[idx]=wi
            if ws and not status:status=True;path=wp;winner=idx+1
        if status:break
    for future in pending:future.cancel()
    if status:base=infos[int(winner)-1]
    else:
        available=[i for i,x in enumerate(infos) if x is not None]
        base=infos[min(available,key=lambda i:_scalar(infos[i],"minimumTreeDistance",np.inf))] if available else ConfigNode.from_mapping({"failureReason":"parallel_portfolio_no_completed_worker"})
        budget=max(0.0,options.maxPlanningTime-(time.time()-start));fs,fp,fi=_stitch(infos,obstacle,min(options.portfolioFusionTime,budget),options.portfolioFusionCandidateCount)
        if fs:status=True;path=fp;base=fi;winner=0
        else:base.portfolioFusion=fi
    info=_attach(base,True,workers,seeds,status);info.portfolioWinner=winner;info.portfolioCompleted=completed;info.portfolioWorkerInfo=infos;return status,path,info

RRT_planning_portfolio = rrt_planning_portfolio
