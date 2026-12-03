"""Lift crossed-polarizer texture to its physical director using independent angular anchors."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .contracts import (array_of, box, optional_integer, optional_number,
                        position, require)
from .polarimetry import numerical, quantiles


@dataclass(frozen=True)
class RegionParity:
    root: np.ndarray
    parity: np.ndarray
    conflict: np.ndarray
    observed_edges: int
    weak_edges: int


@dataclass(frozen=True)
class LiftEvidence:
    texture: object
    anchor: object
    bounds: tuple[int,int,int,int]
    optical_branch: np.ndarray
    lifted_axis_degrees: np.ndarray
    row_components: np.ndarray
    admitted: np.ndarray
    uncertain: np.ndarray
    contradiction: np.ndarray
    independent_agreement: np.ndarray
    component_facts: list
    edge_facts: dict
    original_anchor_rows: list


class ParityForest:
    """The parity sign is relative to the parent, never a guessed physical axis."""

    def __init__(self,size):
        self.parents=np.arange(size,dtype=np.int32)
        self.height=np.zeros(size,dtype=np.int8)
        self.polarity=np.ones(size,dtype=np.int8)
        self.bad=np.zeros(size,dtype=bool)

    def find(self, node):
        prev=int(self.parents[node])
        if prev==node:
            return node,1
        owner,which=self.find(prev)
        self.polarity[node]*=which
        self.parents[node]=owner
        return owner,int(self.polarity[node])

    def connect(self, first, second, assignment):
        left,lsign=self.find(first)
        right,rsign=self.find(second)
        changed=assignment*lsign*rsign
        if left==right:
            if changed!=1:
                self.bad[left]=True
            return
        if self.height[left]<self.height[right]:
            left,right=right,left
        self.parents[right]=left
        self.polarity[right]=changed
        self.bad[left]|=self.bad[right]
        if self.height[left]==self.height[right]:
            self.height[left]+=1

    def resolved(self, positions):
        primary=np.full(len(self.parents),-1,dtype=np.int32)
        parity=np.ones(len(self.parents),dtype=np.int8)
        for node in positions:
            primary[node],parity[node]=self.find(int(node))
        conflict=np.zeros(len(self.parents),dtype=bool)
        conflict[positions]=self.bad[primary[positions]]
        return primary,parity,conflict


def parity_link(angle_a,angle_b,error_a,error_b,minimum_dot):
    # In the crossed model the measured harmonic is exp(i4θ). Its complex
    # square root is exp(i2θ) up to sign. A trustworthy local connection needs
    # one sign to remain preferred over its opposite after accounting for
    # both samples' native measurement errors.
    error=(error_a+error_b)/2
    raw=np.cos(angle_a-angle_b)
    guaranteed=np.abs(raw)-2*np.sin(np.minimum(error/2,np.pi/2))
    if guaranteed<minimum_dot:
        return 0
    return 1 if raw>0 else -1


def native_forest(branch,used,errors,controls):
    height,width=used.shape
    minimum_dot=optional_number(controls,'minimum_direction_link_margin',.12,.001,.999)
    owners=ParityForest(height*width)
    observed=weak=0
    for dy,dx in ((1,0),(0,1)):
        a=used[:height-dy,:width-dx]
        b=used[dy:,dx:]
        for y,x in np.argwhere(a & b):
            tied=parity_link(branch[y,x],branch[y+dy,x+dx],errors[y,x],errors[y+dy,x+dx],minimum_dot)
            if tied:
                observed+=1
                owners.connect(int(y*width+x),int((y+dy)*width+x+dx),tied)
            else:
                weak+=1
    positions=np.flatnonzero(used.ravel())
    root,pole,conflict=owners.resolved(positions)
    return RegionParity(root.reshape(used.shape),pole.reshape(used.shape),conflict.reshape(used.shape),observed,weak)


def after_anchor_rows(texture,anchor,parities,branch,bounds,controls):
    x0,y0,x1,y1=bounds
    range_limit=np.deg2rad(optional_number(controls,'maximum_compatible_anchor_disagreement_deg',10,.5,44))
    sparse=controls.get('allowed_anchor_xy')
    ox,oy=np.meshgrid(np.arange(x0,x1),np.arange(y0,y1))
    available=anchor.supported[y0:y1,x0:x1] & (parities.root>=0)
    if sparse is not None:
        chosen=np.zeros(available.shape,dtype=bool)
        for x,y in (position(data,texture.acquisition.columns,texture.acquisition.rows,'Independent anchor')
                    for data in array_of(sparse,'Allowed measured anchors',1,3000)):
            x,y=round(x),round(y)
            if x0<=x<x1 and y0<=y<y1:
                chosen[y-y0,x-x0]=True
        available &= chosen
    a=anchor.direction[y0:y1,x0:x1]
    crossed_noise=texture.phase_error[y0:y1,x0:x1]
    anchor_noise=anchor.phase_error[y0:y1,x0:x1]
    phase=np.angle(a)
    round_trip=phase-branch
    residual_positive=np.abs(np.angle(np.exp(1j*round_trip)))
    residual_negative=np.abs(np.angle(np.exp(1j*(round_trip-np.pi))))
    tolerance=2*range_limit+anchor_noise+crossed_noise/2
    positive=available & (residual_positive<=tolerance) & (residual_negative>tolerance)
    negative=available & (residual_negative<=tolerance) & (residual_positive>tolerance)
    incompatible=available & (residual_positive>tolerance)&(residual_negative>tolerance)
    conflicting=available & (residual_positive<=tolerance)&(residual_negative<=tolerance)
    votes=np.where(positive,1,np.where(negative,-1,0))*parities.parity
    max_count=optional_integer(controls,'retained_anchor_row_limit',300,1,8000)
    details=[]
    for y,x in np.argwhere(available)[:max_count]:
        root=int(parities.root[y,x])
        reasons='same relative branch' if positive[y,x] else 'opposite relative branch' if negative[y,x] else 'inconsistent original angle' if incompatible[y,x] else 'angular uncertainty admits two axes'
        details.append({'native_material_xy':[int(ox[y,x]),int(oy[y,x])],
                        'recorded_anchor_axis_deg':float(np.rad2deg(phase[y,x])/2),
                        'original_crossed_principal_axis_deg':float(np.rad2deg(branch[y,x])/2),
                        'native_relative_axis_plus_difference_deg':float(np.rad2deg(residual_positive[y,x])/2),
                        'native_relative_axis_minus_difference_deg':float(np.rad2deg(residual_negative[y,x])/2),
                        'positive_or_negative_resolved_component_vote':int(votes[y,x]),
                        'same_texture_component':root,'status':reasons})
    return available,votes,incompatible,conflicting,details


def physical_branch_domains(problem, current, controls):
    require(problem.harmonic==2 and current.harmonic==1,
            'Lift actual crossed texture using a biased, first-harmonic independent camera.')
    require(problem.acquisition.shape==current.acquisition.shape and np.isclose(problem.acquisition.pitch,current.acquisition.pitch),
            'The two camera states must have matching verified spatial calibration.')
    require(problem.acquisition.material==current.acquisition.material, 'The two optical paths must observe the same physical film.')
    require(problem.acquisition.fingerprint!=current.acquisition.fingerprint,'The supporting axis needs another native original.')
    rows,columns=problem.acquisition.shape
    bounds=box(controls.get('native_bounds',[0,0,columns,rows]),columns,rows,'Region for independent branch lifting')
    x0,y0,x1,y1=bounds
    require((x1-x0)*(y1-y0)<=120000,'Use a smaller detector region for relative-direction consistency analysis.',413)
    raw=problem.direction[y0:y1,x0:x1]
    supported=problem.supported[y0:y1,x0:x1]
    errors=problem.phase_error[y0:y1,x0:x1]
    branch=np.angle(raw)/2
    network=native_forest(branch,supported,errors,controls)
    available,votes,bad,ambiguous,detail=after_anchor_rows(problem,current,network,branch,bounds,controls)
    winding=np.where(supported,network.parity,np.nan)
    lift=np.full(supported.shape,np.nan)
    contradicted=network.conflict.copy()
    uncertainty=np.zeros(supported.shape,dtype=bool)
    scopes=[]
    limit=optional_integer(controls,'minimum_anchoring_evidence_pixels',1,1,300)
    for owner in np.unique(network.root[supported]):
        node=network.root==owner
        positives=int(np.count_nonzero(node & (votes==1)))
        negatives=int(np.count_nonzero(node & (votes==-1)))
        unsettled=int(np.count_nonzero(node & ambiguous))
        wrong=int(np.count_nonzero(node & bad))
        self_conflict=bool(network.conflict[node].any())
        if wrong or (positives and negatives) or self_conflict:
            state='incompatible original observations'
            contradicted[node]=True
        elif max(positives,negatives)<limit:
            state='missing unique biased-polarization anchor'
            uncertainty[node]=True
        else:
            state='physically anchored director'
            sign=1 if positives else -1
            signed=sign*winding[node]
            shift=np.where(signed==1,0,np.pi)
            q=(branch[node]+shift+np.pi)%(2*np.pi)-np.pi
            lift[node]=np.rad2deg(q)/2
        locations=np.argwhere(node)
        top,left=np.min(locations,axis=0)
        bottom,right=np.max(locations,axis=0)
        batch={'grid_component':int(owner),'native_component_pixels':int(node.sum()),'native_component_xyxy':[
               int(x0+left),int(y0+top),int(x0+right+1),int(y0+bottom+1)],
               'independent_native_agree_plus':positives,'independent_native_agree_minus':negatives,
               'independent_native_ambiguous':unsettled,'original_anchor_conflicts':wrong,'relative_loop_conflict':self_conflict,
               'branch_result':state}
        scopes.append(batch)
    admitted=np.isfinite(lift)
    edges={'physical_edges_supported':network.observed_edges,'physical_edges_not_resolved':network.weak_edges}
    return LiftEvidence(problem,current,bounds,branch,lift,network.root,admitted,uncertainty,contradicted,available,
                        scopes,edges,detail)


def lift_result(texture,anchor,controls):
    report=physical_branch_domains(texture,anchor,controls)
    lo_x,lo_y,_,_=report.bounds
    rows=[]
    requested=controls.get('sample_points_xy',[])
    require(isinstance(requested,list) and len(requested)<=120,'Choose at most 120 native readback points.')
    for qr in requested:
        x,y=position(qr,texture.acquisition.columns,texture.acquisition.rows,'Original sign-resolved axis site')
        x,y=round(x),round(y)
        require(0<=x-lo_x<report.admitted.shape[1] and 0<=y-lo_y<report.admitted.shape[0],
                'The readback point lies outside the original claimed region.')
        i,j=y-lo_y,x-lo_x
        rows.append({'native_xy':[x,y],'signed_axis_deg':numerical(report.lifted_axis_degrees[i,j]),
                     'native_current_bias_at_site':bool(report.independent_agreement[i,j]),
                     'degree_axis_unobservable':bool(report.uncertain[i,j]),'inconsistent_native_information':bool(report.contradiction[i,j]),
                     'native_component':int(report.row_components[i,j])})
    statuses=Counter(entry['branch_result'] for entry in report.component_facts)
    return {'initial_original_sha256':texture.acquisition.fingerprint,'actual_independent_anchor_sha256':anchor.acquisition.fingerprint,
            'physical_material':texture.acquisition.material,'native_region_bounds_xyxy':list(report.bounds),
            'anchored_axis_count':int(report.admitted.sum()),'linked_but_unanchored_count':int(report.uncertain.sum()),
            'contradicted_native_count':int(report.contradiction.sum()),'actual_supported_anchor_pixel_count':int(report.independent_agreement.sum()),
            'oriented_physical_axis_degrees':quantiles(report.lifted_axis_degrees[report.admitted]),
            'native_component_dispositions':dict(statuses),'physical_grid_components':report.component_facts,
            'actual_native_edge_counts':report.edge_facts,'original_anchor_details':report.original_anchor_rows,
            'native_readback_axis_points':rows}
