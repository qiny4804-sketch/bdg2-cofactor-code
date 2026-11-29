"""Retrained mechanism controls; all dependencies are local to this directory."""
import torch
from torch import nn
from torch.nn import functional as F
import reference_models as models

class CapacityPatch(models.ContextPatch):
    def __init__(self):
        super().__init__()
        self.head=nn.Sequential(nn.Linear(79+models.META_DIM,59),nn.GELU(),
                                nn.Linear(59,95),nn.GELU(),models.zero(nn.Linear(95,1)))

class FixedRead(models.PhaseTransport):
    def __init__(self):
        super().__init__()
        del self.phase_offset  #17 parameters removed, not left unused
    def read_memory(self,x,query,tokens):
        state=F.gelu(self.phase_query(query)[:,:,None,:]
                     +self.phase_global(tokens.mean(1))[:,None,None,:]
                     +self.phase_day(tokens[:,:7])[:,None,:,:])
        offset=torch.zeros_like(state[:,:,:,0])
        positions=self.base_positions[None,:,:,None]+offset[:,:,:,None]+self.neighbours
        values=models.linear_read(x,positions)
        scales=torch.stack((values[:,:,:,3],values[:,:,:,2:5].mean(-1),values.mean(-1)),dim=-1)
        weights=self.phase_weight(state).flatten(2).softmax(-1).reshape_as(scales)
        return torch.cat((scales.flatten(2),(scales*weights).sum(2)),dim=-1),offset,weights

class HistoryRead(models.PhaseTransport):
    def read_memory(self,x,query,tokens):
        # Same weights and capacity; replace future-query term by latest-day state.
        state=F.gelu(self.phase_query(tokens[:,6])[:,None,None,:]
                     +self.phase_global(tokens.mean(1))[:,None,None,:]
                     +self.phase_day(tokens[:,:7])[:,None,:,:]).expand(-1,24,-1,-1)
        offset=3*self.phase_offset(state).squeeze(-1).tanh()
        positions=self.base_positions[None,:,:,None]+offset[:,:,:,None]+self.neighbours
        values=models.linear_read(x,positions)
        scales=torch.stack((values[:,:,:,3],values[:,:,:,2:5].mean(-1),values.mean(-1)),dim=-1)
        weights=self.phase_weight(state).flatten(2).softmax(-1).reshape_as(scales)
        return torch.cat((scales.flatten(2),(scales*weights).sum(2)),dim=-1),offset,weights

def make(method):
    return dict(capacity_patch=CapacityPatch,fixed_read=FixedRead,history_read=HistoryRead)[method]()

def check_contract():
    models.configure(19)  #fixed train-only metadata vocabulary from EXP107
    full=models.PhaseTransport()
    size=lambda m:sum(p.numel() for p in m.parameters())
    assert size(full)==19765
    assert size(CapacityPatch())==size(HistoryRead())==size(full)
    assert size(FixedRead())==size(full)-17
    models.configure(4)
    x=torch.linspace(0,3,168)[None].repeat(2,1)
    q=torch.randn(2,24,32);tokens=torch.randn(2,8,32)
    fixed=FixedRead()
    assert not hasattr(fixed,'phase_offset')
    assert torch.count_nonzero(fixed.read_memory(x,q,tokens)[1])==0
    history=HistoryRead()
    with torch.no_grad(): history.phase_offset.weight.fill_(.1)
    a=history.read_memory(x,q,tokens);b=history.read_memory(x,q+7,tokens)
    assert all(torch.equal(u,v) for u,v in zip(a,b))
    assert torch.equal(a[1][:,:1].expand_as(a[1]),a[1])
    full=models.PhaseTransport()
    with torch.no_grad(): full.phase_offset.weight.fill_(.1)
    assert not torch.equal(full.read_memory(x,q,tokens)[1],full.read_memory(x,q+7,tokens)[1])
    return dict(real_metadata_dim=19,parameters=dict(full=19765,capacity_patch=19765,fixed_read=19748,history_read=19765),
                fixed_positions_verified=True,history_sampler_query_independent=True,
                full_sampler_query_dependent=True,no_unused_offset_parameters=True)
