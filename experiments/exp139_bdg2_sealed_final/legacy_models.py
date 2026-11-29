"""All complete models receive identical observed load, calendar and metadata.

Established neural components; no architecture-novelty claim from this screen.
Outputs are normalized residuals around the caller's raw seven-day anchor.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

CANDIDATES=('phase_transport',)
CONTROLS=('context_patch','aligned_concat','mlp_direct','lstm','tcn','operator','affine_huber')
METHODS=CANDIDATES+CONTROLS
META_DIM=None


def configure(dimension):
    global META_DIM
    META_DIM=int(dimension)
    assert META_DIM>=2


def zero(layer):
    nn.init.zeros_(layer.weight); nn.init.zeros_(layer.bias)
    return layer


def pieces(x,calendar):
    assert x.shape[1:]==(168,) and calendar.shape[1:]==(24,7+META_DIM)
    local=x.reshape(-1,7,24).transpose(1,2)
    clock=calendar[:,:,:7]; meta=calendar[:,0,7:]
    last=x[:,-1:,None].expand(-1,24,-1)
    return local,clock,meta,last


def dense_inputs(x,calendar):
    _,clock,meta,_=pieces(x,calendar)
    return torch.cat((x,clock.flatten(1),meta),dim=-1)


class DirectMLP(nn.Module):
    def __init__(self,affine=False):
        super().__init__()
        self.network=zero(nn.Linear(336+META_DIM,24)) if affine else nn.Sequential(
            nn.Linear(336+META_DIM,128),nn.GELU(),nn.Linear(128,128),nn.GELU(),zero(nn.Linear(128,24)))
    def forward(self,x,calendar): return self.network(dense_inputs(x,calendar))


class AlignedConcat(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(168,64),nn.GELU(),nn.Linear(64,32),nn.GELU())
        self.head=nn.Sequential(nn.Linear(47+META_DIM,64),nn.GELU(),nn.Linear(64,64),nn.GELU(),zero(nn.Linear(64,1)))
    def forward(self,x,calendar):
        local,clock,meta,last=pieces(x,calendar)
        features=torch.cat((self.encoder(x)[:,None].expand(-1,24,-1),local,clock,
                            meta[:,None].expand(-1,24,-1),last),dim=-1)
        return self.head(features).squeeze(-1)


class SequenceControl(nn.Module):
    def __init__(self,mode):
        super().__init__(); self.mode=mode
        if mode=='lstm': self.sequence=nn.LSTM(1,48,batch_first=True); width=48
        else:
            self.input=nn.Conv1d(1,16,1)
            self.blocks=nn.ModuleList([nn.Conv1d(16,16,3,dilation=d) for d in (1,2,4,8,16,32,64)])
            width=16
        self.head=nn.Sequential(nn.Linear(width+15+META_DIM,64),nn.GELU(),nn.Linear(64,32),nn.GELU(),zero(nn.Linear(32,1)))
    def forward(self,x,calendar):
        local,clock,meta,last=pieces(x,calendar)
        if self.mode=='lstm': hidden=self.sequence(x[:,:,None])[0][:,-1]
        else:
            sequence=F.gelu(self.input(x[:,None]))
            for conv in self.blocks: sequence=sequence+F.gelu(conv(F.pad(sequence,(2*conv.dilation[0],0))))
            hidden=sequence[:,:,-1]
        features=torch.cat((hidden[:,None].expand(-1,24,-1),local,clock,meta[:,None].expand(-1,24,-1),last),dim=-1)
        return self.head(features).squeeze(-1)


class MultiScaleOperator(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoders=nn.ModuleList([nn.Sequential(nn.Linear(n,48),nn.GELU(),nn.Linear(48,32),nn.GELU()) for n in (168,24,24)])
        self.branch=nn.Sequential(nn.Linear(96+META_DIM,48),nn.GELU(),zero(nn.Linear(48,32)))
        self.trunk=nn.Sequential(nn.Linear(7+META_DIM,32),nn.GELU(),nn.Linear(32,32))
    def forward(self,x,calendar):
        local,clock,meta,last=pieces(x,calendar)
        inputs=(x,x[:,-24:],x.reshape(-1,7,24).mean(1))
        branch=self.branch(torch.cat([e(v) for e,v in zip(self.encoders,inputs)]+[meta],dim=-1))
        return (branch[:,None]*self.trunk(calendar)).sum(-1)/math.sqrt(32)


class ContextExperts(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(168,64),nn.GELU(),nn.Linear(64,32),nn.GELU())
        self.shared=nn.Sequential(nn.Linear(47+META_DIM,64),nn.GELU())
        self.experts=nn.ModuleList([nn.Sequential(nn.Linear(64,32),nn.GELU(),zero(nn.Linear(32,1))) for _ in range(4)])
        self.gate=nn.Sequential(nn.Linear(39+META_DIM,32),nn.GELU(),nn.Linear(32,4))
    def forward(self,x,calendar):
        local,clock,meta,last=pieces(x,calendar)
        global_state=self.encoder(x)[:,None].expand(-1,24,-1)
        metadata=meta[:,None].expand(-1,24,-1)
        shared=self.shared(torch.cat((global_state,local,clock,metadata,last),dim=-1))
        output=torch.cat([expert(shared) for expert in self.experts],dim=-1)
        weights=self.gate(torch.cat((global_state,clock,metadata),dim=-1)).softmax(-1)
        return (weights*output).sum(-1)


class ContextPatch(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch=nn.Linear(24,32); self.position=nn.Parameter(torch.zeros(7,32))
        self.metadata=nn.Sequential(nn.Linear(META_DIM,32),nn.GELU(),nn.Linear(32,32))
        self.qkv=nn.Linear(32,96); self.norm=nn.LayerNorm(32)
        self.query=nn.Linear(15+META_DIM,32); self.key=nn.Linear(32,32)
        self.head=nn.Sequential(nn.Linear(79+META_DIM,64),nn.GELU(),nn.Linear(64,32),nn.GELU(),zero(nn.Linear(32,1)))
    def features(self,x,calendar):
        local,clock,meta,last=pieces(x,calendar)
        tokens=torch.cat((F.gelu(self.patch(x.reshape(-1,7,24)))+self.position,self.metadata(meta)[:,None]),dim=1)
        q,k,v=self.qkv(tokens).chunk(3,dim=-1)
        tokens=self.norm(tokens+(q@k.transpose(1,2)/math.sqrt(32)).softmax(-1)@v)
        raw=torch.cat((local,clock,meta[:,None].expand(-1,24,-1),last),dim=-1)
        query=F.gelu(self.query(raw))
        context=(query@self.key(tokens).transpose(1,2)/math.sqrt(32)).softmax(-1)@tokens
        return torch.cat((raw,query,context),dim=-1)

    def forward(self,x,calendar):
        return self.head(self.features(x,calendar)).squeeze(-1)


class LevelShape(nn.Module):
    """Learn a window-level offset and a zero-mean horizon shape separately."""
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(206+META_DIM,96),nn.GELU(),nn.Linear(96,48),nn.GELU())
        self.level=nn.Sequential(nn.Linear(55,32),nn.GELU(),zero(nn.Linear(32,1)))
        self.shape=nn.Sequential(nn.Linear(71+META_DIM,64),nn.GELU(),nn.Linear(64,32),nn.GELU(),zero(nn.Linear(32,1)))

    def forward(self,x,calendar):
        local,clock,meta,last=pieces(x,calendar)
        days=x.reshape(-1,7,24);anchor=days.mean(1)
        statistics=torch.cat((x,x[:,-24:]-anchor,days.mean(-1),days.std(-1,unbiased=False),meta),dim=-1)
        hidden=self.encoder(statistics)
        differences=F.pad(x[:,1:]-x[:,:-1],(1,0)).reshape(-1,7,24).transpose(1,2)
        features=torch.cat((local,differences,clock,meta[:,None].expand(-1,24,-1),
                            anchor[:,:,None],last,hidden[:,None].expand(-1,24,-1)),dim=-1)
        shape=self.shape(features).squeeze(-1);shape=shape-shape.mean(1,keepdim=True)
        level=self.level(torch.cat((hidden,clock.mean(1)),dim=-1))
        return level+shape


class DecomposedTCN(nn.Module):
    """Causal low/detail branches preserve the full history and aligned values."""
    def __init__(self):
        super().__init__()
        self.low_input=nn.Conv1d(1,12,1);self.high_input=nn.Conv1d(2,12,1)
        self.low_blocks=nn.ModuleList([nn.Conv1d(12,12,3,dilation=d) for d in (1,4,16)])
        self.high_blocks=nn.ModuleList([nn.Conv1d(12,12,3,dilation=d) for d in (1,2,4,8)])
        self.head=nn.Sequential(nn.Linear(77+META_DIM,64),nn.GELU(),nn.Linear(64,32),nn.GELU(),zero(nn.Linear(32,1)))

    def forward(self,x,calendar):
        local,clock,meta,last=pieces(x,calendar)
        padded=torch.cat((x[:,:1].expand(-1,23),x),dim=1)
        smooth=F.avg_pool1d(padded[:,None],24,stride=1).squeeze(1)
        detail=x-smooth
        low=F.gelu(self.low_input(smooth[:,None]));high=F.gelu(self.high_input(torch.stack((detail,torch.asinh(detail)),dim=1)))
        for conv in self.low_blocks: low=low+F.gelu(conv(F.pad(low,(2*conv.dilation[0],0))))
        for conv in self.high_blocks: high=high+F.gelu(conv(F.pad(high,(2*conv.dilation[0],0))))
        hidden=torch.cat((low[:,:,-1],low.mean(-1),high[:,:,-1],high.mean(-1)),dim=-1)
        features=torch.cat((local,smooth.reshape(-1,7,24).transpose(1,2),detail.reshape(-1,7,24).transpose(1,2),
                            clock,meta[:,None].expand(-1,24,-1),last,hidden[:,None].expand(-1,24,-1)),dim=-1)
        return self.head(features).squeeze(-1)


def linear_read(x, positions):
    """Linear interpolation on observed indices only; replicate at boundaries."""
    p = positions.clamp(0, x.shape[1]-1)
    lo = p.floor().long()
    hi = (lo+1).clamp_max(x.shape[1]-1)
    flat_lo,flat_hi=lo.flatten(1),hi.flatten(1)
    left=x.gather(1,flat_lo).reshape_as(p)
    right=x.gather(1,flat_hi).reshape_as(p)
    return left+(p-lo)*(right-left)


class PhaseTransport(ContextPatch):
    """Forecast-conditioned, period-anchored reads beside intact global memory.

    Deformable interpolation and scale routing are established operations.
    The hypothesis here concerns where they act: each future slot reads a
    bounded neighbourhood of its corresponding slot in each observed day.
    This fixed-grid predictor is not claimed to be resolution-independent.
    """
    def __init__(self):
        super().__init__()
        self.phase_query=nn.Linear(32,16)
        self.phase_global=nn.Linear(32,16)
        self.phase_day=nn.Linear(32,16)
        self.phase_offset=zero(nn.Linear(16,1))
        self.phase_weight=nn.Linear(16,3)
        self.head=nn.Sequential(nn.Linear(103+META_DIM,64),nn.GELU(),nn.Linear(64,32),nn.GELU(),zero(nn.Linear(32,1)))
        self.register_buffer('base_positions',torch.arange(168,dtype=torch.float32).reshape(7,24).T)
        self.register_buffer('neighbours',torch.arange(-3,4,dtype=torch.float32))

    def read_memory(self,x,query,tokens):
        state=F.gelu(self.phase_query(query)[:,:,None,:]
                     +self.phase_global(tokens.mean(1))[:,None,None,:]
                     +self.phase_day(tokens[:,:7])[:,None,:,:])
        offset=3*self.phase_offset(state).squeeze(-1).tanh()
        positions=self.base_positions[None,:,:,None]+offset[:,:,:,None]+self.neighbours
        values=linear_read(x,positions)
        scales=torch.stack((values[:,:,:,3],values[:,:,:,2:5].mean(-1),values.mean(-1)),dim=-1)
        weights=self.phase_weight(state).flatten(2).softmax(-1).reshape_as(scales)
        routed=(scales*weights).sum(2)
        features=torch.cat((scales.flatten(2),routed),dim=-1)
        return features,offset,weights

    def forward(self,x,calendar):
        local,clock,meta,last=pieces(x,calendar)
        tokens=torch.cat((F.gelu(self.patch(x.reshape(-1,7,24)))+self.position,self.metadata(meta)[:,None]),dim=1)
        q,k,v=self.qkv(tokens).chunk(3,dim=-1)
        tokens=self.norm(tokens+(q@k.transpose(1,2)/math.sqrt(32)).softmax(-1)@v)
        raw=torch.cat((local,clock,meta[:,None].expand(-1,24,-1),last),dim=-1)
        query=F.gelu(self.query(raw))
        context=(query@self.key(tokens).transpose(1,2)/math.sqrt(32)).softmax(-1)@tokens
        phase,_,_=self.read_memory(x,query,tokens)
        return self.head(torch.cat((raw,query,context,phase),dim=-1)).squeeze(-1)


def Forecast(method):
    assert META_DIM is not None and method in METHODS
    if method=='mlp_direct': return DirectMLP()
    if method=='affine_huber': return DirectMLP(affine=True)
    if method in ('lstm','tcn'): return SequenceControl(method)
    return dict(aligned_concat=AlignedConcat,operator=MultiScaleOperator,context_patch=ContextPatch,
                phase_transport=PhaseTransport)[method]()

# Extend the local immutable reference factory without changing reference models.
_BASE_FACTORY=Forecast
BASE_METHODS=METHODS
METHODS=BASE_METHODS+('capacity_patch','fixed_read','history_read')
def Forecast(method):
    if method in BASE_METHODS: return _BASE_FACTORY(method)
    from legacy_ablation_model import make
    return make(method)
