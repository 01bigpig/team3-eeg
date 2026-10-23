"""Temporal CNN + optional position-aware electrode attention + subject heads."""
import torch
from torch import nn
from torch.nn import functional as F


class ElectrodeAttention(nn.Module):
    def __init__(self, dim=32, heads=4, dropout=.1):
        super().__init__()
        self.heads=heads;self.dim=dim;self.dropout=dropout
        self.norm1=nn.LayerNorm(dim)
        self.qkv=nn.Linear(dim,dim*3)
        self.out=nn.Linear(dim,dim)
        self.norm2=nn.LayerNorm(dim)
        self.ff=nn.Sequential(nn.Linear(dim,dim*2),nn.GELU(),nn.Dropout(dropout),nn.Linear(dim*2,dim))

    def forward(self,x,bias):
        n,c,d=x.shape
        q,k,v=self.qkv(self.norm1(x)).reshape(n,c,3,self.heads,d//self.heads).permute(2,0,3,1,4).unbind(0)
        z=F.scaled_dot_product_attention(q,k,v,attn_mask=bias,dropout_p=self.dropout if self.training else 0.)
        x=x+F.dropout(self.out(z.transpose(1,2).reshape(n,c,d)),p=self.dropout,training=self.training)
        return x+F.dropout(self.ff(self.norm2(x)),p=self.dropout,training=self.training)


class TemporalSpatialClassifier(nn.Module):
    def __init__(self,coordinates,variant='position_attention',subjects=13,dim=32,dropout=.25):
        super().__init__()
        assert variant in {'cnn','attention','position_attention'}
        assert coordinates.shape==(122,3)
        self.variant=variant;self.dim=dim
        self.register_buffer('coordinates',torch.as_tensor(coordinates,dtype=torch.float32))
        self.temporal=nn.Sequential(
            nn.Conv2d(1,8,(1,25),stride=(1,5),padding=(0,12),bias=False),nn.BatchNorm2d(8),nn.GELU(),
            nn.Conv2d(8,16,(1,15),stride=(1,5),padding=(0,7),bias=False),nn.BatchNorm2d(16),nn.GELU(),
            nn.Conv2d(16,dim,(1,5),stride=(1,2),padding=(0,2),bias=False),nn.BatchNorm2d(dim),nn.GELU())
        # Channel identity exists in every control so no-position attention can
        # still distinguish electrodes without receiving physical coordinates.
        self.channel_identity=nn.Parameter(torch.empty(122,dim))
        nn.init.normal_(self.channel_identity,std=.02)
        self.coordinate_encoder=nn.Sequential(nn.Linear(3,dim),nn.GELU(),nn.Linear(dim,dim))
        self.distance_scale=nn.Parameter(torch.tensor(-2.0))
        self.spatial=ElectrodeAttention(dim,4,.1)
        self.channel_score=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,1))
        self.time_identity=nn.Parameter(torch.empty(10,dim));nn.init.normal_(self.time_identity,std=.02)
        self.time_conv=nn.Conv1d(dim,dim,3,padding=1)
        self.time_score=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,1))
        self.output_norm=nn.LayerNorm(dim)
        self.dropout=nn.Dropout(dropout)
        self.subject_heads=nn.ModuleList([nn.Linear(dim,20) for _ in range(subjects)])
        if variant=='cnn':
            for p in self.spatial.parameters():p.requires_grad_(False)
        if variant!='position_attention':
            for p in self.coordinate_encoder.parameters():p.requires_grad_(False)
            self.distance_scale.requires_grad_(False)

    def forward(self,x,subject_index,return_aux=False,channel_order=None):
        if x.ndim==2:x=x.reshape(-1,500,122)
        assert x.shape[1:]==(500,122)
        b=x.shape[0]
        features=self.temporal(x.transpose(1,2).unsqueeze(1)) # B,D,C,W
        assert features.shape[2:]==(122,10)
        features=features.permute(0,3,2,1) # B,W,C,D
        coords=self.coordinates if channel_order is None else self.coordinates[channel_order]
        identity=self.channel_identity if channel_order is None else self.channel_identity[channel_order]
        features=features+identity[None,None,:,:]
        bias=None
        if self.variant=='position_attention':
            features=features+.1*self.coordinate_encoder(coords)[None,None,:,:]
            distances=(coords[:,None,:]-coords[None,:,:]).square().sum(-1)
            bias=(-F.softplus(self.distance_scale)*distances).to(features.dtype)[None,None,:,:]
        if self.variant!='cnn':
            features=self.spatial(features.reshape(b*10,122,self.dim),bias).reshape(b,10,122,self.dim)
        channel_weights=self.channel_score(features).squeeze(-1).softmax(-1)
        sequence=(features*channel_weights.unsqueeze(-1)).sum(2)+self.time_identity[None,:,:]
        sequence=sequence+F.gelu(self.time_conv(sequence.transpose(1,2))).transpose(1,2)
        time_weights=self.time_score(sequence).squeeze(-1).softmax(-1)
        pooled=self.dropout(self.output_norm((sequence*time_weights.unsqueeze(-1)).sum(1)))
        logits=pooled.new_zeros((b,20))
        # Unused heads have grad=None and are not updated by AdamW.
        for subject in torch.unique(subject_index).tolist():
            mask=subject_index==subject
            logits[mask]=self.subject_heads[subject](pooled[mask])
        if return_aux:return logits,{'channel_pool_weights':channel_weights,'time_pool_weights':time_weights}
        return logits


def check_model(coordinates,device='cuda'):
    torch.manual_seed(7)
    model=TemporalSpatialClassifier(coordinates).to(device).eval()
    x=torch.randn(3,500,122,device=device);subjects=torch.tensor([0,1,0],device=device)
    perm=torch.randperm(122,device=device)
    with torch.no_grad():
        logits,aux=model(x,subjects,return_aux=True)
        permuted=model(x[:,:,perm],subjects,channel_order=perm)
    assert logits.shape==(3,20) and torch.isfinite(logits).all()
    assert torch.allclose(logits,permuted,atol=2e-5,rtol=2e-5),'Channel/coordinate alignment is not permutation-equivariant.'
    assert torch.allclose(aux['channel_pool_weights'].sum(-1),torch.ones(3,10,device=device),atol=1e-5)
    assert torch.allclose(aux['time_pool_weights'].sum(-1),torch.ones(3,device=device),atol=1e-5)
    model.train();loss=F.cross_entropy(model(x,subjects),torch.tensor([1,2,3],device=device));loss.backward()
    assert model.subject_heads[0].weight.grad is not None
    assert model.subject_heads[1].weight.grad is not None
    assert model.subject_heads[2].weight.grad is None
    assert model.coordinate_encoder[0].weight.grad is not None
    assert torch.isfinite(model.coordinate_encoder[0].weight.grad).all()
    assert model.distance_scale.grad is not None
    return {'joint_channel_position_permutation_max_error':float((logits-permuted).abs().max()),
            'correct_subject_heads_receive_gradients':True,'coordinate_encoder_receives_gradients':True,
            'finite_logits_and_loss':True}
