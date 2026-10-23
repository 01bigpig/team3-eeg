"""Higher temporal resolution with matched parameter count/receptive fields.

The original model is imported without changes. Fine-mode convolution attributes
change sampling density while preserving physical receptive-field support.
"""
import importlib.util
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

PROJECT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('original_spatial_temporal_model',PROJECT/'spatial_temporal/model.py')
original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)


class ResolutionClassifier(original.TemporalSpatialClassifier):
    def __init__(self,coordinates,resolution='fine50',attention_chunk=1280,checkpoint_attention=True):
        super().__init__(coordinates,variant='position_attention')
        assert resolution in {'coarse10','fine50'}
        self.resolution=resolution
        self.attention_chunk=attention_chunk
        self.checkpoint_attention=checkpoint_attention
        if resolution=='fine50':
            self.temporal[3].stride=(1,1)
            self.temporal[6].dilation=(1,5)
            self.temporal[6].padding=(0,10)
            self.time_conv.dilation=(5,)
            self.time_conv.padding=(5,)
        self.tokens=10 if resolution=='coarse10' else 50
        self.token_stride=50 if resolution=='coarse10' else 10

    def time_positions(self):
        if self.resolution=='coarse10':return self.time_identity
        # Preserve the ten learned anchor parameters at physical times
        # 0,50,...450 ms. Interpolate 10-ms positions; clamp the final 40 ms
        # to the last anchor. Shared time points have exactly the same encoding.
        position=torch.arange(self.tokens,device=self.time_identity.device)*self.token_stride/50
        lower=position.floor().long().clamp(max=9)
        upper=(lower+1).clamp(max=9)
        fraction=(position-lower).unsqueeze(-1)
        return self.time_identity[lower]*(1-fraction)+self.time_identity[upper]*fraction

    def forward(self,x,subject_index,return_aux=False,channel_order=None):
        if self.resolution=='coarse10':
            return super().forward(x,subject_index,return_aux=return_aux,channel_order=channel_order)
        if x.ndim==2:x=x.reshape(-1,500,122)
        assert x.shape[1:]==(500,122)
        b=len(x)
        features=self.temporal(x.transpose(1,2).unsqueeze(1))
        assert features.shape[2:]==(122,self.tokens)
        features=features.permute(0,3,2,1)
        coords=self.coordinates if channel_order is None else self.coordinates[channel_order]
        identity=self.channel_identity if channel_order is None else self.channel_identity[channel_order]
        features=features+identity[None,None,:,:]+.1*self.coordinate_encoder(coords)[None,None,:,:]
        distances=(coords[:,None,:]-coords[None,:,:]).square().sum(-1)
        bias=(-F.softplus(self.distance_scale)*distances).to(features.dtype)[None,None,:,:]
        parts=[]
        for part in features.reshape(b*self.tokens,122,self.dim).split(self.attention_chunk):
            if self.training and self.checkpoint_attention:
                parts.append(checkpoint(self.spatial,part,bias,use_reentrant=False,preserve_rng_state=True))
            else:
                parts.append(self.spatial(part,bias))
        features=torch.cat(parts).reshape(b,self.tokens,122,self.dim)
        channel_weights=self.channel_score(features).squeeze(-1).softmax(-1)
        sequence=(features*channel_weights.unsqueeze(-1)).sum(2)+self.time_positions()[None,:,:]
        sequence=sequence+F.gelu(self.time_conv(sequence.transpose(1,2))).transpose(1,2)
        time_weights=self.time_score(sequence).squeeze(-1).softmax(-1)
        pooled=self.dropout(self.output_norm((sequence*time_weights.unsqueeze(-1)).sum(1)))
        logits=pooled.new_zeros((b,20))
        for subject in torch.unique(subject_index).tolist():
            mask=subject_index==subject;logits[mask]=self.subject_heads[subject](pooled[mask])
        if return_aux:return logits,{'channel_pool_weights':channel_weights,'time_pool_weights':time_weights}
        return logits


def verify_resolution(coordinates):
    torch.manual_seed(42);coarse=ResolutionClassifier(coordinates,'coarse10').cuda().eval()
    torch.manual_seed(42);fine=ResolutionClassifier(coordinates,'fine50').cuda().eval()
    assert sum(p.numel() for p in coarse.parameters())==sum(p.numel() for p in fine.parameters())==30687
    assert all(torch.equal(v,fine.state_dict()[name]) for name,v in coarse.state_dict().items())
    x=torch.randn(3,500,122,device='cuda');s=torch.tensor([0,1,0],device='cuda')
    with torch.no_grad():
        c=coarse.temporal(x.transpose(1,2).unsqueeze(1))
        f=fine.temporal(x.transpose(1,2).unsqueeze(1))
        aligned_error=float((c-f[:,:,:,::5]).abs().max())
        assert torch.allclose(c,f[:,:,:,::5],atol=2e-6,rtol=2e-5),aligned_error
        assert torch.equal(coarse.time_identity,fine.time_positions()[::5])
        logits,aux=fine(x,s,return_aux=True)
        perm=torch.randperm(122,device='cuda')
        other=fine(x[:,:,perm],s,channel_order=perm)
        permutation_error=float((logits-other).abs().max())
        assert torch.allclose(logits,other,atol=2e-5,rtol=2e-5),permutation_error
    assert aux['time_pool_weights'].shape==(3,50)
    fine.train();loss=F.cross_entropy(fine(x,s),torch.tensor([1,2,3],device='cuda'));loss.backward()
    assert torch.isfinite(loss) and fine.coordinate_encoder[0].weight.grad is not None
    assert fine.subject_heads[2].weight.grad is None
    # Checkpointing must preserve the computation and stochastic gradients for
    # the same chunk size; it must not change the architecture to save memory.
    reference=ResolutionClassifier(coordinates,'fine50',checkpoint_attention=False).cuda().train()
    reference.load_state_dict(fine.state_dict())
    fine.zero_grad(set_to_none=True);reference.zero_grad(set_to_none=True)
    torch.manual_seed(77);a=F.cross_entropy(fine(x,s),torch.tensor([1,2,3],device='cuda'));a.backward()
    torch.manual_seed(77);b=F.cross_entropy(reference(x,s),torch.tensor([1,2,3],device='cuda'));b.backward()
    assert torch.allclose(a,b,atol=1e-6)
    max_grad=0.
    for p,q in zip(fine.parameters(),reference.parameters()):
        if p.grad is not None:
            assert q.grad is not None
            max_grad=max(max_grad,float((p.grad-q.grad).abs().max()))
            assert torch.allclose(p.grad,q.grad,atol=3e-5,rtol=1e-4)
    return {'parameter_count_both':30687,'identical_initial_weights':True,
            'matched_temporal_conv_values_at_shared_times_max_error':aligned_error,
            'matched_time_position_anchors':True,'joint_channel_permutation_max_error':permutation_error,
            'checkpoint_gradient_max_difference':max_grad,'backpropagation_passed':True,
            'cnn_receptive_field_ms_both':195,'post_time_conv_receptive_field_ms_both':295}
