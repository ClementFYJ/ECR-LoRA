"""Deterministic no-download equivalence check on real ECR model architecture."""
import json,sys,math
from pathlib import Path
from unittest.mock import patch
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from models.net_ecrlora import ECRLoRANet
from tools.inference_utils import _all_task_logits_from_features,task_scores_from_core,stack_task_logits,flatten_task_logits,transform_candidate_logits

def cp(core,scan,ranges):
    local=transform_candidate_logits(stack_task_logits(scan,ranges),'prob')
    prior=task_scores_from_core(core,ranges,'neg_entropy')
    return flatten_task_logits(local+4*prior.unsqueeze(2),ranges).argmax(1)

def main():
    torch.set_num_threads(4);torch.manual_seed(177);args=json.loads((ROOT/'configs/smoke_toy.json').read_text());args.update(device=[torch.device('cpu')],pretrained=False)
    net=ECRLoRANet(args).eval()
    for i in range(2):net.update_fc((i+1)*int(args['increment']))
    net.eval()
    with torch.no_grad():
        for name,p in net.named_parameters():
            if 'lora_B' in name:p.normal_(0,.02)
        net.fc.weight.normal_(0,.05)
    x=torch.randn(2,3,224,224);ranges=[(i*10,(i+1)*10) for i in range(2)]
    for flag in (False,True):
        state=[p.detach().clone() for p in net.image_encoder.residual_gamma_raw]
        with patch.object(net.image_encoder,'forward_prefix_tokens',wraps=net.image_encoder.forward_prefix_tokens) as hook:
            c0,y0=net.forward_core_and_allscan(x,use_new=flag,cache_prefix=False);assert hook.call_count==0
            c1,y1=net.forward_core_and_allscan(x,use_new=flag,cache_prefix=True);assert hook.call_count==1
        z0=_all_task_logits_from_features(net,c0,2,20);z1=_all_task_logits_from_features(net,c1,2,20)
        assert torch.allclose(y0,y1,atol=1e-6,rtol=1e-6) and torch.allclose(z0,z1,atol=1e-6,rtol=1e-6)
        assert torch.equal(y0.argmax(1),y1.argmax(1)) and torch.equal(cp(z0,y0,ranges),cp(z1,y1,ranges))
        assert all(torch.equal(p,q) for p,q in zip(state,net.image_encoder.residual_gamma_raw))
        with patch.object(net.image_encoder,'forward_prefix_tokens',wraps=net.image_encoder.forward_prefix_tokens) as hook:
            one=net.interface(x,use_new=flag);assert hook.call_count==1;assert torch.allclose(one,y0,atol=1e-6,rtol=1e-6)
        print('use_new',flag,'allscan maxdiff',float((y1-y0).abs().max()),'core maxdiff',float((z1-z0).abs().max()),'CP identical')
    net.train();assert net.inference_prefix(x) is None
    net.eval()
    with patch.object(net.image_encoder,'supports_prefix_suffix_routing',return_value=False):assert net.inference_prefix(x) is None
    print('PASS cached prefix count, raw equivalence, CP prediction, mode fallback and gamma restoration')
if __name__=='__main__':main()
