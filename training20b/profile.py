"""H100 qualification and measured runtime selection. No training weights saved."""
from __future__ import annotations
import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import torch
from .config import config_identity, load_config
from .model import TrainingModel, attention_context, make_optimizer
from .reference.config import ModelConfig
from .reference.model import RecurrentDepthLM
from .train import autocast, load_initial, seed_all
from .utils import atomic_json, code_identity


def parity(device='cuda', compiled=False):
    device = torch.device(device)
    seed_all(77)
    cfg = ModelConfig(vocab_size=128, d_model=64, n_heads=8, n_kv_heads=2,
                      d_ff=128, block_size=64, mean_recurrence=4, tbptt_steps=2)
    reference = RecurrentDepthLM(cfg).to(device)
    fast = TrainingModel(cfg).to(device); fast.load_state_dict(reference.state_dict())
    ids = torch.randint(3,128,(2,32),device=device); labels=ids.roll(-1,1); labels[:, :7]=-100
    state = reference.initialize_state(torch.zeros(2,32,64,device=device))
    errors = {}
    for mode in ('none','core','block'):
        reference.zero_grad(set_to_none=True);fast.zero_grad(set_to_none=True)
        fast.configure_runtime(mode, compiled)
        with autocast(device):
            expected=reference(ids,labels,num_steps=4,initial_state=state).loss
        with attention_context(device),autocast(device):
            actual=fast.loss_sum(ids,labels,depth=4,initial_state=state,chunk_tokens=17)/(labels!=-100).sum()
        expected.backward();actual.backward()
        loss_error=abs(expected.item()-actual.item())
        grad_error=max((a.grad-b.grad).abs().max().item() for a,b in zip(reference.parameters(),fast.parameters())
                       if a.grad is not None)
        if loss_error > (0.02 if device.type=='cuda' else 1e-5) or grad_error > (0.03 if device.type=='cuda' else 1e-4):
            raise RuntimeError(f'Loss/gradient parity failed for {mode}: {loss_error}, {grad_error}')
        errors[mode]={'loss_abs_error':loss_error,'gradient_max_abs_error':grad_error}
    return errors


def _load_checkpoint_model(config, device):
    if Path(config['initial_checkpoint']).is_file():
        model, _ = load_initial(config, device)
        return model
    latest_path = Path(config['output_dir']) / 'latest.json'
    if not latest_path.is_file():
        raise FileNotFoundError(f'Missing initial checkpoint {config["initial_checkpoint"]} and {latest_path}')
    receipt = json.loads(latest_path.read_text())
    saved = torch.load(latest_path.parent / receipt['filename'], map_location='cpu', mmap=True, weights_only=False)
    model_config = ModelConfig.from_dict(saved.get('model_config') or saved['config']['model'])
    model = TrainingModel(model_config, initialize=False)
    model.load_state_dict(saved['model'], strict=True)
    return model.to(device)


@torch.no_grad()
def checkpoint_parity(config):
    device=torch.device('cuda');seed_all(81)
    fast=_load_checkpoint_model(config,device);fast.eval();fast.set_rope(32)
    reference=RecurrentDepthLM(ModelConfig.from_dict(fast.config.to_dict())).to(device).eval()
    reference.load_state_dict(fast.state_dict(),strict=True)
    ids=torch.randint(3,49152,(1,32),device=device)
    state=reference.initialize_state(torch.empty(1,32,fast.config.d_model,device=device))
    errors={}
    for depth in (8,16):
        with autocast(device):expected=reference(ids,num_steps=depth,initial_state=state).logits.float()
        with attention_context(device),autocast(device):actual=fast.logits(ids,depth=depth,initial_state=state)
        error=float((actual-expected).abs().max())
        if not torch.allclose(actual,expected,rtol=.02,atol=.05):
            raise RuntimeError(f'Full checkpoint parity failed at R{depth}: {error}')
        errors[str(depth)]=error
    return errors


def worker(config, length, batch, checkpoint_mode, compile_core, output, steps=3):
    result={'length':length,'micro_batch_size':batch,'checkpoint_mode':checkpoint_mode,
            'compile_core':compile_core,'ok':False}
    try:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('Qualification requires a BF16-capable CUDA GPU (e.g. H100, A100, or G4 / RTX PRO 6000)')
        device=torch.device('cuda');torch.set_float32_matmul_precision('high');seed_all(123)
        model=_load_checkpoint_model(config,device)
        max_depth=max(max(p['depths']) for p in config['phases'] if length in (2048,p['sequence_length']))
        model.config.tbptt_steps=8
        model.set_rope(length,max(1,length/2048));model.configure_runtime(checkpoint_mode,compile_core)
        model.train();optimizer=make_optimizer(model,1e-5)
        ids=torch.randint(3,model.config.vocab_size,(batch,length),device=device)
        labels=ids.roll(-1,1)
        torch.cuda.reset_peak_memory_stats()
        durations=[]
        for step in range(steps+3):
            optimizer.zero_grad(set_to_none=True);torch.cuda.synchronize();start=time.monotonic()
            depth=max_depth if step==steps+2 else min(16, max_depth)
            with attention_context(device),autocast(device):
                loss=model.loss_sum(ids,labels,depth=depth,chunk_tokens=config.get('loss_chunk_tokens',256))/ids.numel()
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            if not torch.isfinite(loss) or not torch.isfinite(norm):
                raise RuntimeError('Nonfinite benchmark loss/gradient')
            optimizer.step();torch.cuda.synchronize()
            seconds=time.monotonic()-start
            if 2 <= step < steps+2:
                durations.append(seconds)
        peak=torch.cuda.max_memory_reserved()
        capacity=torch.cuda.get_device_properties(0).total_memory
        if peak > .90*capacity:
            raise RuntimeError('Less than 10% memory headroom at maximum depth')
        result.update(ok=True,tokens_per_second=batch*length*len(durations)/sum(durations),
                      seconds=durations,max_profiled_depth=max_depth,peak_reserved_gib=peak/2**30,
                      gpu=torch.cuda.get_device_name(),torch_version=torch.__version__)
    except Exception as exc:
        result['error']=f'{type(exc).__name__}: {exc}'
        result['traceback']=traceback.format_exc(limit=5)
    atomic_json(output,result)
    return 0 if result['ok'] else 1


def qualify(config):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Run this job on a BF16-capable CUDA GPU (e.g. H100, A100, or G4 / RTX PRO 6000), not a login node or CPU')
    root=Path(config['output_dir'])/'qualification';root.mkdir(parents=True,exist_ok=True)
    parity_result={'code_id':code_identity(),'results':parity(),'full_checkpoint':checkpoint_parity(config)}
    try:
        parity_result['compiled']=parity(compiled=True);compile_ok=True
    except Exception as exc:
        parity_result['compiled_error']=str(exc);compile_ok=False
    atomic_json(root/'parity.json',parity_result)
    # Release the parity allocator before subprocess profiling owns the GPU.
    gc.collect();torch.cuda.empty_cache()
    recommendations={};all_results=[]
    def candidate(length,batch,mode,compiled):
        filename=root/f'profile-{length}-{batch}-{mode}-{int(compiled)}.json'
        command=[sys.executable,'-m','training20b.profile','--config',config['_config_path'],
                 '--worker','--length',str(length),'--batch',str(batch),'--checkpoint-mode',mode,'--output',str(filename)]
        if compiled: command.append('--compile-core')
        log=filename.with_suffix('.log')
        with log.open('w') as stream:
            try:
                proc=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,timeout=900)
                result=json.loads(filename.read_text()) if filename.exists() else {'ok':False,'error':f'exit {proc.returncode}'}
            except subprocess.TimeoutExpired:
                result={'ok':False,'error':'candidate exceeded 15-minute qualification budget'}
        all_results.append(result);atomic_json(root/'profile-progress.json',all_results)
        print(json.dumps(result),flush=True)
        return result
    lengths=sorted({2048,*(p['sequence_length'] for p in config['phases'])})
    for length in lengths:
        good=[]
        for batch in ([1,2,4,8] if length<=2048 else [1,2,4] if length<=8192 else [1,2]):
            result=candidate(length,batch,'core',False)
            if result['ok']:good.append(result)
            else:break
        # Block checkpointing can make a larger microbatch fit at long context.
        if length>=8192:
            for batch in ([1,2] if length>=16384 else [2,4]):
                result=candidate(length,batch,'block',False)
                if result['ok']:good.append(result)
                else:break
        if not good:
            raise RuntimeError(f'No valid runtime for {length}; inspect qualification logs')
        best=max(good,key=lambda x:x['tokens_per_second'])
        if length==2048:
            result=candidate(length,best['micro_batch_size'],'none',False)
            if result['ok']:good.append(result)
        best=max(good,key=lambda x:x['tokens_per_second'])
        if compile_ok:
            compiled=candidate(length,best['micro_batch_size'],best['checkpoint_mode'],True)
            if compiled['ok']:good.append(compiled)
        recommendations[str(length)]=max(good,key=lambda x:x['tokens_per_second'])
    atomic_json(root/'tuning.json',{'qualified':True,'code_id':code_identity(),
        'config_id':config_identity(config),'torch_version':torch.__version__,
        'gpu':torch.cuda.get_device_name(),'recommendations':recommendations,
        'scope':'Synthetic throughput, original-checkpoint forward parity and tiny-model gradient parity; real-data pilot and quality checks still required'})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True)
    p.add_argument('--worker',action='store_true');p.add_argument('--length',type=int,default=2048)
    p.add_argument('--batch',type=int,default=1);p.add_argument('--checkpoint-mode',default='core')
    p.add_argument('--compile-core',action='store_true');p.add_argument('--output')
    a=p.parse_args();config=load_config(a.config)
    if a.worker:return worker(config,a.length,a.batch,a.checkpoint_mode,a.compile_core,a.output)
    qualify(config);return 0


if __name__=='__main__':raise SystemExit(main())
