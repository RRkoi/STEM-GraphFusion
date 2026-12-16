"""Relocatable packaging adapter. Original numerical symbols are in sibling modules."""
from __future__ import annotations
import argparse, json, hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import h5py
from torch_geometric.data import Data
from . import models, common, preprocessing, raw_graph
ROOT=Path(__file__).resolve().parents[1]

def load_graph(data_dir,fov):
    """Load fixed retained-node indices, structural QC and graph adjacency."""
    sp=np.load(ROOT/'configs/splits'/f'{fov}.npz')
    topo=np.load(ROOT/'configs/topology'/f'{fov}.npz')
    ix=sp['original_uc_index']
    with h5py.File(Path(data_dir)/f'{fov}_UCParameterization.h5','r') as f:
        n=np.asarray(f['Pxy']).shape[1]
        x=raw_graph.extract_node_features(f,n)[:,:9]
        pos=np.asarray(f['xy_COM'],dtype=np.float64).T
        y=np.asarray(f['Pxy'],dtype=np.float32).T[ix]
    qc=json.loads((ROOT/'configs/structural_feature_qc.json').read_text())[fov]
    mu,sd=np.array(qc['mu']),np.array(qc['sd'])
    xx=x[ix].astype(np.float64)
    xx=(np.clip((xx-mu)/sd,-qc['z_clip'],qc['z_clip'])*sd+mu).astype(np.float32)
    fac=raw_graph.resolve_haadf_scale_A_per_px(str(data_dir),fov)
    g=Data(x=torch.from_numpy(xx),pos=torch.from_numpy((pos[ix]*fac).astype(np.float32)),
      edge_index=torch.from_numpy(topo['edge_index']),edge_attr=torch.from_numpy(topo['edge_attr']),
      y=torch.from_numpy(np.linalg.norm(y,axis=1).astype(np.float32)))
    g.keep_index_original=torch.from_numpy(ix);g.sm_pct=int(fov.split('_')[1]);g.num_nodes=len(ix);g.fov_id=fov
    for k in ['fit','val','test']:setattr(g,'split_'+k,torch.from_numpy(sp['split_'+k]))
    return g,y

def prepare(args):
    preprocessing.UC_DIR=Path(args.data_dir).resolve()
    preprocessing.INPUT_ROOT=Path(args.work_dir).resolve()/'inputs'
    for fv in args.fovs:
        dest=preprocessing.INPUT_ROOT/fv
        if dest.exists():raise FileExistsError(f'Refusing to overwrite {dest}')
        g,y=load_graph(args.data_dir,fv)
        g,sp,patches,mask,y,audit=preprocessing.build_fov_inputs(fv,g)
        locked=np.load(ROOT/'configs/splits'/f'{fv}.npz')
        for k,v in sp.items():np.testing.assert_array_equal(v,locked['split_'+k])
        print(fv,audit['counts'],audit['min_chebyshev_origin_distance_px'],flush=True)

def prepared(data_dir,root,fv):
    p=Path(root)/fv;meta=np.load(p/'window80_meta.npz');sp={k:meta['split_'+k] for k in ['fit','val','test']}
    g=torch.load(p/'graphs.pt',map_location='cpu',weights_only=False)[0]
    with h5py.File(Path(data_dir)/f'{fv}_UCParameterization.h5','r') as f:y=np.asarray(f['Pxy'],dtype=np.float32).T[meta['original_uc_index']]
    image=np.load(p/f'{fv}.npy',mmap_mode='r')
    return image,meta,g,y,sp

def cnn_infer(ckpt,image,mask,device):
    ck=torch.load(ckpt,map_location='cpu',weights_only=False)
    state=ck['state_dict'];net=models.CNN().to(device);net.load_state_dict(state,strict=True);net.eval()
    mean=np.asarray(ck['vector_mean_fit'],dtype=np.float32);scale=ck['vector_scale_fit_shared']
    pp,hh=[],[]
    with torch.no_grad():
      for i in range(0,len(image),256):
        xx=torch.from_numpy(np.concatenate([image[i:i+256],mask[i:i+256]],1)).to(device)
        shape=torch.zeros((len(xx),9),device=device)
        h=net.encode(xx,shape);pp.append(net.head(h).cpu().numpy()*scale+mean);hh.append(h.cpu().numpy())
    return np.concatenate(pp),np.concatenate(hh)

def evaluate(args):
    """Evaluate one FOV from explicit external checkpoints; refuse report overwrite."""
    device=torch.device(args.device);torch.set_num_threads(4)
    fv=args.fov;image,meta,g,y,sp=prepared(args.data_dir,args.prepared_root,fv)
    cp=Path(args.cnn_checkpoint);base,emb=cnn_infer(cp,image,meta['mask'],device)
    scale=float(np.sqrt(np.mean(np.var(y[sp['fit']],axis=0))))
    pred=base.copy();graph_used=False
    if args.graph_checkpoint:
        ck=torch.load(args.graph_checkpoint,map_location='cpu',weights_only=False)
        state=ck['state_dict']
        if state is not None:
            clean,_=common.build_clean_emb(emb,sp['fit'])
            src,dst,edge,_,_=common.build_typed_edges(g,sp['fit'])
            edge_dim=state['convs.0.lin_edge.weight'].shape[1]
            if edge_dim==7:
                edge=np.concatenate([edge,np.zeros((len(edge),2),np.float32)],1)
            elif edge_dim!=5:raise ValueError('Expected SGF geom5 or zero-padded edge7 checkpoint')
            net=models.Graph2(edge_dim).to(device);net.load_state_dict(state,strict=True);net.eval()
            with torch.no_grad():
                pred=(net(torch.tensor(clean,device=device),torch.tensor(np.stack([src,dst]),device=device),torch.tensor(edge,device=device),torch.tensor(base/scale,device=device)).cpu().numpy()*scale).astype(np.float32)
            graph_used=True
    elif not args.image_only:
        raise ValueError('Supply --graph-checkpoint, or explicitly select --image-only')
    cut=float(np.quantile(np.linalg.norm(y[sp['fit']],axis=1),.1))
    metrics={name:{k:common.measures(y[ix],arr[ix],cut) for k,ix in sp.items()} for name,arr in [('Image-only',base),('SGF',pred)]}
    report={'fov':fv,'graph_used':graph_used,'checkpoint_sha256':{'cnn':hashlib.sha256(cp.read_bytes()).hexdigest()},'metrics':metrics}
    if args.graph_checkpoint:report['checkpoint_sha256']['sgf']=hashlib.sha256(Path(args.graph_checkpoint).read_bytes()).hexdigest()
    out=Path(args.report)
    if out.exists():raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

def train(args):
    from . import cnn_train,graph_train
    device=torch.device(args.device);torch.set_num_threads(4)
    work=Path(args.work_dir);all_methods=['image','sgf']
    methods=all_methods if args.methods==['all'] else args.methods
    for seed in args.seeds:
      for fv in args.fovs:
        image,meta,g,y,sp=prepared(args.data_dir,work/'inputs',fv)
        out=work/'runs'/f'seed{seed}'/fv;out.mkdir(parents=True,exist_ok=True)
        cut=float(np.quantile(np.linalg.norm(y[sp['fit']],axis=1),.1));scale=float(np.sqrt(np.mean(np.var(y[sp['fit']],axis=0))))
        def fresh(name):
          d=out/name;d.mkdir(exist_ok=False);return d
        if 'image' in methods:
          d=fresh('image');x=np.concatenate([image,meta['mask']],1)
          m=cnn_train.train_cnn(x,np.zeros((len(y),9),np.float32),y,sp,d,device,seed)
          (d/'metrics.json').write_text(json.dumps(m,indent=2));del x
        if 'sgf' in methods:
          d=fresh('sgf');cd=out/'image';z=np.load(cd/'predictions.npz');base=z['pred_vector'];emb,_=common.build_clean_emb(z['emb'],sp['fit'])
          src,dst,edge,_,_=common.build_typed_edges(g,sp['fit']);edge7=np.concatenate([edge,np.zeros((len(edge),2),np.float32)],1)
          v=common.measures(y[sp['val']],base[sp['val']],cut)['vector_rmse']
          pred,step,best,state=graph_train.train_arm(2,torch.tensor(emb,device=device),torch.tensor(base/scale,device=device),torch.tensor(y/scale,device=device),y,sp,np.stack([src,dst]),edge7,device,v,scale,cut,base,seed)
          torch.save({'state_dict':state,'selected_epoch':step,'seed':seed},d/'graph.pt');np.save(d/'pred.npy',pred)
          (d/'metrics.json').write_text(json.dumps({k:common.measures(y[ix],pred[ix],cut) for k,ix in sp.items()},indent=2))

def main():
    ap=argparse.ArgumentParser();sub=ap.add_subparsers(dest='command',required=True)
    for name in ['prepare','train','evaluate']:
        p=sub.add_parser(name);p.add_argument('--data-dir',required=True)
        if name!='evaluate':
            p.add_argument('--fovs',nargs='+',default=json.loads((ROOT/'configs/fovs.json').read_text()))
            p.add_argument('--work-dir',required=True)
        if name!='prepare':p.add_argument('--device',default='cpu')
        if name=='train':
            p.add_argument('--seeds',type=int,nargs='+',default=[42])
            p.add_argument('--methods',nargs='+',choices=['all','image','sgf'],default=['image','sgf'])
        if name=='evaluate':
            p.add_argument('--fov',required=True);p.add_argument('--prepared-root',required=True)
            p.add_argument('--cnn-checkpoint',required=True);p.add_argument('--graph-checkpoint')
            p.add_argument('--image-only',action='store_true');p.add_argument('--report',required=True)
    args=ap.parse_args();globals()[args.command](args)
if __name__=='__main__':main()
