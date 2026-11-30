"""Infiniview — run from LRNN repository: streamlit run infiniview.py"""
import io, json, time, hashlib, zipfile, random
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity
from modules.lrnn import LRNN
from modules.siren import INR

st.set_page_config(page_title='Infiniview', layout='wide')
st.title('Infiniview')
st.caption('Beyond the pixel grid · Continuous neural image exploration')
st.caption('Research prototype — not for clinical diagnosis. Finer sampling does not establish recovered anatomy.')
DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def sync():
    if DEVICE.type=='cuda': torch.cuda.synchronize()

def lrnn(a,b):
    return LRNN(input_features=2,output_features=1,ranks=[82,82],lrnn_version='flexible',dbar=10,depth=2,height=4,residual=False,activation_spec='siren',first_omega=a,hidden_omega=b,use_checkpointing=False)

def count(m): return sum(p.numel() for p in m.parameters() if p.requires_grad)
def siren_count(w,d): return d*w*(w+1)+4*w+1

def grid(h,w):
    x,y=torch.meshgrid(torch.linspace(-1,1,w,device=DEVICE),torch.linspace(-1,1,h,device=DEVICE),indexing='xy')
    return torch.stack((x.flatten(),y.flatten()),-1)

def predict(m,c):
    out=m(c)
    return (out[0] if isinstance(out,tuple) else out).reshape(-1)

def render(m,h,w):
    sync(); t=time.perf_counter()
    m.eval()
    with torch.no_grad():
        arr=torch.cat([predict(m,c).cpu() for c in grid(h,w).split(16384)]).numpy().reshape(h,w)
    sync(); return arr,time.perf_counter()-t

def classical(im,h,w,method):
    t=time.perf_counter()
    if method=='Bicubic':
        out=F.interpolate(torch.from_numpy(im)[None,None],size=(h,w),mode='bicubic',align_corners=True)[0,0].numpy()
    else:
        # Separable Lanczos-4 with replicated boundaries and exact endpoint coordinates.
        def weights(n,k):
            x=np.linspace(0,n-1,k); base=np.floor(x).astype(int)
            idx=base[:,None]+np.arange(-3,5)[None,:]; d=x[:,None]-idx
            a=np.sinc(d)*np.sinc(d/4)*(np.abs(d)<4); a/=a.sum(1,keepdims=True)
            return np.clip(idx,0,n-1),a.astype(np.float32)
        ix,wx=weights(im.shape[1],w); iy,wy=weights(im.shape[0],h)
        tmp=(im[:,ix]*wx[None,:,:]).sum(-1)
        out=(tmp[iy,:]*wy[:,:,None]).sum(1)
    return out,time.perf_counter()-t

def metrics(ref,pred,mask=None):
    err=ref-pred; mse=float(np.mean(err**2))
    row={'MSE':mse,'PSNR (dB)':-10*np.log10(mse) if mse else float('inf'),'SSIM':structural_similarity(ref,pred,data_range=1.),'MAE':float(np.abs(err).mean())}
    if mask is not None:
        e=err[mask]; m=float(np.mean(e**2)); row.update({'Withheld PSNR':-10*np.log10(m) if m else float('inf'),'Withheld MAE':float(np.abs(e).mean())})
    return row

def fit(name,im,cfg):
    seed=cfg['seed']; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if DEVICE.type=='cuda': torch.cuda.manual_seed_all(seed)
    if name=='LRNN': m=lrnn(*cfg['lrnn_omega'])
    else: m=INR(2,cfg['width'],cfg['layers'],1,first_omega_0=cfg['siren_omega'][0],hidden_omega_0=cfg['siren_omega'][1],pos_encode=False)
    m=m.to(DEVICE); opt=torch.optim.Adam(m.parameters(),lr=cfg['lr'])
    plateau=cfg['scheduler']=='Shared plateau' or (cfg['scheduler']=='Original per-model' and name=='LRNN')
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,'min',factor=.5,patience=25) if plateau else torch.optim.lr_scheduler.LambdaLR(opt,lambda i:.1**min(i/cfg['iterations'],1))
    c=grid(*im.shape); target=torch.from_numpy(im).to(DEVICE).flatten()
    bar=st.progress(0.,text=f'Fitting {name}'); history=[]; best=float('inf'); significant=float('inf'); stale=0; state=None; checkpoint=0
    sync(); t=time.perf_counter()
    for i in range(cfg['iterations']):
        opt.zero_grad(); loss=(predict(m,c)-target).square().mean(); v=loss.item(); history.append(v)
        if v<best:
            best=v; checkpoint=i+1; state={k:p.detach().clone() for k,p in m.state_dict().items()}
        if v<significant-cfg['delta']: significant=v; stale=0
        else: stale+=1
        loss.backward(); opt.step()
        if plateau:
            sched.step(v)
        else:
            sched.step()
        if i%10==0 or i+1==cfg['iterations']: bar.progress((i+1)/cfg['iterations'],text=f'{name}: {i+1} · MSE {v:.6g}')
        if cfg['patience'] and stale>=cfg['patience']: break
    sync(); elapsed=time.perf_counter()-t; m.load_state_dict(state); m.eval(); bar.empty()
    return dict(model=m,history=history,seconds=elapsed,checkpoint=checkpoint,parameters=count(m),bytes=sum(p.numel()*p.element_size() for p in m.parameters()))

with st.sidebar:
    mode=st.radio('Workflow',['Explore','Benchmark'],index=1)
    upload=st.file_uploader('Upload 2D CT or MRI image',type=['png','jpg','jpeg','tif','tiff','bmp'])
    factor=st.select_slider('Withholding factor',[2,3,4],value=2) if mode=='Benchmark' else 1
    methods=st.multiselect('Neural methods',['LRNN','SIREN'],default=['LRNN','SIREN'])
    iterations=st.select_slider('Maximum iterations',[100,250,500,1000,2000,5000,10000,25000],value=1000)
    lr=st.select_slider('Learning rate',[.0001,.0005,.001,.002],value=.001)
    patience=st.number_input('Early-stop patience (0 disables)',min_value=0,value=200,step=25)
    delta=st.number_input('Minimum loss improvement',min_value=0.,value=1e-6,format='%.6f')
    seed=st.number_input('Random seed',min_value=0,max_value=2**32-1,value=42)
    scheduler=st.selectbox('Learning-rate schedule',['Original per-model','Shared plateau','Shared exponential'])
    with st.expander('Network settings'):
        a=st.slider('LRNN first omega',10.,60.,20.,5.); b=st.slider('LRNN hidden omega',10.,60.,20.,5.)
        sa=st.slider('SIREN first omega',10.,60.,30.,5.); sb=st.slider('SIREN hidden omega',10.,60.,30.,5.)
        layers=st.slider('SIREN additional hidden layers',1,5,3)
        target=count(lrnn(a,b)); matched=min(range(1,max(2,int(np.sqrt(target))+2)),key=lambda w:abs(siren_count(w,layers)-target))
        auto=st.checkbox('Match LRNN parameter count',True)
        width=matched if auto else st.number_input('SIREN width',min_value=1,value=256)
        st.caption(f'LRNN: {target:,} · SIREN: {siren_count(width,layers):,} parameters')
    run=st.button('Run experiment',type='primary',disabled=upload is None)
if upload is None: st.info('Upload an image to begin.'); st.stop()
raw=cv2.imdecode(np.frombuffer(upload.getvalue(),np.uint8),cv2.IMREAD_GRAYSCALE)
if raw is None: st.error('Cannot decode image.'); st.stop()
ref=raw.astype(np.float32); span=float(ref.max()-ref.min()); ref=(ref-ref.min())/span if span else np.zeros_like(ref)
h,w=ref.shape; ref=ref[:((h-1)//factor)*factor+1,:((w-1)//factor)*factor+1].copy(); im=ref[::factor,::factor].copy()
if min(im.shape)<7: st.error('Training image must be at least 7 × 7.'); st.stop()
cfg=dict(mode=mode,factor=factor,methods=methods,iterations=iterations,lr=lr,patience=patience,delta=delta,seed=seed,scheduler=scheduler,lrnn_omega=[a,b],siren_omega=[sa,sb],width=width,layers=layers,lrnn_parameters=target,lrnn_ranks=[82,82],lrnn_depth=2,lrnn_height=4,lrnn_dbar=10,device=torch.cuda.get_device_name(0) if DEVICE.type=='cuda' else 'CPU',training_shape=list(im.shape),reference_shape=list(ref.shape))
if DEVICE.type=='cuda': cfg['GPU memory GiB']=round(torch.cuda.get_device_properties(0).total_memory/2**30,2)
key=hashlib.sha256(upload.getvalue()+json.dumps(cfg,sort_keys=True).encode()).hexdigest()
with st.expander('Experiment configuration',expanded=True): st.json(cfg)
st.image(im,caption='Observed samples',width=350,clamp=True)
if run:
    st.session_state.pop('infiniview',None)
    results={name:fit(name,im,cfg) for name in methods}
    st.session_state['infiniview']=(key,results)
r=st.session_state.get('infiniview')
if r is None or r[0]!=key: st.stop()
results=r[1]; mask=np.ones(ref.shape,bool); mask[::factor,::factor]=False
preds={}; rows=[]; training=[]
for name in ['Bicubic','Lanczos']+methods:
    if name in results:
        info=results[name]; pred,rt=render(info['model'],*ref.shape); native=pred[::factor,::factor]; training.append(dict(Method=name,**metrics(im,native),Checkpoint=info['checkpoint']))
        extra={'Fit seconds':info['seconds'],'Parameters':info['parameters'],'Parameter bytes':info['bytes']}
    else: pred,rt=classical(im,*ref.shape,name); extra={'Fit seconds':0,'Parameters':0,'Parameter bytes':0}
    preds[name]=pred; rows.append(dict(Method=name,**metrics(ref,pred,mask if factor>1 else None),**extra,**{'Render seconds':rt}))
st.subheader('Withheld-pixel benchmark' if factor>1 else 'Native-grid fitting'); st.dataframe(pd.DataFrame(rows),hide_index=True)
if training:
    with st.expander('Observed-grid metrics'): st.dataframe(pd.DataFrame(training),hide_index=True)
if factor>1: st.caption('Regular point subsampling; not a physical CT acquisition or resolution model. Raw predictions used for metrics; display clipped to [0,1].')
cols=st.columns(len(preds)+1); cols[0].image(ref,caption='Reference',clamp=True,use_container_width=True)
for col,(name,pred) in zip(cols[1:],preds.items()): col.image(pred,caption=name,clamp=True,use_container_width=True)
with st.expander('Absolute errors (shared scale)'):
    vmax=max(float(np.abs(ref-p).max()) for p in preds.values()) or 1.; st.caption(f'Black = 0; white = {vmax:.4f}')
    for col,(name,p) in zip(st.columns(len(preds)),preds.items()): col.image(np.abs(ref-p)/vmax,caption=name,clamp=True,use_container_width=True)
st.subheader('Interactive zoom')
h,w=im.shape; size=st.slider('Crop size (observed pixels)',7,min(h,w),min(64,h,w)) if min(h,w)>7 else 7
x=st.slider('Crop left',0,w-size,(w-size)//2) if w>size else 0; y=st.slider('Crop top',0,h-size,(h-size)//2) if h>size else 0
zoom=st.select_slider('Rendering refinement (no retraining)',[2,3,4,8],value=factor if factor>1 else 2); q=(size-1)*zoom+1
# Query ROI directly; classical methods use surrounding image context via padded crop.
xx,yy=torch.meshgrid(torch.linspace(2*x/(w-1)-1,2*(x+size-1)/(w-1)-1,q,device=DEVICE),torch.linspace(2*y/(h-1)-1,2*(y+size-1)/(h-1)-1,q,device=DEVICE),indexing='xy'); coords=torch.stack((xx.flatten(),yy.flatten()),-1)
views={'Observed':im[y:y+size,x:x+size]};
if factor>1 and zoom==factor: views['Reference']=ref[y*factor:y*factor+q,x*factor:x*factor+q]
for name in preds:
    if name in results:
        with torch.no_grad(): views[name]=torch.cat([predict(results[name]['model'],c).cpu() for c in coords.split(16384)]).numpy().reshape(q,q)
    else:
        l=max(0,x-4); t=max(0,y-4); rr=min(w,x+size+4); bb=min(h,y+size+4); p,_=classical(im[t:bb,l:rr],(bb-t-1)*zoom+1,(rr-l-1)*zoom+1,name); views[name]=p[(y-t)*zoom:(y-t)*zoom+q,(x-l)*zoom:(x-l)*zoom+q]
for col,(name,p) in zip(st.columns(len(views)),views.items()): col.image(p,caption=name,clamp=True,use_container_width=True)
if results: st.line_chart(pd.DataFrame({n:pd.Series(v['history']) for n,v in results.items()}))
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
    z.writestr('settings.json',json.dumps(cfg,indent=2)); z.writestr('metrics.csv',pd.DataFrame(rows).to_csv(index=False)); z.writestr('training_metrics.csv',pd.DataFrame(training).to_csv(index=False))
    for n,p in {'reference':ref,'observed':im,'withheld_mask':mask,**preds}.items():
        f=io.BytesIO(); np.save(f,p); z.writestr(n+'.npy',f.getvalue()); ok,enc=cv2.imencode('.png',(np.clip(p,0,1)*255).astype(np.uint8)); z.writestr(n+'.png',enc.tobytes())
    for n,v in results.items():
        z.writestr(n+'_history.csv',pd.DataFrame({'training_mse':v['history']}).to_csv(index=False)); f=io.BytesIO(); torch.save({k:p.detach().cpu() for k,p in v['model'].state_dict().items()},f); z.writestr(n+'_weights.pt',f.getvalue())
st.download_button('Download experiment',buf.getvalue(),'infiniview_results.zip','application/zip')
