#!/usr/bin/env python3
import os, sys, subprocess, math, re, tempfile

BIN   = "/home/melih/Vina-CUDA/Vina-CUDA_v1.1/Vina-GPU-2-1-CUDA"
SWEEP = "/home/melih/vinagpu_work/sweep"
LIGA  = "/home/melih/ssbind_data/structures/no_flex/ligandA/{}.mol2"
LIGB  = "/home/melih/ssbind_data/structures/no_flex/ligandB/{}.mol2"
TMP   = "/home/melih/.claude/jobs/db59c8aa/tmp/sweeprun"
os.makedirs(TMP, exist_ok=True)
SEED, THREAD, K, TOL, RILC = 12345, 1000, 10, 0.5, 0

def read_mol2_xyz(path):
    pts=[]; ina=False
    for l in open(path).read().splitlines():
        if l.startswith('@<TRIPOS>ATOM'): ina=True; continue
        if l.startswith('@<TRIPOS>') and not l.startswith('@<TRIPOS>ATOM'): ina=False
        if ina:
            p=l.split()
            if len(p)>=5:
                try: pts.append((float(p[2]),float(p[3]),float(p[4])))
                except: pass
    return pts

def pdbqt_xyz(path):
    pts=[]
    for l in open(path):
        if l.startswith(('ATOM','HETATM')):
            pts.append((float(l[30:38]),float(l[38:46]),float(l[46:54])))
        elif l.startswith('ENDMDL'): break   # first model only
    return pts

def box(idc):
    pts=read_mol2_xyz(LIGB.format(idc))
    xs=[p[0] for p in pts]; ys=[p[1] for p in pts]; zs=[p[2] for p in pts]
    cen=((min(xs)+max(xs))/2,(min(ys)+max(ys))/2,(min(zs)+max(zs))/2)
    size=max(max(xs)-min(xs),max(ys)-min(ys),max(zs)-min(zs))+20
    return cen,size

def run(idc, arm):
    d=f"{SWEEP}/{idc}"
    cen,size=box(idc)
    out=f"{TMP}/{idc}_{arm}.pdbqt"
    if os.path.exists(out): os.remove(out)
    cmd=[BIN,"--receptor",f"{d}/receptor.pdbqt","--ligand",f"{d}/B.pdbqt",
         "--center_x",f"{cen[0]:.3f}","--center_y",f"{cen[1]:.3f}","--center_z",f"{cen[2]:.3f}",
         "--size_x",f"{size:.3f}","--size_y",f"{size:.3f}","--size_z",f"{size:.3f}",
         "--seed",str(SEED),"--thread",str(THREAD),"--rilc_bfgs",str(RILC),"--out",out]
    if arm=="teth":
        cmd+=["--tether_reference",f"{d}/ref.txt","--tether_k",str(K),"--tether_tol",str(TOL)]
    t0=os.times().elapsed
    try:
        r=subprocess.run(cmd,cwd=TMP,capture_output=True,text=True,timeout=180)
    except subprocess.TimeoutExpired:
        return dict(ok=False,err="TIMEOUT",wall=180)
    wall=os.times().elapsed-t0
    log=r.stdout+r.stderr
    if not os.path.exists(out): return dict(ok=False,err=(log.strip().splitlines() or ["no-out"])[-1][:80],wall=wall)
    aff=None
    for l in open(out):
        if l.startswith("REMARK VINA RESULT:"):
            aff=float(l.split()[3]); break
    ntet=len(re.findall(r'tethered to reference', log))
    gpu=None
    m=re.search(r'total runtime = ([\d.]+)',log)
    if m: gpu=float(m.group(1))
    return dict(ok=True,out=out,aff=aff,ntet=ntet,wall=wall,gpu=gpu)

def heavy(path):
    h=path+".heavy.mol2"
    subprocess.run(["obabel",path,"-O",h,"-d"],capture_output=True)
    return h

def obrms(ref,test):
    r=subprocess.run(["obrms",ref,test],capture_output=True,text=True)
    m=re.search(r'RMSD\s+\S+\s+([\d.]+)',r.stdout) or re.search(r'([\d.]+)\s*$',r.stdout.strip())
    return float(m.group(1)) if m else None

# cache heavy refs
_hcache={}
def href(idc,ab):
    key=(idc,ab)
    if key not in _hcache:
        src=(LIGA if ab=='A' else LIGB).format(idc)
        _hcache[key]=heavy(src)
    return _hcache[key]

def recoverB(idc,pose):
    ph=heavy(pose)
    rA=obrms(href(idc,'A'),ph); rB=obrms(href(idc,'B'),ph)
    rb = (rB is not None and rA is not None and rB<1.0 and rB<rA/2)
    return rA,rB,rb

def scaffold_held(idc,pose):
    # ref points from ref.txt ; match each to nearest INPUT-B atom record (aligned, <=0.3A),
    # read same record index in pose (atom order preserved), distance = displacement.
    refs=[]
    for l in open(f"{SWEEP}/{idc}/ref.txt"):
        l=l.strip()
        if l and not l.startswith('#'):
            x,y,z=l.split()[:3]; refs.append((float(x),float(y),float(z)))
    inp=pdbqt_xyz(f"{SWEEP}/{idc}/B.pdbqt")
    pose_xyz=pdbqt_xyz(pose)
    if len(pose_xyz)!=len(inp): return None,None
    ds=[]
    for rp in refs:
        # nearest input atom record
        best=min(range(len(inp)),key=lambda i:(inp[i][0]-rp[0])**2+(inp[i][1]-rp[1])**2+(inp[i][2]-rp[2])**2)
        pa=pose_xyz[best]
        ds.append(math.dist(pa,rp))
    rmsd=math.sqrt(sum(d*d for d in ds)/len(ds))
    return rmsd,max(ds)

def quad(t_rb,u_rb):
    if t_rb and not u_rb: return "RESCUE"
    if u_rb and not t_rb: return "HURT"
    if t_rb and u_rb:     return "nondisc"
    return "neither"

# ---- OpenCL reference parse ----
def opencl_ref():
    ref={}
    for l in open(f"{SWEEP}/sweep_results.txt"):
        m=re.match(r'^(\w{4})\s+([\d.]+)\s+(\d+)\s+\|\s+(-?[\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\w)\s+\|\s+(-?[\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\w)\s+\|\s+([\d.]+)',l)
        if m:
            idc=m.group(1)
            ref[idc]=dict(box=float(m.group(2)),ntet=int(m.group(3)),
                          tA=float(m.group(5)),tB=float(m.group(6)),trb=(m.group(7)=='Y'),
                          uA=float(m.group(9)),uB=float(m.group(10)),urb=(m.group(11)=='Y'),
                          scaf=float(m.group(12)))
            ref[idc]['quad']=quad(ref[idc]['trb'],ref[idc]['urb'])
    return ref

def classify_disagree(idc, trb, urb, tB, uB, o):
    """Why does CUDA quad != OpenCL quad? untet-variance vs tethered-diff vs both."""
    t_flip = (trb != o['trb']); u_flip = (urb != o['urb'])
    if t_flip and u_flip: return "both-flip"
    if u_flip: return f"untet-var(uB {uB:.2f}vs{o['uB']:.2f})"
    if t_flip: return f"teth-diff(tB {tB:.2f}vs{o['tB']:.2f})"
    return "-"

if __name__=="__main__":
    systems=sys.argv[1:]
    OREF=opencl_ref()
    if systems and systems[0]=="ALL":
        systems=[k for k in OREF]   # all that RAN in OpenCL M4
    rows=[]
    hdr=(f"{'id':5s} {'aff_t':>6s} {'tA':>5s} {'tB':>5s} {'rb':>2s} | {'aff_u':>6s} {'uA':>5s} {'uB':>5s} {'rb':>2s} | "
         f"{'scaf':>5s} | {'CUDAquad':>8s} {'OCLquad':>8s} {'Q':>2s} | {'oTB':>5s} {'dTB':>5s} | {'why-disagree':>22s} gpu")
    print(hdr)
    agree=0; total=0; teth_deltas=[]; qcounts={}
    for idc in systems:
        rt=run(idc,"teth"); ru=run(idc,"untet")
        if not rt.get('ok') or not ru.get('ok'):
            print(f"{idc:5s} FAIL teth={rt.get('err','')} untet={ru.get('err','')}")
            rows.append((idc,"FAIL",rt.get('err',''),ru.get('err','')))
            continue
        tA,tB,trb=recoverB(idc,rt['out']); uA,uB,urb=recoverB(idc,ru['out'])
        scaf,scafmax=scaffold_held(idc,rt['out'])
        cq=quad(trb,urb); o=OREF.get(idc,{}); oq=o.get('quad','?')
        ok=(cq==oq); agree+=ok; total+=1
        qcounts[cq]=qcounts.get(cq,0)+1
        # tethered-arm engine delta (skip clash poses aff>0 where RMSD is meaningless)
        dTB = abs(tB-o['tB']) if (o and rt['aff']<=0 and o['tA']<50) else None
        if dTB is not None: teth_deltas.append(dTB)
        why = "-" if ok else classify_disagree(idc,trb,urb,tB,uB,o)
        print(f"{idc:5s} {rt['aff']:6.1f} {tA:5.2f} {tB:5.2f} {'Y' if trb else 'n':>2s} | "
              f"{ru['aff']:6.1f} {uA:5.2f} {uB:5.2f} {'Y' if urb else 'n':>2s} | {scaf:5.2f} | "
              f"{cq:>8s} {oq:>8s} {'==' if ok else 'XX':>2s} | {o.get('tB',0):5.2f} "
              f"{(f'{dTB:.2f}' if dTB is not None else '  -- '):>5s} | {why:>22s} {rt.get('gpu')}")
        rows.append((idc,rt,ru,tA,tB,trb,uA,uB,urb,scaf,scafmax,cq,oq,ok,dTB))
    import statistics as st
    print(f"\nquadrant agreement: {agree}/{total}")
    print(f"CUDA 2x2: "+", ".join(f"{k}={v}" for k,v in sorted(qcounts.items())))
    if teth_deltas:
        print(f"tethered-arm |CUDA tB - OpenCL tB| (non-clash): median={st.median(teth_deltas):.3f} "
              f"mean={st.mean(teth_deltas):.3f} max={max(teth_deltas):.3f} n={len(teth_deltas)} "
              f"(<=0.5 count={sum(d<=0.5 for d in teth_deltas)})")
