"""Independent reconstruction of Wei, Yu & Yuan, arXiv:2407.04521v3, §6.2 and App. B.

Python 3.10, NumPy and JAX. Run train separately for mfg/mfc, then export.
Each optimizer step uses one complete episode of 20 perturbed policies.
Checkpoints are numerical arrays; no pickle or author weights are required.
"""
import argparse
from functools import partial
import json
import os
from pathlib import Path
import time

import numpy as np
import jax
import jax.numpy as jp
from jax import lax

T, DT, STEPS, BETA = 5.0, 0.05, 100, 0.1
N, M, RANK, WIDTH = 64, 20, 16, 64
GAMMA, SCALE = 2.0, 1000.0
INITIAL = np.array([-2, 0], np.float32)
TARGET = np.array([2, 0], np.float32)
CENTERS = jp.array(np.stack(np.meshgrid(np.linspace(-8, 4, 5), np.linspace(-8, 4, 5)), -1).reshape(-1, 2), jp.float32)
TRAIN_SEED, VALIDATION_SEED, EVALUATION_SEED = 62026, 162026, 262026


def dense_init(rng, ni, no, scale=None):
    sd = np.sqrt(2 / (ni + no)) if scale is None else scale
    return (jp.array(rng.normal(0, sd, (ni, no)), jp.float32), jp.zeros(no))


def initialize():
    rng = np.random.default_rng(TRAIN_SEED)
    value = [dense_init(rng, 36, WIDTH), dense_init(rng, WIDTH, WIDTH), dense_init(rng, WIDTH, 1)]
    actor = [dense_init(rng, 13, WIDTH), dense_init(rng, WIDTH, WIDTH)]
    # s(x) cancels exactly in the normalized q_d for the uniform test shifts.
    # Omitting its inactive output weights leaves the active equations unchanged.
    nout = 2 + 3 + RANK + 2 * RANK
    w, b = dense_init(rng, WIDTH, nout, 0.02)
    # Initial action mean is zero up to the small finite-rank population head.
    w = w.at[:, :5].set(0)
    b = b.at[2:5].set(jp.array([np.log(np.expm1(np.log(2) + 0.7)), 0.0,
                                  np.log(np.expm1(np.log(2) + 0.7))]))
    return (value, actor + [(w, b)])


def dense(x, layer):
    return x @ layer[0] + layer[1]


def hidden(x, net):
    return jp.tanh(dense(jp.tanh(dense(x, net[0])), net[1]))


def terminal(x):
    return -5.0 * jp.sum((x - TARGET) ** 2, -1) - 0.05 * jp.sum(x ** 2, -1)


def local_features(x, population, t):
    """x [batch,query,2]; population [batch,N,2]. Includes diagonal kernel for population queries."""
    mu = population.mean(-2, keepdims=True)
    var = jp.mean((population - mu) ** 2, axis=-2, keepdims=True)
    delta = population[:, None, :, :] - x[:, :, None, :]
    kernel = jp.exp(-jp.sum(delta ** 2, axis=-1) / (2 * 0.8**2))
    density = kernel.mean(-1, keepdims=True)
    gradient = jp.mean(delta * kernel[..., None], -2) / 0.8**2
    scalar = jp.ones_like(density)
    z = jp.concatenate([scalar, scalar * t, x, x - TARGET, mu + 0*x, var + 0*x,
                        density, gradient], -1)
    return z


def vfeatures(x, pop, z, t):
    emb = jp.exp(-jp.sum((pop[:, :, None, :] - CENTERS) ** 2, -1) / 2).mean(1)
    ones = jp.ones_like(x[..., :1])
    return jp.concatenate([x, jp.sum((x-TARGET)**2, -1, keepdims=True),
                           jp.sum(x**2, -1, keepdims=True), t*ones, (T-t)*ones,
                           z[..., 6:11], emb], -1)


def actor_terms(params, local, pool, cooperative):
    """Inputs are local hidden features and average population hidden features."""
    a_head = dense(local, params[-1])
    p_head = dense(pool, params[-1])
    nu = a_head[..., :2]
    d1 = jax.nn.softplus(a_head[..., 2]) - jp.log(2.0)
    off = a_head[..., 3]
    d2 = jax.nn.softplus(a_head[..., 4]) - jp.log(2.0)
    p11, p12, p22 = d1*d1+0.01, d1*off, off*off+d2*d2+0.01
    # Symmetric precision [[p11,p12],[p12,p22]], broadcast over queries.
    det = p11*p22-p12*p12
    u = a_head[..., 5:5+RANK]
    c = a_head[..., 5+RANK:].reshape(a_head.shape[:-1]+(RANK,2))
    u_bar = p_head[..., 5:5+RANK]
    c_bar = p_head[..., 5+RANK:].reshape(p_head.shape[:-1]+(RANK,2))
    correction = jp.sum(c*u_bar[..., None], -2) if cooperative else jp.zeros_like(nu)
    nat = nu + correction
    mean = jp.stack([p22*nat[...,0]-p12*nat[...,1], p11*nat[...,1]-p12*nat[...,0]], -1)/det[...,None]
    return mean, (p11,p12,p22,det), correction, u, c_bar


def gaussian(mean, precision, noise):
    a,b,c,det = precision
    # P=L L^T. Draw via L^{-T} z.
    second = noise[...,1]*jp.sqrt(a/det)
    first = noise[...,0]/jp.sqrt(a)-b/a*second
    return mean+jp.stack([first,second],-1)


def q_value(params, zrep, zpop, action, shift, cooperative):
    # Pool before the linear u and C heads; the same function as averaging heads.
    pooled = hidden(zpop, params).mean(-2)
    mean, p, correction, u, cbar = actor_terms(params, hidden(zrep, params), pooled, cooperative)
    a,b,c,det = p
    diff = action-mean
    quadratic = a*diff[...,0]**2+2*b*diff[...,0]*diff[...,1]+c*diff[...,1]**2
    log_pi = 0.5*jp.log(det)-jp.log(2*jp.pi)-0.5*quadratic
    shift_term = jp.sum(u*jp.sum(cbar*shift[...,None,:],-1),-1)
    # Equivalent to Appendix B.2 after its scalar on-policy normalization.
    return GAMMA/SCALE*(log_pi-jp.sum(correction*diff,-1)+shift_term)


def random_input(rng, shape, prob=None):
    noise = rng.standard_normal(shape+(2,), dtype=np.float32)
    jump = rng.poisson(0.5*DT, shape).astype(np.float32)
    env = (0.2*np.sqrt(DT)*rng.standard_normal(shape+(2,),dtype=np.float32)
           +0.1*np.sqrt(jump[...,None])*rng.standard_normal(shape+(2,),dtype=np.float32))
    if prob is None:
        return noise, env.astype(np.float32)
    mask=rng.random(shape+(N,), dtype=np.float32)<prob
    shift=0.05*rng.standard_normal((shape[1],2),dtype=np.float32)
    return noise, env.astype(np.float32), mask, shift


@partial(jax.jit, static_argnames=("cooperative",))
def sample(params, atoms, noise, env, mask, shift, cooperative):
    def step(x, args):
        t, old, replace, eps, dw = args
        pop = jp.where(replace[...,None], x[:,None,:], old)
        zrep = local_features(x[:,None,:], pop,t)[:,0,:]
        zpop = local_features(pop,pop,t)
        rep_h = hidden(zrep,params)
        # For MFG, mean uses only the local coefficients.
        avg_h = hidden(zpop,params).mean(-2) if cooperative else jp.zeros_like(rep_h)
        mean,p,*_ = actor_terms(params,rep_h,avg_h,cooperative)
        action = gaussian(mean+shift,p,eps)
        r = -0.5*jp.sum(action**2,-1)-100*zrep[:,10]
        return x+DT*action+dw, (pop,zrep,zpop,vfeatures(x,pop,zrep,t),action,r)
    final, vals=lax.scan(step,jp.tile(INITIAL,(M,1)),
                         (jp.arange(STEPS)*DT,atoms,mask,noise,env))
    return final, vals


def estimated_value(params, features, t):
    x=features[...,:2]
    return ((1-t/T)*dense(hidden(features,params),params[-1])[...,0]
            +t/T*terminal(x)/SCALE)


@partial(jax.jit, static_argnames=("cooperative",))
def update(params, first, second, episode, final, zrep, zpop, vf, action, reward, shift, cooperative):
    # Chunk the gradient by time to bound peak activation memory at the full 64-atom setting.
    t=jp.arange(STEPS)[:,None]*DT
    val=estimated_value(params[0],vf,t)
    vnext=jp.concatenate((val[1:],terminal(final)[None,:]/SCALE),0)
    def accumulate(total,batch):
        zr,zp,f,a,r,vn,tb=batch
        def loss(par):
            v=estimated_value(par[0],f,tb)
            q=q_value(par[1],zr,zp,a,shift,cooperative)
            residual=lax.stop_gradient(vn-v+(r/SCALE-BETA*v-q)*DT)
            return -jp.mean(jp.exp(-BETA*tb)*residual*(v+q))
        g=jax.grad(loss)(params)
        return jax.tree.map(lambda s,x:s+x/10,total,g), None
    arr=(zrep,zpop,vf,action,reward,vnext,t)
    batches=tuple(x.reshape((10,STEPS//10)+x.shape[1:]) for x in arr)
    grad,_=lax.scan(accumulate,jax.tree.map(jp.zeros_like,params),batches)
    first=jax.tree.map(lambda v,g:0.9*v+0.1*g,first,grad)
    second=jax.tree.map(lambda v,g:0.999*v+0.001*g*g,second,grad)
    rate=0.0005*episode**-0.6
    new=jax.tree.map(lambda p,m,v:p-rate*(m/(1-0.9**episode))/(jp.sqrt(v/(1-0.999**episode))+1e-8),
                     params,first,second)
    return new,first,second


@partial(jax.jit, static_argnames=("cooperative","uncontrolled"))
def rollout(params, noise, env, cooperative, uncontrolled=False):
    """64 population particles + independent representative particle (last index)."""
    def step(state,args):
        x,crowd,effort,entropy=state
        t,eps,dw=args
        z=local_features(x,x[:,:N,:],t)
        h=hidden(z,params)
        mean,p,*_=actor_terms(params,h,h[:,:N,:].mean(1,keepdims=True),cooperative)
        act=jp.zeros_like(mean) if uncontrolled else gaussian(mean,p,eps)
        flow=jp.exp(-BETA*t)*DT
        crowd=crowd+flow*100*z[...,10]
        effort=effort+flow*0.5*jp.sum(act**2,-1)
        if not uncontrolled:
            entropy=entropy+flow*GAMMA*(jp.log(2*jp.pi*jp.e)-0.5*jp.log(p[3]))
        nxt=(x+DT*act+dw,crowd,effort,entropy)
        return nxt,nxt[:3]
    x0=jp.broadcast_to(jp.array(INITIAL),noise.shape[1:])
    zeros=jp.zeros(x0.shape[:-1])
    last,frames=lax.scan(step,(x0,zeros,zeros,zeros),(jp.arange(STEPS)*DT,noise,env))
    x,c,e,en=last
    distance=jp.linalg.norm(x-TARGET,axis=-1)
    target_cost=jp.exp(-BETA*T)*5*distance**2
    confinement=jp.exp(-BETA*T)*0.05*jp.sum(x**2,axis=-1)
    terminal_cost=-jp.exp(-BETA*T)*terminal(x)
    stats=jp.stack([distance,c,e,en-c-e-terminal_cost,terminal_cost,target_cost,confinement],axis=-1)
    return stats,frames


def evaluate(params, cooperative, seed, count, record=False, uncontrolled=False):
    rng=np.random.default_rng(seed)
    results=[]
    replays=None
    for i in range(0,count,4):
        n=min(4,count-i)
        noise,env=random_input(rng,(STEPS,n,N+1))
        stats,frames=rollout(params,noise,env,cooperative,uncontrolled)
        results.append(np.asarray(stats))
        if i==0 and record:
            x,c,e=(np.asarray(f)[:,0,:N] for f in frames)
            x=np.concatenate((np.broadcast_to(INITIAL,(1,N,2)),x),axis=0)
            replays=dict(positions=x.round(4).astype(float).round(4).tolist(),
                         distance=np.linalg.norm(x-TARGET,axis=-1).mean(1).astype(float).round(5).tolist(),
                         crowd=np.r_[0,c.mean(1)].astype(float).round(5).tolist(),
                         control=np.r_[0,e.mean(1)].astype(float).round(5).tolist())
    return np.concatenate(results,axis=0),replays


def save_net(path,params):
    arrays={f"p{i}":np.asarray(leaf) for i,leaf in enumerate(jax.tree.leaves(params))}
    with path.with_suffix(".pending").open("wb") as stream:
        np.savez_compressed(stream,**arrays)
    os.replace(path.with_suffix(".pending"),path)


def load_net(path):
    leaves,tree=jax.tree.flatten(initialize())
    with np.load(path) as data:
        return jax.tree.unflatten(tree,[jp.array(data[f"p{i}"]) for i in range(len(leaves))])


def train(args):
    params=initialize()
    m=jax.tree.map(jp.zeros_like,params)
    v=jax.tree.map(jp.zeros_like,params)
    atoms=jp.broadcast_to(jp.array(INITIAL),(STEPS,M,N,2))
    rng=np.random.default_rng(TRAIN_SEED+1)
    cooperative=args.mode=="mfc"
    best=-np.inf
    log=[]
    start=time.monotonic()
    for j in range(1,args.episodes+1):
        noise,env,mask,shift=random_input(rng,(STEPS,M),j**-0.6)
        final,(atoms,zr,zp,vf,actions,reward)=sample(params[1],atoms,noise,env,mask,shift,cooperative)
        params,m,v=update(params,m,v,j,final,zr,zp,vf,actions,reward,shift,cooperative)
        jax.block_until_ready(params)
        if j in (1,5,10) or j%50==0: print(args.mode,j,round(time.monotonic()-start,1),flush=True)
        if j%50==0 or j==args.episodes:
            stats,_=evaluate(params[1],cooperative,VALIDATION_SEED,32)
            values=stats[:,-1,:].mean(axis=0).astype(float)
            score=values[3]
            if not np.isfinite(score): raise FloatingPointError(f"nonfinite validation at {j}")
            if score>best:
                best=score
                save_net(args.work/f"{args.mode}-best.npz",params)
            log.append(dict(episode=j,regularized_reward=score,distance=values[0],crowd=values[1],control=values[2]))
            (args.work/f"{args.mode}-validation.json").write_text(json.dumps(log,indent=2),encoding="utf-8")


METRICS = ("distance", "crowd", "control", "reward", "terminal_cost",
           "terminal_target_cost", "terminal_confinement")


def summarize(rollouts):
    """Use independent rollouts as the sampling unit, including for paired differences."""
    result = {}
    for index, key in enumerate(METRICS):
        values = rollouts[:, index]
        result[key] = {
            "mean": float(values.mean()),
            "se": float(values.std(ddof=1) / np.sqrt(len(values))),
        }
    return result


def export(args):
    metrics = {
        "seeds": {"train": TRAIN_SEED, "validation": VALIDATION_SEED, "evaluation": EVALUATION_SEED},
        "replicates": 64, "particles": N, "steps": STEPS, "dt": DT,
        "columns": METRICS, "methods": {},
    }
    replay = {
        "times": np.round(np.arange(STEPS+1)*DT, 2).tolist(),
        "seed": EVALUATION_SEED, "start": INITIAL.tolist(), "target": TARGET.tolist(),
    }
    # Reference values are used only in this reporting function.
    paper_rows = {
        "mfg": [1.54, 167.85, 18.81, -162.92, 8.79],
        "mfc": [2.04, 150.83, 25.70, -160.06, 16.32],
        "no_control": [4.01, 300.60, 0.00, -350.34, 49.61],
    }
    paper_fields = ("distance", "crowd", "control", "reward", "terminal_target_cost")
    metrics["paper_table_3"] = {key: dict(zip(paper_fields, row)) for key, row in paper_rows.items()}
    population, representative = {}, {}
    for mode in ("mfg", "mfc", "no_control"):
        baseline = mode == "no_control"
        params = initialize() if baseline else load_net(args.work / f"{mode}-best.npz")
        data, frames = evaluate(params[1], mode == "mfc", EVALUATION_SEED, 64,
                                record=not baseline, uncontrolled=baseline)
        individual_samples = data[:, -1, :]
        population_samples = data[:, :N, :].mean(axis=1)
        representative[mode] = individual_samples
        population[mode] = population_samples
        np.savez_compressed(args.work / f"{mode}-evaluation.npz",
                            representative=individual_samples, population=population_samples)
        entry = {"representative": summarize(individual_samples),
                 "population": summarize(population_samples)}
        if not baseline:
            history = json.loads((args.work / f"{mode}-validation.json").read_text())
            best = max(history, key=lambda row: row["regularized_reward"])
            entry.update(episodes=history[-1]["episode"], selected_episode=best["episode"])
            replay[mode] = frames
        metrics["methods"][mode] = entry
    metrics["paired_population_mfc_minus_mfg"] = summarize(population["mfc"] - population["mfg"])
    metrics["paired_representative_mfc_minus_mfg"] = summarize(representative["mfc"] - representative["mfg"])
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in [("replay", replay), ("metrics", metrics)]:
        encoded = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        (args.out / f"{name}.json").write_text(encoded, encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("train","export"))
    parser.add_argument("--mode",choices=("mfg","mfc"),default="mfc")
    parser.add_argument("--episodes",type=int,default=5000)
    parser.add_argument("--work",type=Path,default=Path("crowd-training"))
    parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args()
    args.work.mkdir(parents=True,exist_ok=True)
    if args.command=="train": train(args)
    else: export(args)
