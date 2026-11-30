"""Frozen-controller evaluation on five preselected terrain/push conditions."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from experiments.common import load_policy, make_env
from experiments.metrics import compute_metrics
from integration.nav_stack import NavConfig, NavigationStack
from integration.adaptive_residual import AdaptiveConfig
from simulation.scenarios import scenario_challenge
from adaptive_control.disturbance import Push

CONDITIONS = {20:(0,-25),21:(0,25),22:(0,-35),23:(-25,0),24:(25,0)}
CONTROLLERS = ('classical','safety_only','random_residual','learned_residual')

class RandomResidual:
    """Independent uniform actions at each policy step; fixed RNG seed."""
    def __init__(self, seed, dim):
        self.rng = np.random.default_rng(seed)
        self.dim = dim
    def __call__(self, obs):
        return self.rng.uniform(-1, 1, self.dim)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true', help='Only seed 20, all four controllers')
    ap.add_argument('--policy', default='results/logs/a2c_go1_cuda.pt')
    ap.add_argument('--out', default='results/robustness_ablation')
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(args.policy)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    manifest = dict(conditions={str(k):v for k,v in CONDITIONS.items()}, controllers=CONTROLLERS,
                    checkpoint_sha256=digest, push_start=6., push_duration=.2,
                    residual_alpha=.2, gain_min=.25, gain_max=.5, v_ref=.30,
                    max_forward=.35, random_policy='iid uniform [-1,1], seed=100000+terrain_seed')
    mp = out/'protocol.json'
    if mp.exists() and json.loads(mp.read_text()) != json.loads(json.dumps(manifest)):
        raise RuntimeError('Protocol changed; choose a new --out directory')
    mp.write_text(json.dumps(manifest,indent=2))
    csvpath = out/'runs.csv'
    completed = set()
    if csvpath.exists():
        with csvpath.open(newline='') as f:
            completed = {(int(r['seed']),r['controller']) for r in csv.DictReader(f)}
    learned = load_policy(checkpoint)
    for seed, (fx,fy) in CONDITIONS.items():
        if args.smoke and seed != 20:
            continue
        for name in CONTROLLERS:
            if (seed,name) in completed:
                print('Skipping completed:',seed,name,flush=True)
                continue
            start = time.perf_counter()
            sc = scenario_challenge(seed)
            sc.disturbances.pushes[:] = [Push(6.,.2,np.array([fx,fy,0.]))]
            env = make_env(sc,'foothold',randomize=False,max_time=80.,seed=seed)
            residual = name in ('random_residual','learned_residual')
            cfg = NavConfig(use_mrac=True,max_time=70.,v_ref=.30,max_forward=.35,
                            residual_alpha=.2,adaptive=AdaptiveConfig(enabled=residual,safety=name!='classical'))
            policy = learned if name=='learned_residual' else RandomResidual(100000+seed,env.act_dim) if name=='random_residual' else None
            print('Running:',seed,name,(fx,fy),flush=True)
            try:
                log = NavigationStack(env,sc,cfg,policy).run()
                row = dict(seed=seed,controller=name,push_x=fx,push_y=fy,**compute_metrics(log),
                           max_roll_deg=float(np.max(np.abs(np.degrees(log['rpy'][:,0])))),
                           max_pitch_deg=float(np.max(np.abs(np.degrees(log['rpy'][:,1])))),
                           wall_seconds=time.perf_counter()-start)
                np.savez_compressed(out/f'{seed}_{name}.npz', **{k:v for k,v in log.items() if isinstance(v,np.ndarray)})
                with csvpath.open('a',newline='') as f:
                    writer=csv.DictWriter(f,fieldnames=list(row))
                    if f.tell()==0: writer.writeheader()
                    writer.writerow(row)
                print(row,flush=True)
            finally:
                env.close()
    print('Results:',csvpath.resolve())

if __name__=='__main__':
    main()
