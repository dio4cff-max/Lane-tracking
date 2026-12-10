#!/usr/bin/env python3
"""params.yaml for hdm_node on the real robot: hdm.yaml defaults + site file + robot.yaml + mount.yaml
(+ route / lane alpha overrides).

    make_params.py OUT.yaml --robot robot.yaml --mount mount.yaml [--site ../hdm_node/config/hospital.yaml]
                   [--route "left@1:17.1;..."] [--alpha 0.4] [--lane-correction]
"""
import argparse
import os

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))


def merge(a, b):
    for k, v in (b or {}).items():
        a[k] = merge(a.get(k, {}) or {}, v) if isinstance(v, dict) else v
    return a


ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--base", default=os.path.join(HERE, "../hdm_node/config/hdm.yaml"))
ap.add_argument("--site", default=os.path.join(HERE, "../hdm_node/config/hospital.yaml"))
ap.add_argument("--robot", required=True)
ap.add_argument("--mount", required=True)
ap.add_argument("--route")
ap.add_argument("--alpha", type=float)
ap.add_argument("--lane-correction", action="store_true")
a = ap.parse_args()
p = {}
for f in (a.base, a.site, a.robot, a.mount):
    merge(p, yaml.safe_load(open(f)))
if a.route:
    p["route"] = a.route
if a.alpha is not None:
    p.setdefault("lane", {})["alpha"] = a.alpha
if a.lane_correction:
    p["lane_correction"] = dict(enabled=True)
with open(a.out, "w") as f:
    f.write(f"# make_params.py: {a.base} + {a.site} + {a.robot} + {a.mount}\n")
    yaml.safe_dump(p, f, sort_keys=False, allow_unicode=True)
print(f"wrote {a.out}: robot {p['robot']['width']} x {p['robot']['length']} m, mount {p['mount']}, route '{p.get('route', '')}'")
