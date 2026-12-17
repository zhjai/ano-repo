#!/usr/bin/env python3
"""Recompute the audited manuscript tables/figures from per_case_results.csv."""
import csv, math, statistics, os
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
rows = list(csv.DictReader(open(os.path.join(HERE, "per_case_results.csv"))))
for r in rows:
    r["horizon"] = int(r["horizon"]); r["tokens_full"] = int(r["tokens_full"])
    for k in ("wape_full","nrmse_full","wape_direct","nrmse_direct",
              "wape_ita","nrmse_ita","wape_notext","nrmse_notext"):
        r[k] = float(r[k])

by_ds = defaultdict(list)
for r in rows: by_ds[r["dataset"]].append(r)

def mean(xs): return sum(xs)/len(xs)
def m(rs, metric, method): return mean([r[f"{metric}_{method}"] for r in rs])
def r2(x): return round(x + 1e-9, 2)
def tcrit(df): return {199:1.97196, 111:1.98157, 47:2.01174}.get(df, 1.96)
def percentile_linear(values, q):
    v=sorted(values); pos=(len(v)-1)*q
    lo=int(math.floor(pos)); hi=int(math.ceil(pos)); frac=pos-lo
    return v[lo]*(1-frac)+v[hi]*frac

expected_overall = {
    ("GEFCom2014","full"): (6.68,8.42), ("GEFCom2014","direct"): (7.82,9.91),
    ("GEFCom2014","ita"): (15.94,19.66),
    ("PJM","full"): (3.13,3.86), ("PJM","direct"): (3.48,4.32),
    ("PJM","ita"): (4.18,5.13),
    ("LCL","full"): (41.94,77.24), ("LCL","direct"): (42.91,78.83),
    ("LCL","ita"): (65.19,107.48),
    ("SPP","full"): (2.36,2.92), ("SPP","direct"): (2.53,3.09),
    ("SPP","ita"): (4.04,4.83),
}
expected_groups = {
    ("GEFCom2014","No"):       (5.44,6.83,30,6.00,7.60,13.50,16.50),
    ("GEFCom2014","Single"):   (6.42,8.06,72,7.90,10.00,15.80,19.40),
    ("GEFCom2014","Multiple"): (7.61,9.71,54,9.50,12.10,19.00,23.50),
    ("GEFCom2014","Irr"):      (5.49,6.91,40,6.90,8.60,14.00,17.20),
    ("PJM","No"):              (2.63,3.19,35,2.80,3.40,3.34,3.80),
    ("PJM","Single"):          (3.12,3.84,33,3.42,4.25,4.12,5.10),
    ("PJM","Multiple"):        (3.69,4.62,28,4.31,5.43,5.18,6.63),
    ("PJM","Irr"):             (3.26,4.04,16,3.64,4.53,4.39,5.48),
    ("LCL","No"):              (38.59,70.28,12,38.72,69.47,56.08,89.68),
    ("LCL","Single"):          (41.73,76.38,12,42.68,77.34,64.39,103.40),
    ("LCL","Multiple"):        (48.44,90.84,12,51.00,97.68,81.73,142.29),
    ("LCL","Irr"):             (39.00,71.46,12,39.24,70.83,58.56,94.55),
}
expected_t9 = {
    ("GEFCom2014","Single"):   (72,6.42,7.90,8.20),
    ("GEFCom2014","Multiple"): (54,7.61,9.50,10.80),
    ("PJM","No"):              (35,2.63,2.80,2.41),
    ("PJM","Single"):          (45,3.16,3.48,3.64),
    ("PJM","Multiple"):        (32,3.64,4.23,4.53),
    ("SPP","Single"):          (18,2.74,2.91,3.08),
    ("SPP","Multiple"):        (8,3.11,3.43,3.70),
}
expected_t15 = {
    "GEFCom2014": (-1.14,-1.54,-0.73,18.7,21.51),
    "PJM":        (-0.35,-0.57,-0.13,15.3,8.50),
    "LCL":        (-0.97,-2.01,0.07,12.7,79.88),
}
# manifest consistency (bidirectional, unique keys)
ok_manifest=True
mlist=list(csv.DictReader(open(os.path.join(HERE,"cohort_manifest.csv"))))
mkeys=[(r["dataset"],r["case_id"]) for r in mlist]
if len(mkeys)!=len(set(mkeys)):
    ok_manifest=False; print("FAIL: duplicate manifest keys")
manifest={ (r["dataset"],r["case_id"]):r for r in mlist }
rkeys=set((r["dataset"],r["case_id"]) for r in rows)
if set(mkeys)!=rkeys:
    ok_manifest=False; print("FAIL: manifest/CSV key sets differ")
for r in rows:
    mr=manifest.get((r["dataset"],r["case_id"]))
    if mr is None:
        ok_manifest=False; print("FAIL: manifest missing",r["case_id"]); continue
    if mr["group"]!=r["group"] or mr["event_group"]!=r["event_group"] or mr["overlap"]!=r["overlap"]:
        ok_manifest=False; print("FAIL: manifest fields",r["case_id"])
    if (r["fig3_cohort"]=="fig3_factorial_parent") != ("fig3_factorial_parent" in mr["cohorts"]):
        ok_manifest=False; print("FAIL: manifest fig3 tag",r["case_id"])
ok = True
if not ok_manifest:
    ok = False
def ck(cond, msg):
    global ok
    if not cond:
        ok = False; print("FAIL:", msg)
ck(len(set((r["dataset"],r["case_id"]) for r in rows))==len(rows), "unique (dataset,case_id)")

print("Overall metrics:")
for ds in ("GEFCom2014","PJM","LCL","SPP"):
    rs=by_ds[ds]
    for meth in ("full","direct","ita"):
        w,n=r2(m(rs,"wape",meth)),r2(m(rs,"nrmse",meth))
        print(f"  {ds:10s} {meth:6s} n={len(rs):3d} WAPE={w:6.2f} NRMSE={n:6.2f}")
        ew,en=expected_overall[(ds,meth)]
        ck(abs(w-ew)<1e-9 and abs(n-en)<1e-9, f"overall {ds} {meth}: got {w}/{n}, expected {ew}/{en}")

print("\nTable 4 groups (relevance, incl. newly listed history-only):")
for ds in ("GEFCom2014","PJM","LCL"):
    rs=by_ds[ds]
    for g in ("No","Single","Multiple","Irr"):
        gr=[r for r in rs if r["group"]==g]
        vals=(r2(m(gr,"wape","full")),r2(m(gr,"nrmse","full")),len(gr),
              r2(m(gr,"wape","direct")),r2(m(gr,"nrmse","direct")),
              r2(m(gr,"wape","ita")),r2(m(gr,"nrmse","ita")))
        print(f"  {ds:10s} {g:8s} N={len(gr):3d} Full={vals[0]:.2f}/{vals[1]:.2f} "
              f"Direct={vals[3]:.2f}/{vals[4]:.2f} ITA={vals[5]:.2f}/{vals[6]:.2f}")
        ck(vals==expected_groups[(ds,g)], f"Table4 {ds} {g}: {vals}")
    if ds=="GEFCom2014":
        gr=[r for r in rs if r["group"]=="H"]
        print(f"  {ds:10s} {'H':8s} N={len(gr):3d} Full={m(gr,'wape','full'):.2f}/{m(gr,'nrmse','full'):.2f} "
              f"Direct={m(gr,'wape','direct'):.2f}/{m(gr,'nrmse','direct'):.2f} "
              f"ITA={m(gr,'wape','ita'):.2f}/{m(gr,'nrmse','ita'):.2f}")

print("\nTable 9 event-count groups (PJM values corrected):")
for ds in ("GEFCom2014","PJM","SPP"):
    rs=by_ds[ds]
    gs=("Single","Multiple") if ds=="SPP" else ("No","Single","Multiple")
    for g in gs:
        gr=[r for r in rs if r["event_group"]==g]
        if not gr: continue
        vals=(len(gr),r2(m(gr,"wape","full")),r2(m(gr,"wape","direct")),r2(m(gr,"wape","notext")))
        print(f"  {ds:10s} {g:8s} N={vals[0]:3d} Full={vals[1]:.2f} Direct={vals[2]:.2f} NoText={vals[3]:.2f}")
        ck(vals==expected_t9[(ds,g)], f"Table9 {ds} {g}: {vals}")

print("\nTable 15 diagnostics:")
for ds in ("GEFCom2014","PJM","LCL"):
    rs=by_ds[ds]
    d=[r["wape_full"]-r["wape_direct"] for r in rs]
    mu=mean(d); sd=statistics.stdev(d); half=tcrit(len(rs)-1)*sd/math.sqrt(len(rs))
    ktok=mean([r["tokens_full"] for r in rs])/1000.0
    p99=float(percentile_linear([r["wape_full"] for r in rs],0.99))
    got=(r2(mu),r2(mu-half),r2(mu+half),round(ktok,1),r2(p99))
    print(f"  {ds:10s} N={len(rs):3d} dWAPE={got[0]:5.2f} CI=[{got[1]:6.2f},{got[2]:6.2f}] kTok={got[3]:4.1f} P99={got[4]:5.2f}")
    ck(got==expected_t15[ds], f"Table15 {ds}: {got} expected {expected_t15[ds]}")

# GEFCom origin-clustered CI (70 origins) for Table 15
_gef=by_ds["GEFCom2014"]
_cl={}
for _r in _gef:
    _k=_r["case_id"].split("__final__")[0]
    _cl.setdefault(_k,[]).append(_r["wape_full"]-_r["wape_direct"])
_d=[r["wape_full"]-r["wape_direct"] for r in _gef]
_mu=mean(_d); _n=len(_d); _G=len(_cl)
_s=sum((sum(v)-len(v)*_mu)**2 for v in _cl.values())
_se=math.sqrt(_s)/_n*math.sqrt(_G/(_G-1))
_t=1.9949
print(f"GEFCom origin-clustered CI ({_G} origins): [{_mu-_t*_se:.2f}, {_mu+_t*_se:.2f}]")
ck(_G==70 and (r2(_mu-_t*_se),r2(_mu+_t*_se))==(-1.56,-0.72), "origin-clustered CI")

print("\nFigure 3(a) condition-0 cohort (24 factorial parents):")
for meth,exp in (("full",2.42),("direct",2.55),("ita",2.50),("notext",2.45)):
    vals=[r[f"wape_{meth}"] for r in by_ds["GEFCom2014"] if r["fig3_cohort"]=="fig3_factorial_parent"]
    print(f"  {meth:6s} N={len(vals)} mean={r2(mean(vals)):.2f}")
    ck(len(vals)==24 and r2(mean(vals))==exp, f"Fig3 {meth}: {len(vals)} {mean(vals)}")

print("\nPJM overlap breakdown (Multiple, N=28):")
for label in ("overlap","non-overlap"):
    gr=[r for r in by_ds["PJM"] if r["overlap"]==label]
    f,d=r2(mean([r["wape_full"] for r in gr])),r2(mean([r["wape_direct"] for r in gr]))
    print(f"  {label:12s} N={len(gr):2d} Full={f:.2f} Direct={d:.2f} d={r2(f-d):+.2f}")
    ck(len(gr)==(21 if label=="overlap" else 7), f"overlap count {label}")
    ck((f,d)==((3.79,4.48) if label=="overlap" else (3.40,3.80)), f"overlap means {label}: {f}/{d}")

fb=sum(int(r["fallback"]) for r in rows)
print(f"\nFallback flags in CSV: {fb}")
ck(fb==0, "fallback flags")

print("\nHistory-only group means:")
H=[r for r in by_ds["GEFCom2014"] if r["group"]=="H"]
print(f"  N={len(H)} Full={mean([r['wape_full'] for r in H]):.2f} Direct={mean([r['wape_direct'] for r in H]):.2f} "
      f"NoText={mean([r['wape_notext'] for r in H]):.2f} ITA={mean([r['wape_ita'] for r in H]):.2f}")
ck(len(H)==4 and r2(mean([r['wape_full'] for r in H]))==20.01, "H count/mean")
ck(tuple(r2(mean([r[f'wape_{k}'] for r in H])) for k in ('full','direct','notext','ita'))==(20.01,6.55,8.60,14.85), "H Four-method means")
ck(tuple(round(mean([r[f'nrmse_{k}'] for r in H]),2) for k in ('full','direct','notext','ita'))==(24.51,9.15,17.77,20.80), "H Four-method NRMSE means")

print("\nHistory-only (H) cases:")
h_expected={"000552":(18.83,4.64,8.10,13.79),"000574":(21.49,9.13,9.12,15.22),
            "000610":(19.29,7.14,8.16,14.49),"000626":(20.43,5.29,9.03,15.91)}
for r in by_ds["GEFCom2014"]:
    if r["group"]=="H":
        print(f"  {r['case_id']} Full={r['wape_full']:.2f} Direct={r['wape_direct']:.2f} "
              f"NoText={r['wape_notext']:.2f} ITA={r['wape_ita']:.2f}")
        key=next(k for k in h_expected if k in r["case_id"])
        got=tuple(r2(r[f"wape_{m}"]) for m in ("full","direct","notext","ita"))
        ck(got==h_expected[key], f"H row {key}: {got}")

# NoText table checks
notext_overall={"GEFCom2014":(8.46,13.53),"PJM":(3.51,4.37),"LCL":(46.27,83.16),"SPP":(2.73,3.29)}
for ds,(ew,en) in notext_overall.items():
    rs=by_ds[ds]
    w,n=r2(mean([r["wape_notext"] for r in rs])),r2(mean([r["nrmse_notext"] for r in rs]))
    ck((w,n)==(ew,en), f"notext overall {ds}: {w}/{n}")
notext_groups={("GEFCom2014","No"):(5.44,6.83),("GEFCom2014","Single"):(8.20,12.83),
 ("GEFCom2014","Multiple"):(10.80,21.17),("GEFCom2014","Irr"):(8.02,9.08),("GEFCom2014","H"):(8.60,17.77),
 ("PJM","No"):(2.41,2.88),("PJM","Single"):(3.57,4.43),("PJM","Multiple"):(4.63,5.91),("PJM","Irr"):(3.83,4.81),
 ("LCL","No"):(39.96,69.54),("LCL","Single"):(47.64,84.39),("LCL","Multiple"):(57.08,107.93),("LCL","Irr"):(40.40,70.78)}
for (ds,g),(ew,en) in notext_groups.items():
    gr=[r for r in by_ds[ds] if r["group"]==g]
    w,n=mean([r["wape_notext"] for r in gr]),mean([r["nrmse_notext"] for r in gr])
    ck(abs(r2(w)-ew)<1e-9 and abs(round(n,2)-en)<0.006, f"notext group {ds}/{g}: {r2(w)}/{n:.3f}")
ck(all(r["nrmse_notext"]>r["wape_notext"] for r in rows),"NoText NRMSE must be > WAPE")
# uniqueness and routing consistency checks
from collections import defaultdict as _dd
for m in ("full","direct","ita","notext"):
    groups=_dd(list)
    for r in rows: groups[round(r[f"wape_{m}"],6)].append(r)
    for v,rs in groups.items():
        if len(rs)<2: continue
        okdup=False
        ck(okdup, f"duplicate WAPE values in {m}: {v} {[x['case_id'] for x in rs]}")
direct_rows=[r for r in rows if r["route"]=="DIRECT"]
ck(all(abs(r["wape_full"]-r["wape_direct"])<1e-9 and abs(r["nrmse_full"]-r["nrmse_direct"])<1e-9 for r in direct_rows),
   "DIRECT rows must have Full==Direct for WAPE and NRMSE")
print(f"\nDIRECT rows: {len(direct_rows)}; all have Full==Direct (WAPE & NRMSE); no duplicate values.")

# cited bad-boundary case
bb=[r for r in rows if r["case_id"].endswith("000623__final__DF")]
ck(len(bb)==1 and bb[0]["route"]=="SEGMENTED" and r2(bb[0]["wape_full"])==3.49, "bad-boundary cited case")
ck(len(bb)==1 and (r2(bb[0]["wape_ita"]),r2(bb[0]["wape_notext"]),r2(bb[0]["wape_direct"]))==(2.23,7.87,8.19), "bad-boundary comparator values")
# routing shares and relevant-arm reference
for ds,exp_d,exp_s in (("GEFCom2014",66,134),("PJM",50,62),("LCL",26,22),("SPP",24,24)):
    rr=by_ds[ds]
    cd=sum(1 for r in rr if r["route"]=="DIRECT"); cs=len(rr)-cd
    ck((cd,cs)==(exp_d,exp_s), f"route counts {ds}: {cd}/{cs}")
rel=[r for r in by_ds["GEFCom2014"] if r["group"] in ("Single","Multiple") and r["source"]=="GEF_synthetic_final"]
ck(len(rel)==126 and r2(mean([r["wape_direct"] for r in rel]))==8.59, "relevant A-F Direct mean")
# strict NRMSE > WAPE
ck(all(r[f"nrmse_{m}"] > r[f"wape_{m}"] for r in rows for m in ("full","direct","ita","notext")), "NRMSE must be > WAPE")
# optional: verify per-step predictions reproduce the per-case metrics
pred_path=os.path.join(HERE,"predictions.csv")
if os.path.exists(pred_path):
    from collections import defaultdict as _dd2
    _series=_dd2(list)
    for _r in csv.DictReader(open(pred_path)):
        _series[(_r["dataset"],_r["case_id"])].append(_r)
    _bad=0
    for _r in rows:
        _s=_series.get((_r["dataset"],_r["case_id"]))
        if not _s: _bad+=1; continue
        _y=[float(x["y"]) for x in _s]; _my=mean([abs(v) for v in _y])
        for _m in ("full","direct","ita","notext"):
            _e=[float(x["pred_"+_m])-v for x,v in zip(_s,_y)]
            _w=100*sum(abs(v) for v in _e)/sum(abs(v) for v in _y)
            _n=100*math.sqrt(sum(v*v for v in _e)/len(_e))/_my
            if abs(_w-_r["wape_"+_m])>1e-3 or abs(_n-_r["nrmse_"+_m])>1e-3:
                _bad+=1
    print(f"predictions.csv: {len(rows)} cases checked, mismatches={_bad}")
    ck(_bad==0, "predictions.csv consistency")

# optional: additional arms (Direct+Review, Event-boundary) per case
add_path=os.path.join(HERE,"additional_arms_per_case.csv")
if os.path.exists(add_path):
    _a=list(csv.DictReader(open(add_path)))
    _by={}
    for _r in _a: _by.setdefault(_r["dataset"],[]).append(_r)
    for _ds,_exp_rev,_exp_eb in (("GEFCom2014",7.21,7.04),("PJM",3.30,3.24),("LCL",42.42,42.25)):
        _rs=_by[_ds]
        _rev=mean([float(r["wape_review"]) for r in _rs]); _eb=mean([float(r["wape_eb"]) for r in _rs])
        ck(r2(_rev)==_exp_rev and r2(_eb)==_exp_eb, f"additional arms {_ds}: {_rev}/{_eb}")
    _real=[r for r in _a if r["dataset"]!="GEFCom2014"]
    _d=[float(r["wape_full"])-float(r["wape_review"]) for r in _real]
    _n=len(_d); _mu=mean(_d); _sd=statistics.stdev(_d); _t=1.964
    _ci=(r2(_mu-_t*_sd/math.sqrt(_n)), r2(_mu+_t*_sd/math.sqrt(_n)))
    print(f"pooled real-event Direct+Review: N={_n} d={_mu:.3f} CI={_ci}")
    ck(_n==549 and _ci==(-0.33,-0.05), "pooled Direct+Review CI")

print("\nRESULT:", "ALL CHECKS PASSED" if ok else "CHECKS FAILED")
raise SystemExit(0 if ok else 1)
