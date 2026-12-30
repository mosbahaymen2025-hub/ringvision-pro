"""Evaluate all trained v2 models on the 3 unseen videos: single models, 2-model mixes,
val-selected weight mix, 8-class vs 3-class, and abstention ("uncertain") table.

Caches val+test probs per tag in v2_eval_<tag>.npz; writes v2_mix_report.json.
"""
import json, sys, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v2_common import (HF, OUT, MODELS, TEST_TASKS, VAL_TASKS, load_v2, load_model, run_infer, to_probs3, metrics, abstention)


def main():
    t0 = time.time()
    d = load_v2()
    clips, rows = d["clips"], d["rows"]
    te = np.isin(d["groups"], TEST_TASKS); va = np.isin(d["groups"], VAL_TASKS)
    yv, yt = d["y3"][va], d["y3"][te]
    avail = [t for t in MODELS if (HF / f"v2_model_{t}.pt").exists()]
    print("available tags:", avail, flush=True)

    Pv, Pt = {}, {}
    res = {"n_val": int(va.sum()), "n_test": int(te.sum()), "single": {}, "mixes": {}, "abstention": {}}
    for tag in avail:
        cf = HF / f"v2_eval_{tag}.npz"
        if cf.exists():
            z = np.load(cf); Pv[tag], Pt[tag] = z["val_P"], z["test_P"]
        else:
            backbone, ncls, frames = MODELS[tag]
            picks = np.round(np.linspace(0, 23, frames)).astype(int)
            m = load_model(tag, head=True)
            Pv[tag] = to_probs3(run_infer(m, clips, rows[va], picks, size=224 if backbone == "s3d" else 0), ncls)
            Pt[tag] = to_probs3(run_infer(m, clips, rows[te], picks, size=224 if backbone == "s3d" else 0), ncls)
            np.savez(cf, val_P=Pv[tag], test_P=Pt[tag], val_y=yv, test_y=yt)
            del m
            torch.cuda.empty_cache()
        rm = {"val": metrics(Pv[tag], yv), "test": metrics(Pt[tag], yt)}
        res["single"][tag] = rm
        print(f"SINGLE {tag:<12} val acc {rm['val']['acc']:5.1f} f1 {rm['val']['macro_f1']:5.1f} | "
              f"test acc {rm['test']['acc']:5.1f} f1 {rm['test']['macro_f1']:5.1f} "
              f"L {rm['test']['per_class_f1']['landed']:4.1f} B {rm['test']['per_class_f1']['blocked']:4.1f} "
              f"M {rm['test']['per_class_f1']['missed']:4.1f}", flush=True)

    # simple 50/50 pairs and equal-weight all-model mix
    for i, a in enumerate(avail):
        for b in avail[i + 1:]:
            nm = f"50_50_{a}__{b}"
            Pva = 0.5 * Pv[a] + 0.5 * Pv[b]; Pta = 0.5 * Pt[a] + 0.5 * Pt[b]
            res["mixes"][nm] = {"weights": {a: 0.5, b: 0.5}, "val": metrics(Pva, yv), "test": metrics(Pta, yt)}
            t = res["mixes"][nm]["test"]; v = res["mixes"][nm]["val"]
            print(f"MIX {nm:<34} val {v['acc']:5.1f}/{v['macro_f1']:5.1f} | test {t['acc']:5.1f}/{t['macro_f1']:5.1f}", flush=True)
    if len(avail) >= 2:
        nm = "equal_all"
        Pva = sum(Pv[a] for a in avail) / len(avail); Pta = sum(Pt[a] for a in avail) / len(avail)
        res["mixes"][nm] = {"weights": {a: round(1 / len(avail), 3) for a in avail}, "val": metrics(Pva, yv), "test": metrics(Pta, yt)}
        t = res["mixes"][nm]["test"]; v = res["mixes"][nm]["val"]
        print(f"MIX {nm:<34} val {v['acc']:5.1f}/{v['macro_f1']:5.1f} | test {t['acc']:5.1f}/{t['macro_f1']:5.1f}", flush=True)

    # val-selected weight grid (step 0.1) over available models
    best = None
    step = 10
    def gen(k, remaining, cur):
        if k == len(avail) - 1:
            yield cur + [remaining]
            return
        for w in range(remaining + 1):
            yield from gen(k + 1, remaining - w, cur + [w])

    Pva_best = None
    for ws in gen(0, step, []):
        w = [x / step for x in ws]
        P = sum(wi * Pv[a] for wi, a in zip(w, avail))
        m = metrics(P, yv)
        key = (m["acc"], m["macro_f1"])
        if best is None or key > best[0]:
            best = (key, w, P)
    _, w, Pva_best = best
    Pta_best = sum(wi * Pt[a] for wi, a in zip(w, avail))
    nm = "val_selected_grid"
    res["mixes"][nm] = {"weights": {a: wi for a, wi in zip(avail, w)}, "val": metrics(Pva_best, yv), "test": metrics(Pta_best, yt)}
    t = res["mixes"][nm]["test"]; v = res["mixes"][nm]["val"]
    print(f"SELECTED on VAL weights {dict(zip(avail, w))}\n  val {v['acc']:.1f}/{v['macro_f1']:.1f} | test {t['acc']:.1f}/{t['macro_f1']:.1f} "
          f"L {t['per_class_f1']['landed']:.1f} B {t['per_class_f1']['blocked']:.1f} M {t['per_class_f1']['missed']:.1f}", flush=True)

    # abstention ("uncertain" = max prob < threshold), on test, for best single by val and val-selected mix
    ths = [0.0, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
    best_single = max(avail, key=lambda a: (res["single"][a]["val"]["acc"], res["single"][a]["val"]["macro_f1"]))
    for nm2, P in ((f"single_{best_single}", Pt[best_single]), ("val_selected_grid", Pta_best)):
        rows = abstention(P, yt, ths)
        res["abstention"][nm2] = rows
        print(f"ABSTENTION {nm2}:", flush=True)
        for r in rows:
            print(f"  t={r['threshold']:.2f} kept {r['kept']:3d}/{len(yt)} ({r['coverage']:5.1f}%) acc_kept {r['acc_kept']} landed_prec {r['landed_precision_kept']}", flush=True)
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(HF / "v2_mix_report.json", "w"), indent=2)
    print("saved", HF / "v2_mix_report.json", flush=True)


if __name__ == "__main__":
    main()
