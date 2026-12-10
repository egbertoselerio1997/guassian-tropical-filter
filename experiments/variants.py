"""Named model variants (the ablation registry).

The manuscript configurations are GTF-S (variant gtfws, warm-start chain gtf2 -> gtfwa -> gtfwa_c -> gtfwao -> gtfws)
and GTF-A (variant g3_aps, warm-started at gtfws). Ablation A uses g3_c, g3_civ, g3_ap, g3_slow and g3_aps. Ablation B
uses aabl_c, aabl_rec, aabl_noamp, aabl_noph and aabl_noslow. Ablation C uses fabl_c and the other fabl_* variants.
The other variants are development variants that the manuscript does not report.

The throttle capacities CAP minimise the training SSE of the base GTF (gtf2) over a capacity grid on the development
training block (experiments/profile_cap.py). The grids are Koeln 680/695/708/720/735 -> 695 (flat 680-708),
Bellinge 460..550 -> 515 and Fehraltorf 130..170 in steps of 5 -> 150 (flat 150-155)."""
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gtf.model import TINY, GTF3Forecaster, GTFForecaster, GTFRForecaster, GTFSForecaster, GTFWForecaster  # noqa: E402,E501

NOMULT = dict(qk=TINY, pk0=TINY, rho_k=0.0)
CAP = {"koeln": 695.0, "bellinge": 515.0, "dhi": None, "fehraltorf": 150.0, "bellinge20": 515.0}
TROP = {"koeln": True, "bellinge": True, "dhi": False, "fehraltorf": True, "bellinge20": True}


MODELS = Path(__file__).resolve().parents[1] / "results" / "models"


DEV_OF = {"bellinge20": "bellinge"}  # development case whose dev-phase fit seeds the second test-phase start


def _warm(case, phase, spec):
    """Replace spec['warm'] (a variant name, or 'variant@case_phase') by that variant's fitted model (by default
    for the same case and phase)."""
    if "warm" in spec:
        spec = dict(spec)
        w = spec["warm"]
        key = w.replace("@", "|").split("|")
        src = f"{key[1]}_{key[0]}" if len(key) == 2 else f"{case}_{phase}_{w}"
        with open(MODELS / f"{src}.pkl", "rb") as fh:
            spec["warm"] = pickle.load(fh)
    return spec


def build(case, name, phase="dev"):
    kw = dict(C=CAP[case], trop=TROP[case])
    V = {
        "gtf2": dict(),
        "gtf2_nomult": dict(fixed=NOMULT),
        "gtf2_noB": dict(fixed=dict(B=float("inf"))),
        "gtf2_linear": dict(trop=False),
        "gtf2_stage1beta": dict(learn_beta=False),
    }
    for a in (0.7, 0.85, 1.2):
        V[f"pow{a}"] = dict(rain_mode="pow", rain_kw=dict(alpha=a))
    for tw in (24, 168):
        for gm in (0.5, 2.0):
            V[f"wet{tw}_{gm}"] = dict(rain_mode="wet", rain_kw=dict(tau_w=tw, gamma=gm))
    for dm in (2.0, 5.0, 10.0):
        V[f"bucket{dm:g}"] = dict(rain_mode="bucket", rain_kw=dict(dmax=dm, loss=0.1))
    R = {
        "gtfr": dict(),
        "gtfr_nok": dict(fixed=NOMULT),
        "gtfr_inst": dict(taus=(0.0,)),
        "gtfr_08": dict(taus=(0.0, 8.0)),
        "gtf2kd": dict(taus=(), learn_s1=True, learn_kd=True),
    }
    W = {  # warm-started at the gtf2 optimum with the new parameters at the nesting point (gam_w = 0, alpha = 1)
        "gtf2c": dict(learn_wet=False, warm="gtf2"),  # control: same continued optimisation, no new mechanism
        "gtfw": dict(warm="gtf2", warm_init=dict(gam_w=0.0)),
        "gtfa": dict(learn_wet=False, learn_alpha=True, warm="gtf2"),
        "gtfwa": dict(learn_alpha=True, warm="gtf2", warm_init=dict(gam_w=0.0)),
        # second generation, warm-started at the gtfwa optimum (nesting: wh = 1, om = 0)
        "gtfwa_c": dict(learn_alpha=True, warm="gtfwa"),  # control: continued optimisation only
        "gtfwh": dict(learn_alpha=True, learn_wh=True, warm="gtfwa"),
        "gtfwo": dict(learn_alpha=True, learn_om=True, warm="gtfwa"),
        "gtfwho": dict(learn_alpha=True, learn_wh=True, learn_om=True, warm="gtfwa"),
        "gtf2o": dict(learn_wet=False, learn_om=True, warm="gtf2"),  # soft crest alone (ablation)
    }
    # selected model GTF-W = gtfwa_c (gtf2 -> gtfwa -> continued). Matched ablations: each removes one mechanism and
    # is re-optimised from the full optimum with the same budget (the most favourable start for the ablated model)
    full = dict(learn_alpha=True, warm="gtfwa_c")
    W.update({
        "abl_nowet": dict(full, learn_wet=False),
        "abl_noalpha": dict(full, learn_alpha=False),
        "abl_nok": dict(full, fixed=dict(qk=TINY, pk0=TINY)),  # deterministic wetness gain, no online adaptation
        "abl_lin": dict(full, trop=False),  # C = inf: linear Kalman filter with the same inputs
        "abl_noB": dict(full, fixed=dict(B=float("inf"))),  # unbounded backlog
        "abl_spill": dict(full, fixed=dict(B=1e-3)),  # no backlog: excess spills
        "abl_s1beta": dict(full, learn_beta=False, warm_beta=False),  # stage-1 (Tobit-selected) routing gains
    })
    # soft crest started in the interior (om=0 is a bound and a local stall point of the bumpy profile)
    W["gtfwao"] = dict(full, learn_om=True, warm_init=dict(om=0.15))
    S = {  # surface depression queue on top of GTF-W (nesting point beta_F = 0)
        "gtfws": dict(learn_alpha=True, learn_om=True, warm="gtfwao"),
        "gtfws_c": dict(learn_alpha=True, learn_om=True, warm="gtfws"),  # control: continued optimisation only
        "gtfws_s": dict(learn_alpha=True, learn_om=True, learn_season=True, warm="gtfws"),  # seasonal recovery
    }
    # GTF-S = gtfws (gtf2 -> gtfwa -> gtfwa_c -> gtfwao -> gtfws). Ablation C, each
    # re-optimised from the GTF-S optimum with the same budget; fabl_c is the matched control (continued optimisation,
    # nothing removed). fabl_s1beta keeps the end-to-end surface gains beta_F (stage 1 has no surface inputs).
    fin = dict(learn_alpha=True, learn_om=True, warm="gtfws")
    S.update({
        "fabl_c": dict(fin),
        "fabl_om0": dict(fin, learn_om=False),  # hard throttle q = min(X, C)
        "fabl_nowet": dict(fin, learn_wet=False),
        "fabl_noalpha": dict(fin, learn_alpha=False),
        "fabl_nok": dict(fin, fixed=dict(qk=TINY, pk0=TINY)),
        "fabl_lin": dict(fin, trop=False),
        "fabl_noB": dict(fin, fixed=dict(B=float("inf"))),
        "fabl_spill": dict(fin, fixed=dict(B=1e-3)),
        "fabl_s1beta": dict(fin, learn_beta=False, warm_beta=False),
    })
    W["fabl_nosurf"] = dict(fin)  # GTF-W re-optimised from the GTF-S optimum (surface gains dropped)
    # GTF-A and ablation A (generic engine). Every variant is warm-started at the GTF-S optimum with the same budget;
    # g3_c is the matched control (same engine and continued optimisation on the recorded clock, nothing added).
    G3 = {
        "g3_c": dict(fin, clock="record"),
        "g3_civ": dict(fin),
        "g3_amp": dict(fin, amp=True),
        "g3_ph": dict(fin, phase=True),
        "g3_ap": dict(fin, amp=True, phase=True),
        "g3_slow": dict(fin, slow=True),
        "g3_f2": dict(fin, f2=True),
        "g3_rec_ap": dict(fin, clock="record", amp=True, phase=True),
        "g3_all": dict(fin, amp=True, phase=True, slow=True, f2=True),
        "g3_aps": dict(fin, amp=True, phase=True, slow=True),
    }
    # GTF-A = g3_aps. Ablation B: leave-one-out ablations re-optimised from the
    # GTF-A optimum with the same budget; aabl_c is the matched control (continued optimisation, nothing removed).
    a3 = dict(learn_alpha=True, learn_om=True, warm="g3_aps", amp=True, phase=True, slow=True)
    G3.update({
        "aabl_c": dict(a3),
        "aabl_rec": dict(a3, clock="record"),
        "aabl_noamp": dict(a3, amp=False),
        "aabl_noph": dict(a3, phase=False),
        "aabl_noslow": dict(a3, slow=False),
        # development variants (not reported): persistent rain-input error or fast storm gain; control aabl_c
        "g3_apse": dict(a3, ev="add"),
        "g3_apsk": dict(a3, ev="gain"),
        "g3_apsf": dict(a3, ev="fast"),
    })
    # second start for a test-phase refit: the same variant warm-started at its development-phase optimum (a fit on an
    # earlier part of the same fitting block); export_data.py scores the start with the lower fitting-block loss
    if name.endswith("_dw") and name[:-3] in G3:
        G3[name] = dict(G3[name[:-3]], warm=f"{name[:-3]}@{DEV_OF.get(case, case)}_dev")
    if name in G3:
        return GTF3Forecaster(**dict(kw, **_warm(case, phase, G3[name])))
    if name in S:
        return GTFSForecaster(**dict(kw, **_warm(case, phase, S[name])))
    if name in W:
        return GTFWForecaster(**dict(kw, **_warm(case, phase, W[name])))
    if name in R:
        return GTFRForecaster(**dict(kw, **_warm(case, phase, R[name])))
    return GTFForecaster(**dict(kw, **_warm(case, phase, V[name])))
