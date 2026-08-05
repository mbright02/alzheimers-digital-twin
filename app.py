"""
Alzheimer's Digital-Twin dashboard (v3, multivariate).

Controls sit ABOVE the chart. Two generative twins as sections (CRBM and
Neural ODE) + a "why digital twins" comparison. Pick a real patient (placebo,
or treated by drug) or a manual hypothetical one, choose WHICH markers to reveal
over time (CDR-SB / MMSE / ADAS / FAQ), and watch the CDR-SB forecast update.
Treated patients are compared to their PLACEBO twin (the counterfactual).

Run:  streamlit run app.py
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"))
from crbm_model import DigitalTwin, load_dataset, COND as CRBM_COND  # noqa: E402
from neural_ode import NeuralODETwin, STATIC as ODE_STATIC          # noqa: E402

ALL_MONTHS = [0, 6, 12, 18, 24]
REVEAL = {"Baseline only": [], "+ M6": [6], "+ M6,12": [6, 12], "+ M6,12,18": [6, 12, 18]}
SCALES = ["cdsb", "mmse", "adas", "faq"]
SC_LABEL = {"cdsb": "CDR-SB", "mmse": "MMSE", "adas": "ADAS-Cog", "faq": "FAQ"}
ENDPOINT = 24
C_TWIN, C_REAL, C_OBS = "#E8833A", "#5B6B7B", "#2C7FB8"
# baseline (static + month-0) columns both models may want
BASE_COLS = sorted({c for c in set(ODE_STATIC) | set(CRBM_COND)
                    if not any(c.endswith(f"_{m}") for m in (6, 12, 18, 24))} | {"cdsb_0"})

st.set_page_config(page_title="AD Digital Twin", layout="wide")


# ============================================================ cached resources
@st.cache_data
def get_data():
    return load_dataset()


@st.cache_resource
def get_crbm(_df):
    return DigitalTwin().fit(_df)


@st.cache_resource
def get_ode(_df):
    return NeuralODETwin().fit(_df)


FUP = [6, 12, 18, 24]


@st.cache_data
def get_traj_metrics(_df, _crbm, _ode, _lam, n_test=120, n=100):
    """From BASELINE only: per-visit RMSE (twins vs regression-per-visit) + twin 80% coverage."""
    te = _df[_df["split"] == "test"].dropna(subset=[f"cdsb_{m}" for m in ALL_MONTHS]).head(n_test)
    tr = _df[_df["split"] == "train"]
    feats = [f for f in BASE_COLS if f in _df.columns]

    rmse = {"crbm": [], "ode": [], "reg": []}
    cov = {"crbm": [], "ode": []}
    # twin samples (baseline only) per patient
    kn = [build_known(r, [], SCALES) for _, r in te.iterrows()]
    twin_bands = {}
    for key, model, kind in [("crbm", _crbm, "crbm"), ("ode", _ode, "ode")]:
        p10s, p50s, p90s = [], [], []
        for k in kn:
            a, b, c = bands(model, k, kind, n, lam=_lam[kind])
            p10s.append(a); p50s.append(b); p90s.append(c)
        twin_bands[key] = (np.array(p10s), np.array(p50s), np.array(p90s))

    for i, m in enumerate(FUP):
        y = te[f"cdsb_{m}"].values
        j = ALL_MONTHS.index(m)
        for key in ("crbm", "ode"):
            p10, p50, p90 = twin_bands[key]
            rmse[key].append(float(np.sqrt(np.mean((y - p50[:, j]) ** 2))))
            cov[key].append(float(np.mean((y >= p10[:, j]) & (y <= p90[:, j]))))
        s = tr.dropna(subset=[f"cdsb_{m}"])
        rm = make_pipeline(SimpleImputer(), StandardScaler(),
                           RidgeCV(alphas=np.logspace(-3, 3, 13))).fit(s[feats], s[f"cdsb_{m}"])
        rmse["reg"].append(float(np.sqrt(np.mean((y - rm.predict(te[feats])) ** 2))))
    return rmse, cov


@st.cache_data
def get_effects(_df, _crbm, n=100, min_n=25):
    """Mean estimated treatment effect (twin_median - actual, M24) by group, baseline-conditioned."""
    def gap(sub):
        sub = sub.dropna(subset=["cdsb_0", "cdsb_24"])
        if len(sub) < min_n:
            return None
        vals = []
        for _, r in sub.iterrows():
            med = np.median(_crbm.sample(build_known(r, [], SCALES), n_samples=n)[:, -1])
            vals.append(med - r["cdsb_24"])       # twin(untreated) - actual
        return float(np.mean(vals)), len(sub)

    out = {}
    pl = gap(_df[_df["split"] == "test"])
    if pl:
        out["Placebo (control)"] = pl
    treated = _df[_df["split"] == "treated"]
    for drug, sub in treated.groupby("arm"):
        g = gap(sub)
        if g:
            out[str(drug)] = g
    return out


@st.cache_data
def get_prognostic(_df, _model, key, n=120, n_max=400):
    """Prognostic score = twin baseline-only predicted CDR-SB @ M24 (level). Held-out placebo.
    `key` (model name) is hashed so CRBM and ODE get separate cache entries."""
    pl = _df[_df["split"] == "test"].dropna(subset=["cdsb_0", "cdsb_24"]).head(n_max)
    prog, y, base = [], [], []
    for _, r in pl.iterrows():
        med = np.median(_model.sample(build_known(r, [], SCALES), n_samples=n)[:, -1])
        prog.append(med); y.append(r["cdsb_24"]); base.append(r["cdsb_0"])
    return np.array(prog), np.array(y), np.array(base)


def _se(y, cols, arm, n):
    X = np.column_stack([np.ones(n), arm] + cols)
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    s2 = ((y - X @ b) ** 2).sum() / (n - X.shape[1])
    return np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])


def procova_stats(prog, y, base, B=300, seed=0):
    """Bootstrap pseudo-trials -> SE of the treatment effect under 4 analyses."""
    rng = np.random.default_rng(seed)
    n = len(y)
    r2 = float(np.corrcoef(prog, y)[0, 1] ** 2)
    keys = ["unadj", "prog", "base", "base+prog"]
    acc = {k: [] for k in keys}
    for _ in range(B):
        arm = rng.integers(0, 2, n).astype(float)
        acc["unadj"].append(_se(y, [], arm, n))
        acc["prog"].append(_se(y, [prog], arm, n))
        acc["base"].append(_se(y, [base], arm, n))
        acc["base+prog"].append(_se(y, [base, prog], arm, n))
    return r2, {k: float(np.mean(v)) for k, v in acc.items()}


@st.cache_data
def get_cohort(_df, _model, kind, n_max=400):
    """Real placebo cohort vs a synthetic (twin) control cohort — one draw per patient."""
    te = _df[_df["split"] == "test"].dropna(subset=[f"cdsb_{m}" for m in ALL_MONTHS]).head(n_max)
    real = te[[f"cdsb_{m}" for m in ALL_MONTHS]].values
    synth = []
    for _, r in te.iterrows():
        draw = _model.sample(build_known(r, [], SCALES), n_samples=1)[0]  # crbm (4,)/ode (5,)
        if kind == "crbm":
            draw = np.insert(draw, 0, r["cdsb_0"])
        synth.append(draw)
    return real, np.array(synth)


# ============================================================ helpers
def build_known(source, revealed_months, markers):
    """source: dict-like (patient row or manual). Returns known-values dict."""
    known = {c: (source.get(c) if hasattr(source, "get") else source[c]) for c in BASE_COLS}
    for m in revealed_months:
        for sc in markers:
            col = f"{sc}_{m}"
            known[col] = source.get(col) if hasattr(source, "get") else source.get(col)
    return {k: v for k, v in known.items() if v is not None}


def bands(model, known, kind, n, lam=None):
    s = model.sample(known, n_samples=n)               # crbm (n,4) / ode (n,5)
    p10, p50, p90 = np.percentile(s, [10, 50, 90], axis=0)
    if kind == "crbm":
        b = known.get("cdsb_0", np.nan)
        p10, p50, p90 = (np.insert(a, 0, b) for a in (p10, p50, p90))
    if lam is not None:                                 # conformal width scaling -> ~80% coverage
        p10 = p50 - lam * (p50 - p10)
        p90 = p50 + lam * (p90 - p50)
    return p10, p50, p90                                # each length 5 over ALL_MONTHS


@st.cache_data
def get_calibration(_df, _model, kind, n=100, n_cal=150):
    """Per-visit width multiplier so the 80% band empirically covers ~80% (from train)."""
    cal = _df[_df["split"] == "train"].dropna(subset=[f"cdsb_{m}" for m in ALL_MONTHS]).head(n_cal)
    ratios = {m: [] for m in ALL_MONTHS}
    for _, r in cal.iterrows():
        p10, p50, p90 = bands(_model, build_known(r, [], SCALES), kind, n)
        for j, m in enumerate(ALL_MONTHS):
            hw = max((p90[j] - p10[j]) / 2, 1e-6)
            ratios[m].append(abs(r[f"cdsb_{m}"] - p50[j]) / hw)
    return np.array([1.0 if m == 0 else float(np.quantile(ratios[m], 0.80)) for m in ALL_MONTHS])


# ============================================================ load + train
try:
    df = get_data()
except FileNotFoundError:
    st.error("data/model_dataset.parquet not found — run data_cleaning/build_dataset.py first.")
    st.stop()

with st.spinner("Training the two twins (first run only)…"):
    crbm, ode = get_crbm(df), get_ode(df)
    lam_crbm = get_calibration(df, crbm, "crbm")
    lam_ode = get_calibration(df, ode, "ode")
LAM = {"crbm": lam_crbm, "ode": lam_ode}

st.title("🧠 Alzheimer's Digital Twin — CDR-SB progression")

# ============================================================ CONTROL BAR (top)
st.markdown("#### Controls")
c1, c2, c3, c4 = st.columns([1.1, 1.6, 1.3, 1.3])

with c1:
    mode = st.radio("Patient", ["Real", "Manual"], horizontal=True)

manual = {}
is_treated = False
actual = {}
if mode == "Real":
    with c2:
        grp = st.radio("Group", ["Placebo", "Treated"], horizontal=True)
        if grp == "Placebo":
            pool = df[df["split"].isin(["train", "test"])].dropna(subset=["cdsb_0"]).reset_index(drop=True)
        else:
            is_treated = True
            treated = df[df["split"] == "treated"].dropna(subset=["cdsb_0"])
            drug = st.selectbox("Drug", sorted(treated["arm"].dropna().unique()))
            pool = treated[treated["arm"] == drug].reset_index(drop=True)
        i = st.number_input("Patient #", 0, max(len(pool) - 1, 0), 0, 1)
        row = pool.iloc[int(i)]
        source = row
        actual = {m: row.get(f"cdsb_{m}") for m in ALL_MONTHS}
        st.caption(f"Baseline CDR-SB {row['cdsb_0']:.1f} · MMSE {row.get('mmse_0', float('nan')):.0f} · "
                   f"stage {['CN','MCI','AD'][int(row['dx_sev'])] if pd.notna(row.get('dx_sev')) else '?'}")
else:
    with c2:
        manual["cdsb_0"] = st.slider("Baseline CDR-SB", 0.0, 18.0, 3.0, 0.5)
        cc = st.columns(2)
        manual["mmse_0"] = cc[0].slider("MMSE", 0, 30, 24)
        manual["adas_0"] = cc[1].slider("ADAS-Cog", 0, 70, 20)
        manual["dx_sev"] = ["CN", "MCI", "AD"].index(st.select_slider("Stage", ["CN", "MCI", "AD"], "MCI"))
        source = manual

with c3:
    lvl = st.select_slider("Reveal follow-up", list(REVEAL.keys()))
    revealed = REVEAL[lvl]
    markers = st.multiselect("Markers to reveal", SCALES, default=SCALES,
                             format_func=lambda s: SC_LABEL[s])
with c4:
    n_samples = st.slider("Twin samples", 100, 800, 400, 100)
    st.caption("Reveal MMSE/ADAS/FAQ (uncheck CDR-SB) to see other markers alone drive the forecast.")

# manual reveal values
if mode == "Manual" and revealed and markers:
    with st.expander("Hypothetical revealed values", expanded=False):
        for m in revealed:
            cols = st.columns(len(markers))
            for j, sc in enumerate(markers):
                base = manual.get(f"{sc}_0", 0.0)
                manual[f"{sc}_{m}"] = cols[j].number_input(f"{SC_LABEL[sc]} @ M{m}",
                                                           value=float(base), key=f"{sc}_{m}")

known = build_known(source, revealed, markers)


# ============================================================ render one twin
def render(model, kind):
    p10, p50, p90 = bands(model, known, kind, n_samples, lam=LAM[kind])
    left, right = st.columns([3, 1])
    with left:
        fig, ax = plt.subplots(figsize=(8.3, 4.9))
        ax.fill_between(ALL_MONTHS, p10, p90, alpha=0.18, color=C_TWIN, label="Twin 80% interval")
        ax.plot(ALL_MONTHS, p50, "-o", color=C_TWIN, lw=2.5, label="Twin median")
        if mode == "Real":
            am = [m for m in ALL_MONTHS if pd.notna(actual.get(m))]
            ax.plot(am, [actual[m] for m in am], "--o", color=C_REAL, alpha=0.8,
                    label="Actual (treated)" if is_treated else "Actual")
        if "cdsb" in markers:
            ox = [0] + [m for m in revealed if pd.notna(known.get(f"cdsb_{m}"))]
            oy = [known.get("cdsb_0")] + [known[f"cdsb_{m}"] for m in revealed if f"cdsb_{m}" in known]
            ax.scatter(ox, oy, s=140, facecolors="none", edgecolors=C_OBS, linewidths=2.2,
                       zorder=6, label="Observed CDR-SB (clamped)")
        ax.set_xlabel("Month"); ax.set_ylabel("CDR-SB (higher = worse)"); ax.set_xticks(ALL_MONTHS)
        ax.set_title("Twin = placebo counterfactual" if is_treated else "Predicted CDR-SB trajectory")
        ax.legend(loc="upper left", fontsize=8); ax.grid(alpha=0.3)
        st.pyplot(fig)
    with right:
        st.metric(f"Twin median · M{ENDPOINT}", f"{p50[-1]:.1f}")
        st.write(f"80% interval **{p10[-1]:.1f} – {p90[-1]:.1f}**")
        if mode == "Real" and pd.notna(actual.get(ENDPOINT)):
            act = float(actual[ENDPOINT])
            st.write(f"Actual **{act:.1f}**")
            if is_treated:
                st.metric("Est. treatment effect", f"{p50[-1]-act:+.1f}",
                          help="Twin (untreated) − actual (treated). Positive = slower decline.")
                st.caption("Treated should **diverge** from the twin.")
            else:
                st.caption("Placebo — should sit **within** the band.")
        if revealed and markers:
            st.caption("Revealed: " + ", ".join(SC_LABEL[s] for s in markers) +
                       " @ M" + ",".join(str(m) for m in revealed))


tab_crbm, tab_ode, tab_why, tab_clin = st.tabs(
    ["CRBM twin", "Neural ODE twin", "Why digital twins", "Clinical value"])
with tab_crbm:
    with st.expander("ℹ️ What this shows & how it's calculated"):
        st.markdown(
            "**What:** a generative *digital twin* of one patient's CDR-SB trajectory.\n\n"
            "**Model:** a Conditional Restricted Boltzmann Machine — a joint probability model "
            "over CDR-SB at months 6/12/18/24, conditioned on baseline (CDR-SB, diagnosis, "
            "education) + the other scales' trajectories. Trained on **placebo patients only**.\n\n"
            "**How the chart is made:** we draw hundreds of trajectory samples; the line is the "
            "median, the shaded band the **80% interval** (conformally calibrated to ~80% "
            "coverage). Revealing a visit *clamps* it and re-samples the rest.\n\n"
            "**Read it:** median = expected path; band = uncertainty. For a **treated** patient the "
            "twin is their **placebo counterfactual**, so the gap to the actual line = estimated "
            "treatment effect.")
    render(crbm, "crbm")
with tab_ode:
    with st.expander("ℹ️ What this shows & how it's calculated"):
        st.markdown(
            "**What:** the same digital-twin idea, a different model.\n\n"
            "**Model:** a latent **Neural ODE** — an encoder maps baseline + revealed trajectories "
            "to a latent state `z0`; a learned differential equation `dz/dt = f(z)` is integrated "
            "forward (RK4); a decoder reads off CDR-SB at each time. Continuous-time, so it "
            "produces smooth curves. Trained on **placebo patients only**.\n\n"
            "**Uncertainty:** from sampling the latent `z0` + MC-dropout + a calibrated per-visit "
            "noise term; band = 80% interval.\n\n"
            "**Read it:** same as the CRBM tab — compare how the two models' forecasts and bands "
            "differ for the same patient.")
    render(ode, "ode")

# ============================================================ why DTs
with tab_why:
    st.subheader("What the twin does that a regression can't")
    st.caption("A point regression can win on a single-endpoint R² (it's trained for exactly "
               "that). The twin's value is elsewhere — full trajectories, honest uncertainty, "
               "and counterfactuals. All from baseline, on held-out patients.")
    with st.spinner("Scoring twins (first time only)…"):
        rmse, cov = get_traj_metrics(df, crbm, ode, LAM)
        effects = get_effects(df, crbm)

    g1, g2 = st.columns(2)

    with st.expander("ℹ️ How these three panels are calculated"):
        st.markdown(
            "All computed from **baseline only** on held-out placebo patients.\n"
            "- **Panel 1 (error):** RMSE between predicted and actual CDR-SB at each visit. The "
            "twin uses *one* model for all visits; the regression is a *separate* ridge fit per "
            "visit (its natural best case).\n"
            "- **Panel 2 (calibration):** fraction of patients whose actual value falls inside the "
            "twin's 80% band. Perfect calibration sits on the dashed 0.80 line. A point regression "
            "has no interval, so it can't appear here.\n"
            "- **Panel 3 (counterfactual):** for each arm, mean of (twin's predicted *untreated* "
            "CDR-SB @ M24 − actual). Placebo is the control and should sit ≈0.")

    with g1:
        st.markdown("**1 · Whole-trajectory error** — one twin vs a regression *per visit*")
        fig, ax = plt.subplots(figsize=(5.6, 4))
        ax.plot(FUP, rmse["reg"], "-s", color="#2CA25F", label="Regression (one per visit)")
        ax.plot(FUP, rmse["crbm"], "-o", color=C_TWIN, label="CRBM twin (one model)")
        ax.plot(FUP, rmse["ode"], "-^", color="#3B6FB0", label="Neural ODE twin (one model)")
        ax.set_xlabel("Month"); ax.set_ylabel("RMSE"); ax.set_xticks(FUP)
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
        st.pyplot(fig)
        st.caption("The twin forecasts the whole curve at once and stays competitive "
                   "with visit-specific regressions.")

    with g2:
        st.markdown("**2 · Calibration** — does the 80% band contain the truth ~80%?")
        fig, ax = plt.subplots(figsize=(5.6, 4))
        ax.axhline(0.80, ls="--", color="grey", label="nominal 80%")
        ax.plot(FUP, cov["crbm"], "-o", color=C_TWIN, label="CRBM")
        ax.plot(FUP, cov["ode"], "-^", color="#3B6FB0", label="Neural ODE")
        ax.set_xlabel("Month"); ax.set_ylabel("Empirical coverage"); ax.set_ylim(0, 1)
        ax.set_xticks(FUP); ax.legend(fontsize=8); ax.grid(alpha=0.3)
        st.pyplot(fig)
        st.caption("Regression point predictions have no interval to calibrate.")

    st.markdown("**3 · Counterfactual — estimated treatment effect by arm** "
                "(twin's untreated prediction − actual, CDR-SB @ M24; positive = slower decline)")
    if effects:
        names = list(effects.keys())
        vals = [effects[k][0] for k in names]
        ns = [effects[k][1] for k in names]
        order = np.argsort(vals)
        fig, ax = plt.subplots(figsize=(9, 0.5 + 0.4 * len(names)))
        colors = ["#5B6B7B" if n.startswith("Placebo") else C_TWIN for n in np.array(names)[order]]
        ax.barh(range(len(names)), np.array(vals)[order], color=colors)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels([f"{np.array(names)[order][k]} (n={np.array(ns)[order][k]})"
                            for k in range(len(names))], fontsize=8)
        ax.set_xlabel("Mean estimated effect (CDR-SB points at M24)")
        st.pyplot(fig)
        st.caption("Placebo (grey) should sit near 0 — it validates the twin. Drugs (orange) "
                   "show their apparent effect vs the untreated counterfactual. A regression "
                   "cannot produce a per-patient counterfactual like this.")
    else:
        st.info("Not enough treated patients per arm for the counterfactual panel.")

# ============================================================ clinical value
with tab_clin:
    st.subheader("Clinical value — prognostic covariate adjustment & external control")
    which = st.radio("Twin", ["CRBM", "Neural ODE"], horizontal=True, key="clin_model")
    model, kind = (crbm, "crbm") if which == "CRBM" else (ode, "ode")

    with st.expander("ℹ️ What this tab shows & how it's calculated"):
        st.markdown(
            "**Left — PROCOVA (prognostic covariate adjustment).** The twin's baseline prediction "
            "of each patient's CDR-SB @ M24 is a *prognostic score*. We run **bootstrap "
            "pseudo-trials** on held-out placebo patients: randomly label half 'treatment' / half "
            "'control' (so the true effect is 0), then fit four ANCOVA models for the effect — "
            "unadjusted, +baseline CDR-SB, +prognostic score, +both — and record the standard "
            "error (SE) of the treatment-effect coefficient.\n"
            "  - *Variance ↓ vs unadjusted* = 1 − (SE_prognostic / SE_unadjusted)². Since required "
            "sample size ∝ variance, this ≈ the **sample-size saving**.\n"
            "  - *Extra ↓ beyond baseline* = 1 − (SE_both / SE_baseline)² — the twin's value **on "
            "top of** simply adjusting for baseline CDR-SB (the honest incremental number).\n\n"
            "**Right — external control.** For each held-out placebo patient we draw **one** twin "
            "trajectory from baseline → a *synthetic control cohort*. We overlay its mean ± 10–90% "
            "spread on the real placebo cohort. Overlapping curves ⇒ the twin can serve as an "
            "external/synthetic control at the population level. `mean |Δ|` = average gap between "
            "the two mean trajectories.")

    with st.spinner("Computing prognostic scores + synthetic cohort…"):
        prog, y, base = get_prognostic(df, model, kind)
        r2, se = procova_stats(prog, y, base)
        real, synth = get_cohort(df, model, kind)

    a, b = st.columns(2)
    with a:
        st.markdown("**PROCOVA — prognostic covariate adjustment** (endpoint = CDR-SB @ M24)")
        red_vs_unadj = 1 - (se["prog"] / se["unadj"]) ** 2
        red_incr = 1 - (se["base+prog"] / se["base"]) ** 2
        m1, m2 = st.columns(2)
        m1.metric("Prognostic R²", f"{r2:.2f}")
        m1.metric("Variance ↓ vs unadjusted", f"{red_vs_unadj*100:.0f}%",
                  help="Twin prognostic score as the ANCOVA covariate vs no adjustment.")
        m2.metric("Extra ↓ beyond baseline adj.", f"{red_incr*100:+.0f}%",
                  help="Adding the twin score on top of adjusting for baseline CDR-SB. "
                       "The honest incremental value.")
        m2.metric("≈ Sample-size saving", f"{red_vs_unadj*100:.0f}%")
        fig, ax = plt.subplots(figsize=(4.8, 3))
        ax.bar(["Unadj", "Baseline\nadj", "Prognostic", "Baseline\n+prognostic"],
               [se["unadj"], se["base"], se["prog"], se["base+prog"]],
               color=["#5B6B7B", "#8FA1B3", C_TWIN, "#B5651D"])
        ax.set_ylabel("SE of treatment effect"); ax.grid(axis="y", alpha=0.3)
        ax.tick_params(axis="x", labelsize=7)
        st.pyplot(fig)
        st.caption("The prognostic score absorbs outcome variance → tighter effect estimate → "
                   "fewer patients. Much of it overlaps with adjusting for baseline CDR-SB; the "
                   "*extra* column is the twin's incremental value (from MMSE/ADAS/FAQ etc.).")

    with b:
        st.markdown("**External control — cohort match**")
        fig, ax = plt.subplots(figsize=(5.4, 3.6))
        rm = np.nanmean(real, 0); rl, rh = np.nanpercentile(real, [10, 90], 0)
        sm = np.nanmean(synth, 0); sl, sh = np.nanpercentile(synth, [10, 90], 0)
        ax.fill_between(ALL_MONTHS, rl, rh, alpha=0.15, color=C_REAL)
        ax.plot(ALL_MONTHS, rm, "-o", color=C_REAL, label="Real placebo cohort")
        ax.fill_between(ALL_MONTHS, sl, sh, alpha=0.15, color=C_TWIN)
        ax.plot(ALL_MONTHS, sm, "-o", color=C_TWIN, label="Twin (synthetic) control")
        ax.set_xlabel("Month"); ax.set_ylabel("CDR-SB"); ax.set_xticks(ALL_MONTHS)
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
        st.pyplot(fig)
        mad = np.nanmean(np.abs(rm - sm))
        st.metric("Mean |Δ| in cohort mean trajectory", f"{mad:.2f} CDR-SB pts")
        st.caption("Individuals scatter, but the twin-generated *cohort* tracks the real "
                   "placebo cohort — the requirement for an external/synthetic control arm.")

    st.info("Key point: digital-twin benefit is realised at the **cohort / prognostic** level "
            "(variance reduction, distributional match), not by predicting each patient exactly "
            "— which has an irreducible ceiling in AD.")
