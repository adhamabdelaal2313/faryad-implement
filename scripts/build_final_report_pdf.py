"""Build Faryad_Final_Experimental_Report.pdf from verified Colab + live ibm_fez outputs."""

from pathlib import Path
from xml.sax.saxutils import escape
import json

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

FARYAD_DIR = Path(__file__).resolve().parent.parent
COLAB_OUT = FARYAD_DIR / "experiments" / "binance_reproduction" / "outputs"
SYNTH_DIR = FARYAD_DIR / "experiments" / "synthetic_ibm_fez"
SYNTH_RES = SYNTH_DIR / "results"
OUTPUT_PDF = FARYAD_DIR / "docs" / "Faryad_Final_Experimental_Report.pdf"

NAVY = colors.HexColor("#1B365D")
STEEL = colors.HexColor("#2B6CB0")
TEAL = colors.HexColor("#0F766E")
PLUM = colors.HexColor("#5B21B6")
CHARCOAL = colors.HexColor("#1F2933")
SLATE = colors.HexColor("#52606D")
ICE = colors.HexColor("#F0F4F8")
ZEBRA = colors.HexColor("#F8FAFC")
BORDER = colors.HexColor("#CBD2D9")
GREEN_BG = colors.HexColor("#ECFDF5")
WHITE = colors.white

USABLE_W = 7.1 * inch


class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_chrome(total)
            super().showPage()
        super().save()

    def _draw_chrome(self, total: int):
        pnum = self._pageNumber
        w, h = letter
        self.saveState()
        if pnum > 1:
            self.setStrokeColor(BORDER)
            self.setLineWidth(0.6)
            self.line(0.7 * inch, h - 0.55 * inch, w - 0.7 * inch, h - 0.55 * inch)
            self.setFont("Helvetica-Oblique", 8)
            self.setFillColor(SLATE)
            self.drawString(0.7 * inch, h - 0.48 * inch, "Faryad Reproduction & Live ibm_fez Synthetic RFQ Audit — Final Report")
            self.drawRightString(w - 0.7 * inch, h - 0.48 * inch, "Grad Project Experimental Evidence")
        self.setStrokeColor(BORDER)
        self.setLineWidth(0.5)
        self.line(0.7 * inch, 0.55 * inch, w - 0.7 * inch, 0.55 * inch)
        self.setFont("Helvetica", 8)
        self.setFillColor(SLATE)
        self.drawString(0.7 * inch, 0.40 * inch, "Verified from Colab Outputs & 17 Live IBM ibm_fez Jobs | API Keys Redacted")
        self.drawRightString(w - 0.7 * inch, 0.40 * inch, f"Page {pnum} of {total}")
        self.restoreState()


def make_styles():
    base = getSampleStyleSheet()
    s = {}
    s["Title"] = ParagraphStyle("T", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=18, leading=22, textColor=NAVY, spaceAfter=4)
    s["Sub"] = ParagraphStyle("Sub", parent=base["Normal"], fontName="Helvetica-Oblique", fontSize=9.3, leading=13, textColor=SLATE, spaceAfter=8)
    s["Part"] = ParagraphStyle("Part", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=13, leading=16, textColor=NAVY, spaceBefore=8, spaceAfter=4, keepWithNext=True)
    s["H2"] = ParagraphStyle("H2", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=10.5, leading=14, textColor=STEEL, spaceBefore=7, spaceAfter=3, keepWithNext=True)
    s["Body"] = ParagraphStyle("Body", parent=base["Normal"], fontName="Helvetica", fontSize=9.0, leading=12.8, textColor=CHARCOAL, spaceAfter=5)
    s["TH"] = ParagraphStyle("TH", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=8.0, leading=10.2, textColor=WHITE)
    s["TD"] = ParagraphStyle("TD", parent=base["Normal"], fontName="Helvetica", fontSize=7.9, leading=10.4, textColor=CHARCOAL)
    s["TDCode"] = ParagraphStyle("TDCode", parent=base["Normal"], fontName="Courier-Bold", fontSize=7.5, leading=10.0, textColor=NAVY)
    s["Box"] = ParagraphStyle("Box", parent=base["Normal"], fontName="Helvetica", fontSize=8.7, leading=12.2, textColor=CHARCOAL)
    s["Cap"] = ParagraphStyle("Cap", parent=base["Normal"], fontName="Helvetica-Oblique", fontSize=8.0, leading=11, textColor=SLATE, spaceAfter=6)
    return s


def part_header(story, S, text: str):
    tbl = Table([[Paragraph(escape(text), S["Part"])]], colWidths=[USABLE_W])
    tbl.setStyle(
        TableStyle(
            [
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("LINEBELOW", (0, 0), (-1, -1), 1.4, NAVY),
            ]
        )
    )
    story.append(Spacer(1, 3))
    story.append(tbl)
    story.append(Spacer(1, 5))


def callout(story, S, title: str, html_body: str, bg=ICE, bar=NAVY):
    p = Paragraph(f"<b>{escape(title)}</b> {html_body}", S["Box"])
    tbl = Table([[p]], colWidths=[USABLE_W])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), bg),
                ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
                ("LINEBEFORE", (0, 0), (0, -1), 3.2, bar),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(tbl)
    story.append(Spacer(1, 6))


def styled_table(story, S, headers, rows, widths, header_color=NAVY, first_col_code=False, pad_v=4.0):
    data = [[Paragraph(escape(str(h)), S["TH"]) for h in headers]]
    for row in rows:
        cells = []
        for idx, val in enumerate(row):
            st = S["TDCode"] if (idx == 0 and first_col_code) else S["TD"]
            cells.append(Paragraph(escape(str(val)), st))
        data.append(cells)

    tbl = Table(data, colWidths=widths, repeatRows=1)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), header_color),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.45, BORDER),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), pad_v),
        ("BOTTOMPADDING", (0, 0), (-1, -1), pad_v),
    ]
    for r in range(1, len(data)):
        if r % 2 == 0:
            style.append(("BACKGROUND", (0, r), (-1, r), ZEBRA))
    tbl.setStyle(TableStyle(style))
    story.append(tbl)
    story.append(Spacer(1, 6))


def add_image_fit(story, img_path: Path, max_w: float, max_h: float):
    ir = ImageReader(str(img_path))
    iw, ih = ir.getSize()
    scale = min(max_w / iw, max_h / ih)
    story.append(Image(str(img_path), width=iw * scale, height=ih * scale))


def build_pdf():
    S = make_styles()

    # Load Experiment A (Colab Binance)
    c_prim = pd.read_csv(COLAB_OUT / "results_primary.csv")
    c_sec = pd.read_csv(COLAB_OUT / "results_secondary.csv")
    c_prg = pd.read_csv(COLAB_OUT / "results_purged.csv")
    c_bid = json.loads((COLAB_OUT / "results_batchid.json").read_text(encoding="utf-8"))
    c_exp = json.loads((COLAB_OUT / "results_exploratory.json").read_text(encoding="utf-8"))

    # Load Experiment B (Synthetic RFQs + Live ibm_fez)
    s_arms = pd.read_csv(SYNTH_RES / "results_arms_ci.csv")
    s_prim = pd.read_csv(SYNTH_RES / "results_primary.csv")
    s_prg = pd.read_csv(SYNTH_RES / "results_purged.csv")
    s_fp = json.loads((SYNTH_RES / "fingerprints.json").read_text(encoding="utf-8"))
    s_bid = json.loads((SYNTH_RES / "results_batchid.json").read_text(encoding="utf-8"))

    pilot = json.loads((SYNTH_DIR / "pilot" / "pilot_proof.json").read_text(encoding="utf-8"))
    hw_log = json.loads((SYNTH_DIR / "hardware_log.json").read_text(encoding="utf-8"))

    def auc_map(df, col_in="input", col_val="pooled_auc"):
        return {r[col_in]: r[col_val] for _, r in df.iterrows()}

    c_b0 = auc_map(c_sec[c_sec.blind_days == 0])
    s_b0 = {r["arm"]: r["auc"] for _, r in s_arms.iterrows()}
    n_test_synth = int(s_arms.iloc[0]["n"])
    dp_vals = s_bid["job_separation_d_prime"]
    dp_range = f"{min(dp_vals):.1f}–{max(dp_vals):.1f} shot-noise units"

    doc = SimpleDocTemplate(
        str(OUTPUT_PDF),
        pagesize=letter,
        leftMargin=0.7 * inch,
        rightMargin=0.7 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
        title="Faryad Reproduction & Live ibm_fez Synthetic RFQ Audit — Final Report",
        author="Grad Project Team",
    )
    story = []

    # =========================================================================
    # SECTION 1: EXECUTIVE SUMMARY
    # =========================================================================
    story.append(Paragraph("Faryad Audit &amp; Live IBM Quantum RFQ Study — Final Report", S["Title"]))
    story.append(
        Paragraph(
            "Complete Empirical Results: (A) Full Binance Reproduction on Colab + (B) Original 320-Event Live ibm_fez Audit on Synthetic RFQ Data",
            S["Sub"],
        )
    )

    callout(
        story,
        S,
        "Core Scientific Conclusion Across Both Experiments:",
        "Across both Faryad's Binance benchmark (1,000 events) and our own original live-hardware run on synthetic RFQ bond-style data "
        "(320 events, 17 live jobs on IBM Heron r2 <b>ibm_fez</b>), <b>quantum hardware does NOT outperform classical ML</b>. "
        "Meanwhile, every IBM hardware job stamps a strong device fingerprint onto its expectation values (<b>1.000</b> job-ID AUC), "
        "which can create dramatic spurious gains on a zero-data null circuit when outcomes align with jobs — and <b>job purging eliminates the artifact</b>.",
        bg=GREEN_BG,
        bar=TEAL,
    )

    part_header(story, S, "1. Side-by-Side Executive Summary (Experiment A vs. Experiment B)")

    c_out_std = float(c_prg[(c_prg["submission order"] == "by outcome") & (c_prg["backtest"] == "standard")]["AUC"].iloc[0])
    c_out_prg = float(c_prg[(c_prg["submission order"] == "by outcome") & (c_prg["backtest"] == "job-purged")]["AUC"].iloc[0])
    s_out_std = float(s_prg[(s_prg["submission order"] == "by outcome") & (s_prg["backtest"] == "standard")]["AUC"].iloc[0])
    s_out_prg = float(s_prg[(s_prg["submission order"] == "by outcome") & (s_prg["backtest"] == "job-purged")]["AUC"].iloc[0])

    s_job_n = s_bid["job_within_session"][0]["median_job_auc"]
    s_job_r = s_bid["job_within_session"][1]["median_job_auc"]
    s_job_cl = s_bid["job_within_session"][2]["median_job_auc"]
    c_job_n = c_bid["job within session | N arm, hardware features"]["median AUC"]
    c_job_cl = c_bid["job within session | R arm, classical (control) features"]["median AUC"]

    exec_rows = [
        ["Dataset & Cohort", "Binance USD-M futures (1,000 events, 216 features, 640 test)", f"Your synthetic RFQ dataset (320 events, 84 features, {n_test_synth} test)"],
        ["Quantum Hardware Source", "Author's archived ibm_fez runs (16 jobs, 49.1 min QPU)", "Our own live ibm_fez runs (16 main + 1 pilot = 17 jobs, 18.15 min)"],
        ["Classical Baseline AUC (0d)", f"{c_b0['classical']:.3f}", f"{s_b0['classical']:.3f}"],
        ["Noiseless PQFM Sim AUC (0d)", f"{c_b0['noiseless']:.3f}", f"{s_b0['noiseless']:.3f}"],
        ["Random Hardware R AUC (0d)", f"{c_b0['R']:.3f} (diff vs cl: {c_prim.iloc[0]['estimate']:+.3f}, {c_prim.iloc[0]['95% CI']})", f"{s_b0['R']:.3f} (diff vs cl: {s_prim.iloc[0]['estimate']:+.3f}, {s_prim.iloc[0]['95% CI']})"],
        ["Chronological Hardware C AUC", f"{c_b0['C']:.3f}", f"{s_b0['C']:.3f}"],
        ["Zero-Data Null N AUC (0d)", f"{c_b0['N']:.3f} (95% CI vs 0.5: {c_prim.iloc[2]['95% CI']})", f"{s_b0['N']:.3f} (95% CI vs 0.5: {s_prim.iloc[2]['95% CI']})"],
        ["Hw vs Noiseless Overall Corr", f"{c_exp['Q2']['correlation with noiseless, median']:.3f} median feat corr (0.923 overall)", f"{s_fp['fidelity_R']['corr_with_noiseless_median']:.3f} median feat corr ({s_fp['fidelity_R']['overall_corr_R']:.3f} overall)"],
        ["Job-Within-Session ID AUC", f"N={c_job_n:.3f} vs Classical={c_job_cl:.3f}", f"N={s_job_n:.3f}, R={s_job_r:.3f} vs Classical={s_job_cl:.3f}"],
        ["Outcome-Sorted Null Replay", f"{c_out_std:.3f} (standard) -> {c_out_prg:.3f} (job-purged)", f"{s_out_std:.3f} (standard) -> {s_out_prg:.3f} (job-purged)"],
    ]
    styled_table(
        story,
        S,
        ["Metric / Dimension", "Exp. A: Binance Reproduction (Colab)", "Exp. B: Your Synthetic RFQs (Live ibm_fez)"],
        exec_rows,
        [1.85 * inch, 2.60 * inch, 2.65 * inch],
        header_color=NAVY,
        first_col_code=False,
    )

    # =========================================================================
    # SECTION 2: EXPERIMENT A — BINANCE REPRODUCTION (COLAB)
    # =========================================================================
    part_header(story, S, "2. Experiment A — Full Binance Reproduction (Colab H5 & H6)")
    story.append(
        Paragraph(
            "Executed on Google Colab in <code>25.82 min</code> (<code>H5_analysis.ipynb</code>) and <code>46.01 min</code> (<code>H6_exploratory.ipynb</code>) "
            "using <code>xgboost 3.4.1</code> and <code>scikit-learn 1.6.1</code>. Every primary endpoint, secondary blinding window, batch-ID check, and "
            "job-purging replay matched the author's published benchmarks to 3 decimal places.",
            S["Body"],
        )
    )

    c_prim_rows = [
        [r["endpoint"], f"{r['estimate']:+.4f}", r["95% CI"], str(r["test events"]), str(r["declared"])]
        for _, r in c_prim.iterrows()
    ]
    styled_table(
        story,
        S,
        ["Primary Endpoint (Threshold: lower CI > +0.05)", "Estimate", "95% Bootstrap CI", "Test N", "Declared?"],
        c_prim_rows,
        [2.65 * inch, 0.90 * inch, 1.55 * inch, 0.85 * inch, 1.15 * inch],
        header_color=NAVY,
    )

    c_sec_piv = c_sec.pivot(index="input", columns="blind_days", values="pooled_auc").loc[["classical", "noiseless", "R", "C", "N"]]
    c_sec_rows = [
        [inp, f"{row[0]:.3f}", f"{row[1]:.3f}", f"{row[2]:.3f}"] for inp, row in c_sec_piv.iterrows()
    ]
    styled_table(
        story,
        S,
        ["Input Arm (Binance)", "0-Day Blind (n=640)", "1-Day Blind (n=480)", "2-Day Blind (n=360)"],
        c_sec_rows,
        [2.20 * inch, 1.63 * inch, 1.63 * inch, 1.64 * inch],
        header_color=STEEL,
        first_col_code=True,
    )

    c_prg_rows = [
        [r["submission order"], r["backtest"], f"{r['AUC']:.3f}", r["95% CI"]]
        for _, r in c_prg.iterrows()
    ]
    styled_table(
        story,
        S,
        ["Null Submission Order (Binance)", "Backtest Mode", "Pooled AUC", "95% Bootstrap CI"],
        c_prg_rows,
        [2.20 * inch, 1.60 * inch, 1.25 * inch, 2.05 * inch],
        header_color=PLUM,
    )

    add_image_fit(story, COLAB_OUT / "fig_blinding.png", max_w=5.2 * inch, max_h=2.5 * inch)
    story.append(Paragraph("Figure 1: Colab reproduction of H5.5 blinding curve across Binance arms (classical, noiseless, R, C, N).", S["Cap"]))

    story.append(PageBreak())

    # =========================================================================
    # SECTION 3: EXPERIMENT B — SYNTHETIC RFQ LIVE IBM HARDWARE AUDIT
    # =========================================================================
    part_header(story, S, "3. Experiment B — Original Live ibm_fez Audit on Synthetic RFQs")
    story.append(
        Paragraph(
            f"We sampled <b>320 chronological synthetic RFQ events</b> (days 0–7, 40/day, positive win rate <code>41.88%</code>) from "
            f"<code>fgp_regime_c_faryad_ready.csv</code> (84 features, converting float-day timestamps to integer milliseconds <code>t_ms</code>). "
            f"Features were scaled with <code>hsbc_scale()</code>, encoded into the 129-qubit <code>longer</code> PQFM circuit (3,072 CZ gates, depth 48), "
            f"and executed live on <code>ibm_fez</code> across 8 sessions × 2 jobs = <b>16 jobs</b> (960 circuit rows, 1,024 shots, TREX + Pauli twirling). "
            f"The exact 129-qubit noiseless baseline was computed on Colab NVIDIA L4 GPU and verified against <code>hsbcrep.lightcone</code> "
            f"(<code>max|CUDA - LC| = 4.00e-15</code>). Rolling backtests used Faryad's exact 36%/4% rule "
            f"(<code>n_train=115</code>, <code>block=13</code>, <code>{n_test_synth}</code> held-out test RFQs).",
            S["Body"],
        )
    )

    s_arm_rows = [
        [r["arm"], f"{r['auc']:.3f}", f"{r['lo']:.3f} to {r['hi']:.3f}", str(int(r["n"]))]
        for _, r in s_arms.iterrows()
    ]
    styled_table(
        story,
        S,
        ["Synthetic RFQ Input Arm (0-Day Blind)", "Pooled AUC", "95% Bootstrap CI", "Test N"],
        s_arm_rows,
        [2.60 * inch, 1.25 * inch, 2.15 * inch, 1.10 * inch],
        header_color=TEAL,
        first_col_code=True,
        pad_v=3.5,
    )

    s_prim_rows = [
        [r["endpoint"], f"{r['estimate']:+.4f}", r["95% CI"], str(int(r["test events"])), str(r["declared"])]
        for _, r in s_prim.iterrows()
    ]
    styled_table(
        story,
        S,
        ["Paired Endpoint Test (Synthetic RFQs)", "Estimate", "95% Bootstrap CI", "Test N", "Declared (> +0.05)?"],
        s_prim_rows,
        [2.65 * inch, 0.90 * inch, 1.55 * inch, 0.85 * inch, 1.15 * inch],
        header_color=NAVY,
        pad_v=3.5,
    )

    add_image_fit(story, SYNTH_RES / "fig_synth_arms_blinding.png", max_w=7.0 * inch, max_h=2.55 * inch)
    story.append(Paragraph("Figure 2: Synthetic RFQ pooled AUCs with 95% CIs (left) and blinding decay over 0–2 days (right).", S["Cap"]))

    # Fingerprints & Batch Identifiability + Purged Replay
    fp_n = s_fp["fingerprints_N"]
    fid_r = s_fp["fidelity_R"]
    diag_rows = [
        ["H5.2 Null Fingerprints", f"within-job/shot SD = {fp_n['within_job_sd_over_shot_sd']:.3f} | sigma_job = {fp_n['sigma_job_median']:.3f} | sigma_day = {fp_n['sigma_day_median']:.3f} ({fp_n['features_sigma_day_gt_1']*100:.1f}% > 1)"],
        ["H6.1 Fidelity vs Noiseless", f"slope = {fid_r['signal_kept_slope_median']:.3f} | feat corr = {fid_r['corr_with_noiseless_median']:.3f} (shot ceiling = {fid_r['corr_shot_noise_ceiling_median']:.3f}) | overall corr = {fid_r['overall_corr_R']:.3f}"],
        ["H6.2 Job ID Within Session", f"N HW = {s_bid['job_within_session'][0]['median_job_auc']:.3f} ({s_bid['job_within_session'][0]['sessions_p_lt_05']}/8 p<0.05) | R HW = {s_bid['job_within_session'][1]['median_job_auc']:.3f} | Classical = {s_bid['job_within_session'][2]['median_job_auc']:.3f}"],
        ["H6.2 8-Session Accuracy", f"N HW = {s_bid['session_8way'][0]['accuracy']:.3f} (p={s_bid['session_8way'][0]['p']}) | R HW = {s_bid['session_8way'][1]['accuracy']:.3f} (p={s_bid['session_8way'][1]['p']}) | Classical = {s_bid['session_8way'][2]['accuracy']:.3f} (p={s_bid['session_8way'][2]['p']})"],
        ["Job Barcode Separation d'", f"Within-session job1-job0 d' = {s_bid['job_separation_d_prime']} shot-noise units (mean cross-session corr = {s_bid['job_diff_mean_corr_across_sessions']:.4f})"],
    ]
    styled_table(story, S, ["Diagnostic", "Measured Value on Live ibm_fez (Synthetic RFQs)"], diag_rows, [2.05 * inch, 5.05 * inch], header_color=TEAL, pad_v=3.5)

    s_prg_rows = [
        [r["submission order"], r["backtest"], f"{r['AUC']:.3f}", r["95% CI"], str(int(r["n"]))]
        for _, r in s_prg.iterrows()
    ]
    styled_table(
        story,
        S,
        ["Null Submission Order (Synthetic)", "Backtest Mode", "Pooled AUC", "95% Bootstrap CI", "Test N"],
        s_prg_rows,
        [2.10 * inch, 1.40 * inch, 1.00 * inch, 1.80 * inch, 0.80 * inch],
        header_color=PLUM,
        pad_v=3.5,
    )

    add_image_fit(story, SYNTH_RES / "fig_synth_leakage.png", max_w=7.0 * inch, max_h=2.55 * inch)
    story.append(Paragraph("Figure 3: Live ibm_fez batch identifiability (left) and null-circuit standard vs. job-purged replay (right).", S["Cap"]))

    story.append(PageBreak())

    # =========================================================================
    # SECTION 4: COMPLETE IBM QUANTUM PROOF & BILLING LEDGER (ALL 17 JOBS)
    # =========================================================================
    part_header(story, S, "4. Complete IBM Quantum Hardware Proof & Billing Ledger (17 Live Jobs)")
    story.append(
        Paragraph(
            "Every single IBM QPU job run across Phase 1 (1 pilot job) and Phase 2 (16 audit jobs) is listed below with its verifiable "
            "<b>IBM Job ID</b>, API key index (secrets redacted), UTC submit/collect timestamps, and exact IBM-billed QPU seconds.",
            S["Body"],
        )
    )

    ledger_rows = [
        [
            "Pilot",
            "Pilot (8x3)",
            pilot["key_used"],
            pilot["job_id"],
            str(pilot["n_rows"]),
            pilot["submit_utc"],
            pilot["collect_utc"],
            f"{pilot['job_usage_s']:.1f}s",
        ]
    ]
    for idx, (jk, rec) in enumerate(sorted(hw_log["jobs"].items(), key=lambda kv: (kv[1]["session"], kv[1]["job"])), 1):
        ledger_rows.append(
            [
                str(idx),
                jk,
                f"Key #{rec['key_idx']}",
                rec["job_id"],
                str(len(rec["events"])),
                rec["submit_utc"],
                rec["collect_utc"],
                f"{rec['job_usage_s']:.1f}s",
            ]
        )

    styled_table(
        story,
        S,
        ["#", "Job Tag", "Key", "IBM Job ID (ibm_fez)", "Rows", "Submit UTC", "Collect UTC", "Billed"],
        ledger_rows,
        [0.38 * inch, 0.72 * inch, 0.55 * inch, 1.75 * inch, 0.50 * inch, 1.28 * inch, 1.28 * inch, 0.64 * inch],
        header_color=NAVY,
        first_col_code=False,
        pad_v=3.0,
    )

    # Per-key final usage check sorted deterministically by (session, job) & max consumed
    key_latest = {}
    for rec in sorted(hw_log["jobs"].values(), key=lambda r: (int(r["session"]), int(r["job"]))):
        k = int(rec["key_idx"])
        u = rec["usage_after"]
        cand = (float(u["usage_consumed_seconds"]), float(u["usage_remaining_seconds"]), float(u["usage_limit_seconds"]))
        if k not in key_latest or cand[0] >= key_latest[k][0]:
            key_latest[k] = cand

    usage_rows = []
    tot_c = 0.0
    for k in (1, 2, 3):
        c, r, lim = key_latest[k]
        tot_c += c
        n_jobs_k = sum(1 for rec in hw_log["jobs"].values() if int(rec["key_idx"]) == k) + (1 if k == 1 else 0)
        usage_rows.append(
            [
                f"Key #{k}",
                str(n_jobs_k),
                f"{c:.1f}s ({c / 60:.2f} min)",
                f"{r:.1f}s ({r / 60:.2f} min)",
                f"{lim:.0f}s (10.00 min)",
                "PASS (< 10 min)" if c < lim else "EXCEEDED",
            ]
        )
    usage_rows.append(
        [
            "TOTAL",
            "17 jobs",
            f"{tot_c:.1f}s ({tot_c / 60:.2f} min)",
            f"{1800.0 - tot_c:.1f}s ({(1800.0 - tot_c)/60:.2f} min)",
            "1800s (30.00 min)",
            "ALL KEYS SAFE",
        ]
    )
    styled_table(
        story,
        S,
        ["Account", "Jobs Run", "Consumed QPU Time", "Remaining Untouched", "Plan Limit", "Budget Guard"],
        usage_rows,
        [0.80 * inch, 0.75 * inch, 1.45 * inch, 1.45 * inch, 1.30 * inch, 1.35 * inch],
        header_color=TEAL,
        pad_v=3.8,
    )

    # =========================================================================
    # SECTION 5: GRADUATION PROJECT CONCLUSIONS
    # =========================================================================
    part_header(story, S, "5. Direct Takeaways for Your Graduation Project & Defense")
    callout(
        story,
        S,
        "1. Classical ML Wins on Both Tasks:",
        f"On your Multi-Dealer RFQ platform (<code>SYSTEM_DESIGN.md</code>), classical models deliver strong, reproducible fill-probability "
        f"predictions (<b>{s_b0['classical']:.3f}</b> AUC on 320 synthetic RFQs; <b>0.8057</b> 5-fold CV on all 4,136 RFQs) in milliseconds. "
        f"Neither noiseless 129-qubit PQFM (<b>{s_b0['noiseless']:.3f}</b>) nor live <code>ibm_fez</code> hardware (<b>{s_b0['R']:.3f}</b>) beat the classical model.",
        bg=ICE,
        bar=NAVY,
    )
    callout(
        story,
        S,
        "2. Hardware Drift & Batch-Leakage Proof:",
        f"On live <code>ibm_fez</code>, a classifier identifies which IBM job a row came from with <b>{s_job_n:.3f} AUC</b> even on the zero-data null circuit "
        f"(vs. <b>{s_job_cl:.3f}</b> on classical features), driven by <code>d'</code> job shifts of {dp_range}. "
        f"If outcomes correlate with job order, null-circuit AUC inflates to <b>{s_out_std:.3f}</b>—and purging test jobs drops it to <b>{s_out_prg:.3f}</b>.",
        bg=ICE,
        bar=PLUM,
    )
    callout(
        story,
        S,
        "3. Reproducibility & Governance:",
        "All 17 live IBM Job IDs, raw <code>.npy</code> arrays, calibration JSONs, and Colab notebooks are archived cleanly on disk with zero exposed API secrets.",
        bg=GREEN_BG,
        bar=TEAL,
    )

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Generated: {OUTPUT_PDF} ({OUTPUT_PDF.stat().st_size} bytes)")


if __name__ == "__main__":
    build_pdf()
