"""
report_pdf.py - builds the HeartAI patient PDF report.

Used by app.py:
    from report_pdf import build_patient_report
    pdf_bytes = build_patient_report(...)

Requires:  pip install reportlab matplotlib
"""
import io
from datetime import datetime
from xml.sax.saxutils import escape

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.units import mm  # noqa: E402
from reportlab.platypus import (  # noqa: E402
    BaseDocTemplate, Frame, Image, KeepTogether, PageTemplate, Paragraph,
    Spacer, Table, TableStyle,
)

NAVY = colors.HexColor("#12315F")
BLUE = colors.HexColor("#1F4E9A")
SAFFRON = colors.HexColor("#E8730C")
GREEN = colors.HexColor("#138808")
RED = colors.HexColor("#B91C1C")
LIGHT = colors.HexColor("#EEF2F7")
BORDER = colors.HexColor("#C9D3E0")
INK = colors.HexColor("#0F172A")
MUTED = colors.HexColor("#475569")

# General adult reference ranges (screening context only).
# (low, high, text)  - None means "no limit on that side".
REFERENCE = {
    "age": (None, None, "n/a"),
    "blood_pressure": (90, 119, "90 - 119 mmHg"),
    "cholesterol": (None, 199, "below 200 mg/dL"),
    "bmi": (18.5, 24.9, "18.5 - 24.9 kg/m2"),
    "glucose_level": (70, 99, "70 - 99 mg/dL (fasting)"),
}


# ---------------------------------------------------------------------------
# Images (drawn here, so no downloads or external files are needed)
# ---------------------------------------------------------------------------

def _blur(img, sigma):
    try:
        from scipy.ndimage import gaussian_filter
        return gaussian_filter(img, sigma)
    except Exception:
        radius = int(3 * sigma)
        x = np.arange(-radius, radius + 1)
        k = np.exp(-(x ** 2) / (2 * sigma ** 2))
        k /= k.sum()
        out = np.apply_along_axis(lambda m: np.convolve(m, k, mode="same"), 0, img)
        return np.apply_along_axis(lambda m: np.convolve(m, k, mode="same"), 1, out)


def _xray_image(heart_scale=1.0, seed=7):
    """Stylised PA chest radiograph (synthetic, for illustration only).
    Returns (image, heart_left_x, heart_right_x, thorax_left_x, thorax_right_x)."""
    rng = np.random.default_rng(seed)
    H, W = 640, 520
    yy, xx = np.mgrid[0:H, 0:W].astype(float)

    def ell(cx, cy, rx, ry, power=2.0, angle=0.0):
        a = np.deg2rad(angle)
        dx, dy = xx - cx, yy - cy
        u = dx * np.cos(a) + dy * np.sin(a)
        v = -dx * np.sin(a) + dy * np.cos(a)
        return np.clip(1 - ((u / rx) ** 2 + (v / ry) ** 2) ** (power / 2), 0, 1)

    img = np.full((H, W), 0.03)

    # body / soft tissue (wider at the base, narrower at the neck)
    half_w = 150 + 95 * np.clip(yy / 300.0, 0, 1) ** 0.6
    inside = np.clip((half_w - np.abs(xx - 260)) / 26.0, 0, 1)
    img += 0.58 * inside
    # neck / trachea
    img -= 0.10 * np.exp(-((xx - 260) ** 2) / (2 * 9 ** 2)) * (yy < 190) * inside

    # lungs (air = dark), tapered at the top (apices)
    right_lung = ell(163, 318, 98, 222, 2.5)
    left_lung = ell(367, 312, 90, 212, 2.5)
    img -= 0.46 * np.clip(right_lung * 1.5, 0, 1)
    img -= 0.46 * np.clip(left_lung * 1.5, 0, 1)
    lung_mask = np.clip((right_lung + left_lung) * 1.5, 0, 1)

    # spine + vertebrae
    img += 0.20 * np.exp(-((xx - 260) ** 2) / (2 * 13 ** 2)) * inside
    for k in range(15):
        y = 70 + k * 36
        img += 0.06 * np.exp(-((yy - y) ** 2) / (2 * 4 ** 2)) * np.exp(-((xx - 260) ** 2) / (2 * 20 ** 2))

    # lung vessels (hilar markings)
    for side in (-1, 1):
        for ang, ln in ((-35, 120), (-10, 135), (15, 120), (40, 90)):
            t = np.linspace(0, ln, 160)
            x0, y0 = 260 + side * 28, 300
            xs = x0 + side * t * np.cos(np.deg2rad(ang))
            ys = y0 + t * np.sin(np.deg2rad(ang)) * 1.4
            for x_, y_ in zip(xs, ys):
                xi, yi = int(x_), int(y_)
                if 0 <= xi < W and 0 <= yi < H:
                    img[yi, xi] += 0.07 * lung_mask[yi, xi]

    # heart (patient's left = viewer's right), tilted with apex pointing down-right
    hcx, hcy = 292, 408
    rx, ry = 84 * heart_scale, 70 * heart_scale
    heart = ell(hcx, hcy, rx, ry, 2.2, angle=-22)
    img += 0.50 * np.clip(heart * 1.7, 0, 1)
    img += 0.16 * ell(262, 395, 38 * heart_scale, 62 * heart_scale, 2.2)   # right atrial border
    # aortic knob + great vessels
    img += 0.34 * ell(298, 218, 32, 36, 2.2)
    img += 0.22 * ell(272, 262, 26, 62, 2.2)

    # diaphragm domes
    img += 0.34 * np.clip((yy - (508 - 42 * np.exp(-((xx - 155) / 135) ** 2))) / 22, 0, 1) * (xx < 262)
    img += 0.34 * np.clip((yy - (500 - 40 * np.exp(-((xx - 375) / 125) ** 2))) / 22, 0, 1) * (xx >= 262)

    # ribs: posterior ribs slope down-and-out, anterior ribs slope down-and-in
    for side in (-1, 1):
        for k in range(9):
            y0 = 105 + k * 44
            d = np.linspace(20, 215, 300)
            ys_post = y0 + 0.55 * d - 0.0009 * d ** 2
            for x_, y_ in zip(d, ys_post):
                xi, yi = int(260 + side * x_), int(y_)
                if 0 <= xi < W and 0 <= yi < H - 1:
                    img[yi:yi + 2, xi] += 0.06
            d2 = np.linspace(40, 200, 220)
            ys_ant = y0 + 105 + 0.62 * (215 - d2)
            for x_, y_ in zip(d2, ys_ant):
                xi, yi = int(260 + side * x_), int(y_)
                if 0 <= xi < W and 0 <= yi < H - 1:
                    img[yi:yi + 2, xi] += 0.035
    # clavicles
    for side in (-1, 1):
        xs = np.linspace(15, 235, 300)
        ys = 118 - (xs - 15) * 0.06 + 10 * np.sin(xs / 62.0)
        for x_, y_ in zip(xs, ys):
            xi, yi = int(260 + side * x_), int(y_)
            if 0 <= xi < W:
                img[yi - 2:yi + 3, xi] += 0.13

    img = _blur(img, 2.0)
    img += rng.normal(0, 0.010, img.shape)
    img = np.clip(img, 0, 1) ** 1.12

    heart_l, heart_r = hcx - rx * 0.95, hcx + rx * 0.95
    return img, heart_l, heart_r, 85, 435


def _xray_figure_png():
    """Two-panel illustration: normal vs enlarged cardiac silhouette."""
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 5.4), dpi=170)
    fig.patch.set_facecolor("#08121F")
    panels = [
        ("Typical cardiac silhouette", 1.0, "#6EE7B7"),
        ("Enlarged cardiac silhouette (cardiomegaly)", 1.42, "#FCA5A5"),
    ]
    for ax, (title, scale, colour) in zip(axes, panels):
        img, hl, hr, tl, tr = _xray_image(scale)
        ax.imshow(img, cmap="gray", vmin=0, vmax=0.95, aspect="equal")
        ctr = (hr - hl) / (tr - tl)
        ax.set_ylim(672, 0)
        y_heart, y_chest = 545, 606
        ax.plot([hl, hr], [y_heart, y_heart], color=colour, lw=2.4)
        ax.plot([hl, hl], [y_heart - 7, y_heart + 7], color=colour, lw=2.0)
        ax.plot([hr, hr], [y_heart - 7, y_heart + 7], color=colour, lw=2.0)
        ax.text((hl + hr) / 2, y_heart + 20, "Heart width", color=colour, ha="center",
                va="center", fontsize=8, fontweight="bold")
        ax.plot([tl, tr], [y_chest, y_chest], color="#93C5FD", lw=2.4, ls="--")
        ax.plot([tl, tl], [y_chest - 7, y_chest + 7], color="#93C5FD", lw=2.0)
        ax.plot([tr, tr], [y_chest - 7, y_chest + 7], color="#93C5FD", lw=2.0)
        ax.text(260, y_chest + 20, "Chest (thorax) width", color="#93C5FD", ha="center",
                va="center", fontsize=8, fontweight="bold")
        ax.set_title(title, color="white", fontsize=10.5, fontweight="bold", pad=8)
        ax.text(0.5, -0.04, f"Cardiothoracic ratio (illustration) = {ctr:.2f}",
                transform=ax.transAxes, color=colour, ha="center", fontsize=9, fontweight="bold")
        # labels
        ax.annotate("Aortic arch", xy=(300, 218), xytext=(405, 140), color="white", fontsize=7.5,
                    arrowprops=dict(arrowstyle="-", color="white", lw=0.8))
        ax.annotate("Cardiac\nsilhouette", xy=(hl + 30, 410), xytext=(105, 440), color="white",
                    fontsize=7.5, arrowprops=dict(arrowstyle="-", color="white", lw=0.8))
        ax.annotate("Spine", xy=(260, 120), xytext=(60, 80), color="white", fontsize=7.5,
                    arrowprops=dict(arrowstyle="-", color="white", lw=0.8))
        ax.text(70, 250, "R", color="#FDE68A", fontsize=13, fontweight="bold")
        ax.text(440, 250, "L", color="#FDE68A", fontsize=13, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#1F4E9A")
            s.set_linewidth(1.4)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.07, wspace=0.05)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf


def _accuracy_chart_png(comparison, selected):
    rows = sorted(comparison["results"], key=lambda r: r["accuracy"])
    fig, ax = plt.subplots(figsize=(7.6, 3.5), dpi=170)
    cols = ["#138808" if r["model"] == selected else "#1F4E9A" for r in rows]
    vals = [r["accuracy"] * 100 for r in rows]
    ax.barh([r["model"] for r in rows], vals, color=cols, height=0.62)
    for i, v in enumerate(vals):
        ax.text(v + 0.15, i, f"{v:.2f}%", va="center", fontsize=8, color="#1E293B")
    lo = min(vals)
    ax.set_xlim(max(0, lo - 8), min(101.5, max(vals) + 3.5))
    ax.set_xlabel("Accuracy on held-out test data (%)", fontsize=8.5, color="#1E293B")
    ax.tick_params(labelsize=8.5, colors="#334155")
    ax.grid(axis="x", color="#E2E8F0", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("Accuracy of all algorithms (selected algorithm in green)",
                 fontsize=10, color="#12315F", fontweight="bold", loc="left")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return buf


def _probability_chart_png(prob_by_class):
    fig, ax = plt.subplots(figsize=(7.6, 1.25), dpi=170)
    p0 = prob_by_class.get(0, 0) * 100
    p1 = prob_by_class.get(1, 0) * 100
    ax.barh([0], [p0], color="#138808", height=0.55)
    ax.barh([0], [p1], left=[p0], color="#B91C1C", height=0.55)
    if p0 > 6:
        ax.text(p0 / 2, 0, f"Class 0: {p0:.1f}%", ha="center", va="center", color="white",
                fontsize=9, fontweight="bold")
    if p1 > 6:
        ax.text(p0 + p1 / 2, 0, f"Class 1: {p1:.1f}%", ha="center", va="center", color="white",
                fontsize=9, fontweight="bold")
    ax.set_xlim(0, 100)
    ax.set_yticks([])
    ax.tick_params(labelsize=8, colors="#334155")
    ax.set_xlabel("Probability (%)", fontsize=8.5, color="#1E293B")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return buf


# ---------------------------------------------------------------------------
# Page furniture
# ---------------------------------------------------------------------------

def _draw_heart(c, x, y, s, colour):
    p = c.beginPath()
    p.moveTo(x, y - s * 0.9)
    p.curveTo(x - s * 1.6, y + s * 0.1, x - s * 0.9, y + s * 1.2, x, y + s * 0.45)
    p.curveTo(x + s * 0.9, y + s * 1.2, x + s * 1.6, y + s * 0.1, x, y - s * 0.9)
    c.setFillColor(colour)
    c.drawPath(p, fill=1, stroke=0)


def _make_page_decorator(report_id, sample):
    def decorate(c, doc):
        w, h = A4
        c.saveState()
        # tricolour strip
        c.setFillColor(SAFFRON)
        c.rect(0, h - 3 * mm, w / 3, 3 * mm, fill=1, stroke=0)
        c.setFillColor(colors.white)
        c.rect(w / 3, h - 3 * mm, w / 3, 3 * mm, fill=1, stroke=0)
        c.setFillColor(GREEN)
        c.rect(2 * w / 3, h - 3 * mm, w / 3, 3 * mm, fill=1, stroke=0)
        # navy band
        c.setFillColor(NAVY)
        c.rect(0, h - 21 * mm, w, 18 * mm, fill=1, stroke=0)
        c.setFillColor(colors.white)
        c.circle(18 * mm, h - 12 * mm, 6.2 * mm, fill=1, stroke=0)
        _draw_heart(c, 18 * mm, h - 12 * mm, 3.1 * mm, RED)
        c.setFillColor(colors.white)
        c.setFont("Helvetica-Bold", 14)
        c.drawString(28 * mm, h - 11 * mm, "HeartAI Cardiac Risk Assessment Portal")
        c.setFont("Helvetica", 8.5)
        c.setFillColor(colors.HexColor("#FFC889"))
        c.drawString(28 * mm, h - 16.5 * mm, "PATIENT SCREENING REPORT   |   Academic project, CSJM University, Kanpur")
        c.setFillColor(colors.HexColor("#DCE6F5"))
        c.setFont("Helvetica", 8)
        c.drawRightString(w - 15 * mm, h - 11 * mm, f"Report ID: {report_id}")
        c.drawRightString(w - 15 * mm, h - 16.5 * mm, "CONFIDENTIAL")
        # footer
        c.setStrokeColor(SAFFRON)
        c.setLineWidth(1.4)
        c.line(15 * mm, 15 * mm, w - 15 * mm, 15 * mm)
        c.setFillColor(MUTED)
        c.setFont("Helvetica", 7.5)
        c.drawString(15 * mm, 10.5 * mm,
                     "Screening output of a machine-learning model. Not a medical diagnosis. "
                     "Consult a qualified doctor.")
        c.drawRightString(w - 15 * mm, 10.5 * mm, f"Page {doc.page}")
        if sample:
            c.saveState()
            c.setFillColor(colors.Color(0.7, 0.1, 0.1, alpha=0.13))
            c.setFont("Helvetica-Bold", 64)
            c.translate(w / 2, h / 2)
            c.rotate(35)
            c.drawCentredString(0, 0, "SAMPLE PREVIEW")
            c.restoreState()
        c.restoreState()
    return decorate


# ---------------------------------------------------------------------------
# Main builder
# ---------------------------------------------------------------------------

def _styles():
    base = dict(fontName="Helvetica", textColor=INK, leading=13, fontSize=9.5)
    return {
        "title": ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=20, leading=24,
                                textColor=NAVY, spaceAfter=2),
        "sub": ParagraphStyle("sub", fontName="Helvetica", fontSize=9.5, leading=13,
                              textColor=MUTED, spaceAfter=8),
        "h2": ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=12.5, leading=16,
                             textColor=NAVY, spaceBefore=12, spaceAfter=5),
        "body": ParagraphStyle("body", **base),
        "small": ParagraphStyle("small", fontName="Helvetica", fontSize=8, leading=11, textColor=MUTED),
        "cell": ParagraphStyle("cell", fontName="Helvetica", fontSize=8.8, leading=11.5, textColor=INK),
        "cellb": ParagraphStyle("cellb", fontName="Helvetica-Bold", fontSize=8.8, leading=11.5, textColor=INK),
        "th": ParagraphStyle("th", fontName="Helvetica-Bold", fontSize=8.3, leading=10.5,
                             textColor=colors.white),
        "cap": ParagraphStyle("cap", fontName="Helvetica-Oblique", fontSize=8, leading=11,
                              textColor=MUTED, alignment=TA_CENTER),
        "res_t": ParagraphStyle("res_t", fontName="Helvetica-Bold", fontSize=17, leading=21, textColor=INK),
        "res_b": ParagraphStyle("res_b", fontName="Helvetica", fontSize=9.5, leading=13.5,
                                textColor=colors.HexColor("#334155")),
        "big": ParagraphStyle("big", fontName="Helvetica-Bold", fontSize=15, leading=18,
                              textColor=NAVY, alignment=TA_CENTER),
        "biglabel": ParagraphStyle("biglabel", fontName="Helvetica-Bold", fontSize=7.5, leading=10,
                                   textColor=MUTED, alignment=TA_CENTER),
    }


def _p(text, style):
    return Paragraph(escape(str(text)), style)


def _table(data, col_widths, header=True, zebra=True, extra=None):
    t = Table(data, colWidths=col_widths, repeatRows=1 if header else 0)
    style = [
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), BLUE)]
    if zebra:
        for i in range(1 if header else 0, len(data)):
            if i % 2 == 0:
                style.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#F7F9FC")))
    if extra:
        style += extra
    t.setStyle(TableStyle(style))
    return t


def _status(key, value):
    lo, hi, _ = REFERENCE.get(key, (None, None, "n/a"))
    if lo is None and hi is None:
        return "n/a", MUTED
    if hi is not None and value > hi:
        return "Above reference", RED
    if lo is not None and value < lo:
        return "Below reference", colors.HexColor("#B45309")
    return "Within reference", GREEN


def build_patient_report(
    patient_name,
    result,
    features,
    feature_labels,
    feature_units,
    stats=None,
    comparison=None,
    best_name=None,
    all_preds=None,
    sample=False,
):
    """Return the PDF as bytes.

    result      : dict from app.py (prediction, probability, prob_by_class,
                  inputs, model_name, shap, time)
    stats       : {"mean": array, "scale": array, "samples": int} or None
    comparison  : parsed models/model_comparison.json or None
    all_preds   : list of {"model", "prediction", "probability"} or None
    """
    S = _styles()
    feature_units = [u.replace("\u00b2", "2") for u in feature_units]
    now = datetime.now()
    report_id = "HAI-" + now.strftime("%Y%m%d-%H%M%S")
    name = (patient_name or "").strip() or "Not provided"

    buf = io.BytesIO()
    doc = BaseDocTemplate(
        buf, pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm,
        topMargin=27 * mm, bottomMargin=20 * mm,
        title=f"HeartAI Patient Report - {name}", author="HeartAI",
        subject="Cardiac risk screening report",
    )
    w, h = A4
    frame = Frame(doc.leftMargin, doc.bottomMargin, w - doc.leftMargin - doc.rightMargin,
                  h - doc.topMargin - doc.bottomMargin, id="f", leftPadding=0, rightPadding=0,
                  topPadding=0, bottomPadding=0)
    doc.addPageTemplates([PageTemplate(id="p", frames=[frame],
                                       onPage=_make_page_decorator(report_id, sample))])
    CW = w - doc.leftMargin - doc.rightMargin  # content width

    prediction = result["prediction"]
    prob_by_class = result.get("prob_by_class")
    inputs = result["inputs"]
    model_name = result.get("model_name") or "n/a"
    accent = RED if prediction == 1 else GREEN

    best_acc = None
    if comparison and best_name:
        for r in comparison["results"]:
            if r["model"] == best_name:
                best_acc = r["accuracy"]

    story = []
    story.append(_p("Patient Cardiac Risk Report", S["title"]))
    story.append(_p("Machine-learning screening summary generated by HeartAI", S["sub"]))

    # ---- patient details ----
    info = [
        [_p("PATIENT NAME", S["biglabel"]), _p(name, S["cellb"]),
         _p("REPORT DATE", S["biglabel"]), _p(result.get("time") or now.strftime("%d %b %Y, %H:%M"), S["cell"])],
        [_p("REPORT ID", S["biglabel"]), _p(report_id, S["cell"]),
         _p("FINAL ALGORITHM", S["biglabel"]), _p(model_name, S["cellb"])],
    ]
    t = Table(info, colWidths=[30 * mm, CW / 2 - 30 * mm, 32 * mm, CW / 2 - 32 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), LIGHT), ("BACKGROUND", (2, 0), (2, -1), LIGHT),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(t)
    story.append(Spacer(1, 9))

    # ---- result box ----
    if prediction == 1:
        res_title = "Final result: Class 1 predicted"
        res_text = ("The selected algorithm places the entered values in the positive class "
                    "(heart_disease = 1). This indicates a higher-risk screening pattern and is "
                    "not a diagnosis. Please consult a doctor for clinical evaluation.")
    else:
        res_title = "Final result: Class 0 predicted"
        res_text = ("The selected algorithm places the entered values in the negative class "
                    "(heart_disease = 0). This is a screening output and does not rule out heart "
                    "disease. Regular check-ups are still advised.")
    box = Table([[[_p(res_title, S["res_t"]), Spacer(1, 3), _p(res_text, S["res_b"])]]],
                colWidths=[CW])
    box.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
        ("LINEBEFORE", (0, 0), (0, -1), 6, accent),
        ("BACKGROUND", (0, 0), (-1, -1), colors.white),
        ("LEFTPADDING", (0, 0), (-1, -1), 14), ("RIGHTPADDING", (0, 0), (-1, -1), 12),
        ("TOPPADDING", (0, 0), (-1, -1), 10), ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
    ]))
    story.append(box)
    story.append(Spacer(1, 7))

    # ---- key figures ----
    def fig(label, value):
        return [_p(value, S["big"]), _p(label, S["biglabel"])]

    p1 = f"{result['probability'] * 100:.1f}%" if prob_by_class is not None else "n/a"
    p0 = (f"{prob_by_class[0] * 100:.1f}%"
          if prob_by_class is not None and 0 in prob_by_class else "n/a")
    acc_txt = f"{best_acc * 100:.2f}%" if best_acc is not None else "n/a"
    cells = [[fig("PREDICTED CLASS", str(prediction)), fig("CLASS 1 PROBABILITY", p1),
              fig("CLASS 0 PROBABILITY", p0), fig("ALGORITHM TEST ACCURACY", acc_txt)]]
    kt = Table(cells, colWidths=[CW / 4] * 4)
    kt.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.4, BORDER), ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT),
        ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(kt)

    if prob_by_class is not None:
        story.append(Spacer(1, 6))
        story.append(Image(_probability_chart_png(prob_by_class), width=CW, height=CW * 1.25 / 7.6))
        story.append(_p("Probabilities are raw model outputs and have not been verified as "
                        "calibrated real-world risk.", S["cap"]))

    # ---- clinical parameters ----
    story.append(_p("1. Clinical parameters entered", S["h2"]))
    rows = [[_p(x, S["th"]) for x in
             ["Parameter", "Entered value", "Training mean", "Z-score", "General reference", "Position"]]]
    extra = []
    for i, key in enumerate(features):
        val = inputs[key]
        status, scol = _status(key, val)
        mean = f"{stats['mean'][i]:.1f}" if stats else "n/a"
        z = f"{(val - stats['mean'][i]) / stats['scale'][i]:+.2f}" if stats else "n/a"
        ref = REFERENCE.get(key, (None, None, "n/a"))[2]
        rows.append([
            _p(feature_labels[i], S["cellb"]), _p(f"{val:g} {feature_units[i]}", S["cell"]),
            _p(mean, S["cell"]), _p(z, S["cell"]), _p(ref, S["cell"]),
            Paragraph(f'<font color="{scol.hexval()}"><b>{status}</b></font>', S["cell"]),
        ])
    story.append(_table(rows, [30 * mm, 30 * mm, 26 * mm, 20 * mm, 40 * mm, CW - 146 * mm], extra=extra))
    story.append(Spacer(1, 3))
    story.append(_p("Reference ranges are general adult screening guides (blood pressure as systolic). "
                    "Z-score = distance from the training-data mean in standard deviations.", S["small"]))

    # ---- algorithm comparison ----
    if comparison:
        n = len(comparison["results"])
        sec2 = [_p("2. Algorithm comparison and selection", S["h2"])]
        sec2.append(Paragraph(
            f"{n} machine-learning algorithms were trained on the same data "
            f"(n = {comparison.get('n_train', 'n/a'):,}) and tested on the same unseen records "
            f"(n = {comparison.get('n_test', 'n/a'):,}). They were ranked by accuracy, with F1 and "
            f"ROC-AUC as tie-breakers. <b>{escape(str(best_name))}</b> ranked first and was used for "
            f"the final result.", S["body"]))
        sec2.append(Spacer(1, 5))
        sec2.append(Image(_accuracy_chart_png(comparison, best_name), width=CW * 0.84,
                          height=CW * 0.84 * 3.5 / 7.6))
        sec2.append(Spacer(1, 6))
        story.append(KeepTogether(sec2))

        pred_map = {p["model"]: p for p in (all_preds or [])}
        rows = [[_p(x, S["th"]) for x in
                 ["Rank", "Algorithm", "Accuracy", "F1", "ROC-AUC", "This patient", "Class 1 prob."]]]
        extra = []
        for rank, r in enumerate(sorted(comparison["results"], key=lambda r: -r["accuracy"]), start=1):
            pm = pred_map.get(r["model"])
            pc = f"Class {pm['prediction']}" if pm else "n/a"
            pp = f"{pm['probability'] * 100:.1f}%" if pm and pm["probability"] is not None else "n/a"
            sel = r["model"] == best_name
            label = r["model"] + ("  (selected)" if sel else "")
            rows.append([
                _p(rank, S["cell"]), _p(label, S["cellb"] if sel else S["cell"]),
                _p(f"{r['accuracy']:.4f}", S["cell"]), _p(f"{r['f1']:.4f}", S["cell"]),
                _p(f"{r['auc']:.4f}" if r.get("auc") is not None else "n/a", S["cell"]),
                _p(pc, S["cell"]), _p(pp, S["cell"]),
            ])
            if sel:
                extra.append(("BACKGROUND", (0, rank), (-1, rank), colors.HexColor("#E8F7EF")))
        story.append(_table(rows, [14 * mm, 44 * mm, 24 * mm, 22 * mm, 24 * mm, 26 * mm, CW - 154 * mm],
                            zebra=False, extra=extra))
        if all_preds:
            votes = sum(p["prediction"] for p in all_preds)
            story.append(Spacer(1, 3))
            story.append(_p(f"{votes} of {len(all_preds)} algorithms predict class 1 for this patient; "
                            f"{len(all_preds) - votes} predict class 0.", S["small"]))

    # ---- SHAP ----
    shap_info = result.get("shap")
    if shap_info and "values" in shap_info:
        story.append(_p("3. Which values influenced the result (SHAP)", S["h2"]))
        rows = [[_p(x, S["th"]) for x in ["Parameter", "Entered value", "SHAP value", "Effect on class 1"]]]
        order = np.argsort(-np.abs(shap_info["values"]))
        for i in order:
            v = shap_info["values"][i]
            eff = "Pushes toward class 1" if v > 0 else ("Pushes away from class 1" if v < 0 else "No effect")
            col = RED if v > 0 else GREEN
            rows.append([
                _p(feature_labels[i], S["cellb"]), _p(f"{inputs[features[i]]:g} {feature_units[i]}", S["cell"]),
                _p(f"{v:+.4f}", S["cell"]),
                Paragraph(f'<font color="{col.hexval()}"><b>{eff}</b></font>', S["cell"]),
            ])
        story.append(_table(rows, [38 * mm, 40 * mm, 30 * mm, CW - 108 * mm]))
        story.append(Spacer(1, 3))
        story.append(_p("SHAP shows how the model behaved for this input compared with the average "
                        "training profile. It does not show what causes heart disease.", S["small"]))

    # ---- imaging reference ----
    sec = [
        _p("4. Reference imaging: chest radiograph and heart size", S["h2"]),
        Paragraph("A chest X-ray is a common first imaging test for the heart. Doctors compare the width "
           "of the heart with the width of the chest (the <b>cardiothoracic ratio</b>). A ratio "
           "above about 0.5 on a standard PA film can suggest an enlarged heart. HeartAI does not "
           "analyse X-ray images; the pictures below are educational illustrations.", S["body"]),
        Spacer(1, 6),
        Image(_xray_figure_png(), width=CW, height=CW * 5.4 / 9.2),
        Spacer(1, 3),
        _p("Stylised, computer-generated illustrations of a chest radiograph (not images of this "
           "patient or of any real person). R / L mark the patient's right and left sides.", S["cap"]),
    ]
    story.append(KeepTogether(sec))

    # ---- advice + disclaimer ----
    story.append(_p("5. General guidance", S["h2"]))
    for line in (
        "Share this report with a doctor; it is a screening aid, not a substitute for examination, ECG or imaging.",
        "Seek emergency care immediately (112 in India) for severe chest pain, fainting or severe breathlessness.",
        "Healthy habits that support heart health: regular exercise, balanced diet, no tobacco, "
        "controlled blood pressure, cholesterol and blood sugar.",
    ):
        story.append(Paragraph("&bull;&nbsp;&nbsp;" + escape(line), S["body"]))
        story.append(Spacer(1, 2))

    disc = Table([[_p("Medical disclaimer: HeartAI is an academic machine-learning project. It is not a "
                      "certified medical device and cannot diagnose heart disease. Do not start, stop or "
                      "change any medication based on this report.", S["small"])]], colWidths=[CW])
    disc.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFF8E1")),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#EBCF86")),
        ("LINEBEFORE", (0, 0), (0, -1), 4, SAFFRON),
        ("LEFTPADDING", (0, 0), (-1, -1), 10), ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(Spacer(1, 8))
    story.append(disc)

    doc.build(story)
    return buf.getvalue()