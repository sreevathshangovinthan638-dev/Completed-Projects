"""Private demonstration summary. Do not publish case-level output."""

from datetime import datetime
from textwrap import wrap
import pandas as pd
from reportlab.pdfgen.canvas import Canvas
from .final_demo import RESULTS, PAD, ISIC, BINARY


def render(df, tests):
    stamp = datetime.now().isoformat(timespec="minutes")
    failed = [k for k, v in tests.items() if v == "FAIL"]
    wrong = df[df.reference.notna() & df.top.notna() & df.reference.ne(df.top)]
    n = len(tests) - len(failed)
    summary = f"{n} passed   /   {len(failed)} failed   /   {len(wrong)} incorrect top labels before abstention"
    errors = ", ".join(wrong.case) or "None"
    binary = df.loc[df.case == "Binary"].iloc[0]
    notes = [
        f"Incorrect top labels occurred in {errors}. The system abstained on {sum(wrong.status == 'abstain')} of these {len(wrong)} cases. Cases repeat images and deliberately stress the model. Do not infer accuracy from this set.",
        f"Only the binary head estimates the malignant label (BCC, SCC or MEL versus NEV). This PAD example scored {binary.risk:.2%} after validation temperature scaling with T = {binary.temperature:.4f}. This is not a patient risk estimate.",
        "Confidence is the highest temperature-scaled score. Entropy uses 30 dropout passes. Poor quality, high entropy or an unfamiliar input triggers abstention and referral for professional review. Rejected files receive no score.",
        "Pending validation includes broader unrelated photos, external calibration and clinical safety. Two unrelated photos cannot establish reliable rejection. Grad-CAM++ previously showed weak sensitivity to classifier randomization. Heatmaps are exploratory.",
    ]
    method = [
        "Use the first acceptable PAD test photo with all 14 matched fields. Repeat with age, sex and site, then without data. For stress cases use the first poor photo and the acceptable photo with highest recorded entropy.",
        "Use the first acceptable ISIC test image and the first acceptable PAD example in the combined binary test split. Compare saved class probabilities within 0.0001 absolute tolerance. No training or threshold changes.",
        "Derive temporary truncated and BMP files from the PAD image. Test unrelated photos from scikit-learn (china.jpg and flower.jpg). Python socket connections and Torch Hub downloads are blocked during inference.",
    ]
    md = [
        "# DermaFusion-X | System test report",
        stamp,
        "**Private research only. No clinical validation.**",
        summary,
        "Failed checks include " + ", ".join(failed)
        if failed
        else "No functional failures.",
        *notes,
        "## Test design",
        *method,
        "## Checkpoints",
        *[f"- models/checkpoints/{name}/best.pt" for name in (PAD, ISIC, BINARY)],
        "## Checks",
        "| Check | Outcome |\n|---|---|\n"
        + "\n".join(f"| {k} | {v} |" for k, v in tests.items()),
        "## Reproduction",
        "Run `python -m src.demo_tests` from the project root with the trusted local study files. See `DEMO_RESULTS.csv` for per-case outputs and relative PDF paths. Empty fields are unavailable or inapplicable. Keep individual PDFs and notebook outputs private.",
        "The bundled [china](https://www.flickr.com/photos/danielbuechele/6061409035/) and [flower](https://www.flickr.com/photos/vultilion/6056698931/) photos are credited in sklearn/datasets/images/README.txt under [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/).",
    ]
    (RESULTS / "SYSTEM_TEST_REPORT.md").write_text("\n\n".join(md), encoding="utf8")
    pdf = Canvas(str(RESULTS / "FINAL_DEMO_REPORT.pdf"), pagesize=(595, 842))
    pdf.setTitle("DermaFusion-X | Offline demonstration")
    navy = "#14334A"
    teal = "#006C68"
    rust = "#963D1E"

    def label(x, y, text, size=10, color=navy, bold=False):
        pdf.setFillColor(color)
        pdf.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        pdf.drawString(x, y, str(text))

    def page(i, title):
        label(
            36,
            799,
            "DERMAFUSION-X    /    OFFLINE RESEARCH                                      "
            + stamp,
            10,
            teal,
            True,
        )
        label(36, 756, title, 25, navy, True)
        label(36, 728, summary, 12, teal if not failed else rust, True)
        label(
            36,
            30,
            "PRIVATE    /    No clinical validation. Professional review required.",
            9,
            rust,
            True,
        )
        label(525, 30, f"{i} / 2")

    def paragraph(y, t):
        for line in wrap(t, 104):
            label(36, y, line, 10)
            y -= 14
        return y - 10

    page(1, "Prediction outcomes")

    def table_row(y, values, color=navy, bold=False):
        for x, v in zip([38, 137, 211, 285, 350, 412], values):
            label(x, y, v, 9, color, bold)

    table_row(
        690,
        ["Case", "Reference", "Top label", "Confidence", "Entropy", "Decision"],
        teal,
        True,
    )
    y = 666
    for i, r in df.iterrows():
        if i % 2 == 0:
            pdf.setFillColor("#EBF3F5")
            pdf.rect(35, y - 6, 525, 20, fill=1, stroke=0)
        table_row(
            y,
            [
                r.case,
                r.reference if pd.notna(r.reference) else "-",
                r.top if pd.notna(r.top) else "-",
                f"{r.probability:.1%}" if pd.notna(r.probability) else "-",
                f"{r.entropy:.3f}" if pd.notna(r.entropy) else "-",
                r.status,
            ],
            rust if i in wrong.index else navy,
        )
        y -= 22
    label(36, y - 12, "How to read these cases", 14, teal, True)
    y -= 36
    for note in notes:
        y = paragraph(y, note)
    pdf.showPage()
    page(2, "System checks")
    y = 692
    for k, v in tests.items():
        label(36, y, k)
        label(496, y, v, 10, teal if v == "PASS" else rust, True)
        y -= 19
    label(36, y - 10, "Sample selection and replay", 14, teal, True)
    y -= 34
    for note in method:
        y = paragraph(y, note)
    pdf.showPage()
    pdf.save()
