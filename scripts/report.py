"""Rebuild the one-page course report from checked-in experiment summaries."""

import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
INK = colors.HexColor("#152B37")
TEAL = colors.HexColor("#00675F")
GREY = colors.HexColor("#536772")


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--members", nargs=4, default=list("ABCD"), metavar=("A", "B", "C", "D")
    )
    args = p.parse_args()
    members = [escape(m) for m in args.members]
    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
    output = ROOT / "reports/midterm.pdf"
    doc = SimpleDocTemplate(
        str(output),
        pagesize=A4,
        leftMargin=46,
        rightMargin=46,
        topMargin=42,
        bottomMargin=36,
        title="SO-101 | Track 1 midterm report",
    )
    story = []

    def para(text, size=10.5, leading=14.5, color=INK, font="Helvetica", after=5):
        style = ParagraphStyle(
            "p",
            fontName=font,
            fontSize=size,
            leading=leading,
            textColor=color,
            spaceAfter=after,
        )
        story.append(Paragraph(text, style))

    def heading(text):
        story.append(Spacer(1, 6))
        para(text, 13, 17, TEAL, "Helvetica-Bold", 4)

    para(
        "EMBODIED ARTIFICIAL INTELLIGENCE   /   TRACK 1   /   02 DEC 2026",
        9,
        13,
        TEAL,
        "Helvetica-Bold",
    )
    para("Learning joint targets for SO-101", 24, 29, INK, "Helvetica-Bold")
    names = " &nbsp; / &nbsp; ".join(
        f'<font name="STSong-Light">{m}</font> ({role})'
        for m, role in zip(members, ["platform", "Lift", "Stack", "Sort"])
    )
    para("Team &nbsp; " + names)
    heading("Problem and implementation")
    para(
        "We study right-arm lifting and stacking, and dual-arm color sorting of 3 cm cubes. "
        "We imported the course SO-101 URDF into MuJoCo, built seeded tabletop resets and "
        "joint-position control, and implemented grasp-height, stable-stack and two-zone success checks."
    )
    para(
        "Using the released real-robot demonstrations, we fitted one residual ridge model per task prompt. "
        "The model predicts a target minus the current joint state from proprioception and an "
        "8 × 6 front-camera RGB thumbnail. Training-set statistics standardize the inputs. "
        "We compare against holding the current pose and fitting the same model with joint state alone."
    )
    heading("Preliminary results on unseen demonstrations")
    para(
        "We held out 20% of whole episodes per task (seed 2026), sampled every tenth frame at 30 Hz, "
        "and fixed the ridge penalty at 10. The table reports mean absolute target error in recorded "
        "joint units, averaged over joints, frames within each episode, and then episodes. Lower is better."
    )
    rows = [["Task", "Train / test episodes", "Hold", "State", "State + RGB"]]
    for task in ("lift", "stack", "sort"):
        r = json.loads((ROOT / f"results/{task}.json").read_text())
        scores = r["episode_macro_mae"]
        rows.append(
            [
                task.title(),
                f"{r['train_episodes']} / {len(r['test_episodes'])}",
                *[f"{scores[key]:.3f}" for key in ("hold", "state", "state_rgb")],
            ]
        )
    table = Table(rows, colWidths=[64, 135, 73, 73, 115], hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), INK),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9.8),
                ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
                (
                    "ROWBACKGROUNDS",
                    (0, 1),
                    (-1, -1),
                    [colors.HexColor("#EDF5F3"), colors.white],
                ),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.extend([table, Spacer(1, 6)])
    rollouts = [
        json.loads((ROOT / f"results/platform/ridge-{task}.json").read_text())
        for task in ("lift", "stack", "sort")
    ]
    rates = ", ".join(
        f"{r['task'].title()} {r['successes']}/{r['n']}" for r in rollouts
    )
    para(
        "Both fitted models improve on holding position. Adding RGB lowers error on Stack and Sort "
        "and slightly increases it on Lift. With the registered front view and provisional encoder-to-URDF "
        f"mapping, RGB ridge achieved {rates} closed-loop successes (seeds 1000–1019). "
        "Every rollout timed out. The offline improvement has yet to translate into task completion."
    )
    heading("Remaining work and owners")
    for date, text in [
        (
            "Dec 3–9",
            "B/C/D build task experts and collect trajectories. A validates the shared interface on a teammate’s machine and checks the remaining hardware conventions.",
        ),
        (
            "Dec 10–16",
            "Evaluate each expert and deployable policy on fixed seeds. Compare visual BC with the ridge baseline. Prototype instruction-conditioned two-arm sorting with an obstacle.",
        ),
        (
            "Week 14 (tentative)",
            "Run the course's 30-minute real-robot session when assigned. Log attempts, outcomes, latency and failure modes for all three tasks.",
        ),
        (
            "Dec 17–29",
            "Run generalization and ablation tests, review related work, record representative successes and failures, and rehearse the video demo.",
        ),
        (
            "Dec 30 / Jan 1–6",
            "Present on Dec 30. Reproduce all results from a clean checkout and package the final report, code, assets, configs and checkpoints by Jan 6.",
        ),
    ]:
        para(f"<b>{date}</b> &nbsp; {text}", 9.8, 13.1, after=3)
    doc.build(story)
    print(output)


if __name__ == "__main__":
    main()
