"""Build the English PDF report. Requires matplotlib; pass the public repository URL."""
import argparse
import json
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["text.parse_math"] = False
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
BG = "#f7f9fc"
INK = "#14253b"
MUTED = "#52657a"
TEAL = "#087f8c"
BLUE = "#355caa"
LINE = "#dbe3ed"
WHITE = "#ffffff"


class Page:
    def __init__(self, number, section, title, subtitle=""):
        self.fig = plt.figure(figsize=(8.27, 11.69), facecolor=BG)
        self.fig.text(.085, .955, "HFT REPLAY  /  IUT ARTIFICIAL INTELLIGENCE", color=TEAL, fontsize=9, weight="bold")
        self.fig.text(.915, .955, f"PROJECT REPORT  /  {number:02}", color=MUTED, fontsize=8, ha="right")
        self.rule(.934)
        self.fig.text(.085, .898, section.upper(), color=TEAL, fontsize=9, weight="bold")
        self.fig.text(.085, .858, title, color=INK, fontsize=23, weight="bold")
        if subtitle:
            self.fig.text(.085, .826, subtitle, color=MUTED, fontsize=10)
        self.y = .785 if subtitle else .810
        self.fig.text(.085, .038, "IUT  /  SOC4040  /  Fall 2026", color=MUTED, fontsize=8)
        self.fig.text(.915, .038, f"{number} / 7", color=MUTED, fontsize=8, ha="right")
        self.rule(.057)

    def rule(self, y):
        self.fig.add_artist(Rectangle((.085, y), .83, .001, transform=self.fig.transFigure,
                                      facecolor=LINE, edgecolor="none"))

    def heading(self, text):
        self.fig.text(.085, self.y, text, color=TEAL, fontsize=13, weight="bold", va="top")
        self.y -= .035

    def para(self, text, width=84, size=11, color=INK, gap=.018, url=None):
        lines = textwrap.wrap(text, width=width, break_long_words=False, break_on_hyphens=False)
        for line in lines:
            self.fig.text(.085, self.y, line, color=color, fontsize=size, va="top", url=url)
            self.y -= .0185
        self.y -= gap

    def item(self, label, text):
        self.heading(label)
        self.para(text)

    def save(self, pdf):
        if self.y < .075:
            raise ValueError(f"Page content overflow: {self.y:.3f}")
        pdf.savefig(self.fig)
        plt.close(self.fig)


def table(page, headers, rows, positions):
    y = page.y
    page.fig.add_artist(Rectangle((.085, y - .034), .83, .036, transform=page.fig.transFigure,
                                  facecolor=INK, edgecolor="none"))
    for x, value in zip(positions, headers):
        page.fig.text(x, y - .015, value, color=WHITE, fontsize=9, weight="bold", va="center")
    y -= .034
    for index, row in enumerate(rows):
        page.fig.add_artist(Rectangle((.085, y - .032), .83, .032, transform=page.fig.transFigure,
                                      facecolor=WHITE if index % 2 == 0 else "#eaf0f6", edgecolor="none"))
        for x, value in zip(positions, row):
            page.fig.text(x, y - .016, str(value), color=INK, fontsize=10, va="center")
        y -= .032
    page.y = y - .018


def build(output, repo, team, team_number):
    evidence = json.loads((ROOT / "evidence/walk-forward-1s.json").read_text())
    fixed = json.loads((ROOT / "evidence/fixed-model-summary.json").read_text())
    selected = evidence["test"]["walk_forward_xgb"]
    baseline = evidence["test"]["persistence"]
    logistic = evidence["test"]["previous_logistic"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(output, metadata={"Title": "HFT Replay - Project Report", "Author": "IUT AI Team"}) as pdf:
        p = Page(1, "Executive overview", "Short-Term Price Direction", "Prediction from limit order books and recent trades")
        p.para(f"Team {team_number}  |  Artificial Intelligence [202602-SOC4040]", size=11, color=TEAL)
        p.item("The problem", "A crypto order book changes rapidly. A researcher needs a consistent way to test whether visible liquidity and recent trades contain information about the next 1–5 seconds of mid-price movement.")
        p.item("Our solution", "HFT Replay turns recorded BTC-USD quotes and trades into Down, Flat or Up forecasts. A local dashboard displays the forecast, the observed outcome and simulated execution results.")
        p.item("Main finding", f"The 1-second walk-forward model reached {selected['macro_f1']:.4f} macro F1 on 34,558 August decisions. The last-move baseline reached {baseline['macro_f1']:.4f}. The target of 0.70 was not reached.")
        p.item("Scope", "This is a research and historical replay application. It does not place orders or guarantee trading profits. The real-data experiment covers three separate UTC days.")
        p.heading("Public source repository")
        p.para(repo, width=92, size=9.5, color=BLUE, url=repo)
        p.save(pdf)

        p = Page(2, "Data and preparation", "From feed to labels", "Real source · Tardis.dev / Coinbase Exchange BTC-USD spot")
        p.item("Recorded coverage", "The archive contains 1,036,791 top-10 book snapshots and 1,234,215 trades from 1 June, 1 July and 1 August 2025. The book grid is 250 ms. These are three isolated days with month-long gaps.")
        p.item("Preparation", "The importer aligns book snapshots to cutoffs, keeps ten levels per side and tracks coverage segments. The feature pipeline rejects crossed books and removes duplicate trade IDs. Windows crossing gaps or split boundaries are excluded.")
        p.item("Features", "Inputs include spread, depth and imbalance at multiple levels, microprice offset, quote age, order flow, recent returns, volatility and buy/sell trade flow. Rolling features use only information available at the forecast time.")
        p.item("Target definition", "Mid-price is (best bid + best ask) / 2. Future return is measured in basis points. At a 0.1 bps threshold, a move above the threshold is Up, below its negative is Down, and the remainder is Flat.")
        p.item("Chronology", "June supplies initial training data, July selects the update policy and probability adjustment, and August is evaluated in chronological four-hour blocks. Earlier August outcomes may enter later training blocks after they become available.")
        p.save(pdf)

        p = Page(3, "Methodology", "Models and evaluation", "A staged comparison with a transparent baseline")
        p.item("Baseline and linear model", "The persistence baseline repeats the sign of the trailing return using the same threshold. A NumPy softmax logistic classifier learns three class probabilities using cross-entropy gradients and regularization. Scaling is fitted on training data.")
        p.item("Neural models", "The custom MLP uses a 32-unit ReLU hidden layer and a three-class output with manual backpropagation. The PyTorch temporal CNN uses two 1D convolutions with 16 channels and kernel size 3, ReLU, average pooling and a linear output.")
        p.para("In the fixed 1-second comparison, test macro F1 was 0.3620 for the CNN, 0.3709 for the MLP, 0.4405 for unweighted logistic regression and 0.4768 for balanced logistic regression.")
        p.item("Boosted trees", "XGBoost compares shallow and deeper fixed trees and a walk-forward policy. The latter uses depth 5, histogram trees and 60 boosting rounds for the multiclass candidate. July selected the multiclass variant and a 0.72 multiplier on Flat probability.")
        p.item("Evaluation", "Macro F1 averages the three class F1 scores equally. Precision measures correctness among predictions of a class. Recall measures the fraction of that actual class found. Accuracy and confusion matrices are also saved.")
        p.item("Implementation and reuse", "The project implements collection, features, labels, NumPy classifiers, replay and simulation. PyTorch, XGBoost, NumPy, Streamlit, Plotly and PyArrow provide infrastructure or model components. Historical data is supplied by Tardis.")
        p.save(pdf)

        p = Page(4, "Experimental results", "What the test showed", "August 2025 · 34,558 decisions · 1-second horizon")
        table(p, ["Approach", "Macro F1", "Accuracy"], [
            ("Last-move baseline", f"{baseline['macro_f1']:.4f}", f"{baseline['accuracy']:.4f}"),
            ("Earlier fixed logistic", f"{logistic['macro_f1']:.4f}", f"{logistic['accuracy']:.4f}"),
            ("Walk-forward XGBoost", f"{selected['macro_f1']:.4f}", f"{selected['accuracy']:.4f}"),
        ], [.10, .55, .75])
        p.heading("Walk-forward class results")
        table(p, ["Class", "Precision", "Recall", "F1", "Support"], [
            (name.title(), f"{v['precision']:.3f}", f"{v['recall']:.3f}", f"{v['f1']:.3f}", f"{v['support']:,}")
            for name, v in selected["classes"].items()
        ], [.10, .29, .46, .63, .76])
        p.para("The walk-forward policy improves macro F1 by 0.0636 over persistence on the same decisions. Its use of earlier outcomes makes it a prequential test. The fixed logistic result is the previously saved comparison on the matching confusion-matrix population.")
        p.heading("Fixed XGBoost horizons")
        table(p, ["Horizon", "Selected model", "Macro F1", "Persistence"], [
            (k, v["selected_model"], f"{v['test']['macro_f1']:.4f}", f"{v['persistence_test']['macro_f1']:.4f}")
            for k, v in fixed["results"].items()
        ], [.10, .29, .55, .73])
        p.para("These fixed-model horizon runs are separate from the adaptive 1-second experiment. Longer horizons did not consistently improve on persistence.", size=10, color=MUTED)
        p.save(pdf)

        p = Page(5, "Critical analysis", "Trade-offs and simulation", "Predictive quality and trading returns answer different questions")
        p.item("Execution assumptions", "The long-only paper simulator starts with $10,000 and uses $1,000 order notional. It models a 250 ms delay, bid/ask execution, 1 bp slippage and a 0.1% fee per side. Positions are closed at the session boundary when required.")
        paper = evidence["paper_trading_scenarios"]
        p.para(f"The selected policy produced {paper['baseline_costs']['trade_count']} simulated trades and net P&L of ${paper['baseline_costs']['net_pnl']:.2f}. Persistence produced {paper['persistence_baseline_costs']['trade_count']:,} trades and net P&L of ${paper['persistence_baseline_costs']['net_pnl']:,.2f}. This comparison is sensitive to the execution and position rules.")
        p.item("Confidence filtering", "A confidence-filtered subset can score better while covering fewer forecasts. At 28.0% test coverage, macro F1 was 0.5616. The full-test result remains 0.5155. Cutoffs were set on validation predictions.")
        p.item("Challenges", "Feed gaps can create false labels. Segment checks prevent windows from bridging gaps. Market regimes shift over time, so the update policy only uses labels available before each block. Costs can overwhelm short-lived signals.")
        p.item("Limitations and next steps", "Three sampled days cannot establish stable performance across regimes. Broader chronological testing, realistic queue position, market impact and latency measurements are needed. No live orders were submitted.")
        p.save(pdf)

        p = Page(6, "Deployment", "Using the local dashboard", "Streamlit interface · saved checkpoints · historical replay")
        p.item("Market replay", "Choose a horizon and a held-out observation. The chart separates historical price, class-based projected price and the subsequently observed price. The projected dollar move uses training-class medians and is not a separately trained regression forecast.")
        p.item("Model evidence", "Inspect macro F1, per-class precision and recall, and paper-trading assumptions. The dashboard shows simulated equity and clearly labels synthetic data when using the bundled offline sample.")
        p.heading("Run the bundled demo")
        for line in ["python3 -m venv .venv", "source .venv/bin/activate",
                     "python -m pip install -e '.[capture,models,app,boost]'",
                     "HFT_DATA_DIR=data/demo HFT_ARTIFACTS_DIR=artifacts/demo streamlit run app.py"]:
            p.para(line, width=90, size=9, color=BLUE, gap=.004)
        p.y -= .018
        p.para("Open the local address printed by Streamlit. The bundled demo uses synthetic records and saved model weights. For the real-market replay, obtain the original data under the provider's terms and regenerate matching checkpoints using the repository instructions.")
        p.item("Delivery boundaries", "The public repository contains code, synthetic demo data and checkpoints, aggregate real-data evidence, and tests. Raw historical exchange files are excluded because provider redistribution terms may apply.")
        p.save(pdf)

        p = Page(7, "Team and sources", "Responsibilities and references", "Project workstreams")
        table(p, ["Team member", "Student ID", "Workstream"], team, [.10, .43, .64])
        p.para("These are assigned workstreams. The code package and report were prepared with AI assistance. The initial public commit does not establish individual contribution histories.")
        p.heading("References")
        p.para("Tardis.dev, downloadable CSV API and Coinbase historical data.", url="https://docs.tardis.dev/downloadable-csv-files/api", color=BLUE)
        p.para("XGBoost documentation, tree boosting implementation.", url="https://xgboost.readthedocs.io/", color=BLUE)
        p.para("PyTorch documentation, neural network components.", url="https://pytorch.org/docs/", color=BLUE)
        p.para("Project evidence: evidence/dataset-summary.json, evidence/walk-forward-1s.json and evidence/fixed-model-summary.json in the public repository.")
        p.para("Course brief: IUT Artificial Intelligence [202602-SOC4040], Team Project Guidelines, Fall 2026.")
        p.save(pdf)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--team-number", required=True, help="Course team number")
    parser.add_argument("--team", type=Path, required=True, help="Private JSON list of [name, student ID, workstream] rows")
    parser.add_argument("--output", type=Path, default=Path("HFT_Project_Report.pdf"))
    args = parser.parse_args()
    build(args.output, args.repo, json.loads(args.team.read_text()), args.team_number)
