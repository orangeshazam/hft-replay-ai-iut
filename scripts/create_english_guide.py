"""Create the three-page, beginner-friendly English dashboard guide."""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/pdf/HFT Replay - English presentation guide.pdf"
OUT.parent.mkdir(parents=True, exist_ok=True)
pdfmetrics.registerFont(TTFont("Arial", "/System/Library/Fonts/Supplemental/Arial.ttf"))
pdfmetrics.registerFont(TTFont("Arial-Bold", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"))
W, H = A4
NAVY = colors.HexColor("#0B1726")
INK = colors.HexColor("#15283B")
MUTED = colors.HexColor("#52677B")
TEAL = colors.HexColor("#148C84")
PALE = colors.HexColor("#E8F4F2")
LINE = colors.HexColor("#D9E4EA")
CYAN = colors.HexColor("#168DC2")
AMBER = colors.HexColor("#D68A20")
GREY = colors.HexColor("#71879B")
WHITE = colors.white

styles = {
    "body": ParagraphStyle("body", fontName="Arial", fontSize=10.2, leading=15.3, textColor=INK),
    "small": ParagraphStyle("small", fontName="Arial", fontSize=9.2, leading=13.5, textColor=MUTED),
    "card": ParagraphStyle("card", fontName="Arial", fontSize=9.5, leading=14.1, textColor=INK),
    "white": ParagraphStyle("white", fontName="Arial", fontSize=10.1, leading=15, textColor=WHITE),
    "quote": ParagraphStyle("quote", fontName="Arial", fontSize=10.1, leading=15.8, textColor=INK),
}

c = canvas.Canvas(str(OUT), pagesize=A4)
c.setTitle("HFT Replay - English presentation guide")
c.setAuthor("HFT Replay project")


def text(x, top, width, html, style="body"):
    para = Paragraph(html, styles[style])
    _, height = para.wrap(width, 800)
    para.drawOn(c, x, top - height)
    return top - height


def label(x, y, value, color=TEAL):
    c.setFillColor(color)
    c.setFont("Arial-Bold", 8.6)
    c.drawString(x, y, value.upper())


def title(x, y, value, size=25):
    c.setFillColor(NAVY)
    c.setFont("Arial-Bold", size)
    c.drawString(x, y, value)


def base(page, chapter):
    c.setFillColor(colors.HexColor("#FBFDFE"))
    c.rect(0, 0, W, H, stroke=0, fill=1)
    c.setFillColor(NAVY)
    c.rect(0, H-46, W, 46, stroke=0, fill=1)
    c.setFillColor(colors.HexColor("#61D7C8"))
    c.setFont("Arial-Bold", 10)
    c.drawString(44, H-30, "HFT REPLAY")
    c.setFillColor(colors.HexColor("#B9CBD9"))
    c.setFont("Arial", 8.5)
    c.drawRightString(W-44, H-30, chapter.upper())
    c.setStrokeColor(LINE)
    c.line(44, 43, W-44, 43)
    c.setFillColor(MUTED)
    c.setFont("Arial", 8.2)
    c.drawString(44, 28, "BTC-USD historical market replay  |  English demo guide")
    c.drawRightString(W-44, 28, f"{page} / 3")


def card(x, y, w, h, heading, body, fill=WHITE):
    c.setFillColor(fill)
    c.setStrokeColor(LINE)
    c.roundRect(x, y, w, h, 10, stroke=1, fill=1)
    label(x+14, y+h-22, heading)
    text(x+14, y+h-34, w-28, body, "card")


# Page 1
base(1, "The idea")
label(44, 764, "Start here")
title(44, 728, "What is HFT Replay?")
text(44, 707, 507,
     "A tool for studying whether order-book activity and recent trades help predict the <b>next 1, 3, or 5 seconds</b> of Bitcoin's price direction. It shows a saved model's forecast next to what actually happened in historical exchange data.")
c.setFillColor(NAVY)
c.roundRect(44, 567, 507, 73, 12, stroke=0, fill=1)
label(62, 618, "The one-sentence explanation", colors.HexColor("#70DCCF"))
text(62, 606, 470,
     "“We replay real BTC-USD order-book data, ask a trained model whether the mid-price will go down, stay flat, or go up, and compare its answer with the recorded outcome.”", "white")
label(44, 537, "The four things happening in sequence")
card(44, 430, 118, 91, "1 / RECORD",
     "Exchange quotes and trades are stored with timestamps.")
card(171, 430, 118, 91, "2 / MEASURE",
     "We calculate spread, price movement, book imbalance, and trade flow.")
card(298, 430, 118, 91, "3 / PREDICT",
     "The model returns three direction probabilities.")
card(425, 430, 126, 91, "4 / CHECK",
     "We compare the forecast with the later real price.")
label(44, 399, "Three terms you should know")
card(44, 282, 244, 101, "Mid-price",
     "The midpoint between the highest bid and lowest ask. It is a market reference price, <b>not</b> a guaranteed trade fill.")
card(307, 282, 244, 101, "Order book",
     "A list of available buy and sell quotes. More volume on one side can indicate short-term pressure.")
card(44, 167, 244, 101, "Forecast horizon",
     "How far ahead we check the model: 1, 3, or 5 seconds after the decision.")
card(307, 167, 244, 101, "Flat class",
     "A tiny move inside the 0.1 basis-point noise band. It prevents every small tick from becoming Up or Down.")
label(44, 138, "Remember")
text(44, 125, 507,
     "The core model is a <b>direction classifier</b>. It does not directly output a future dollar price. The dashboard turns its predicted class into an <b>illustrative price projection</b> using the typical move of that class in the training period.", "small")
c.showPage()

# Page 2
base(2, "Reading the dashboard")
label(44, 764, "Live demo")
title(44, 728, "How to read the screen")
text(44, 707, 507,
     "Open <b>Market replay</b>. The first example is highlighted because its movement is easy to see. Change the horizon or click <b>Next observation</b> to browse other held-out moments, including errors.")
# chart card
c.setFillColor(NAVY)
c.roundRect(44, 363, 507, 300, 12, stroke=0, fill=1)
c.setFillColor(WHITE)
c.setFont("Arial-Bold", 11)
c.drawString(61, 638, "FORECAST VS. ACTUAL PRICE")
c.setFillColor(colors.HexColor("#B8CBD9"))
c.setFont("Arial", 8.8)
c.drawString(61, 620, "Schematic example - lines and numbers are illustrative")
x0, x1, x2 = 79, 325, 512
yb, yt = 418, 594
c.setStrokeColor(colors.HexColor("#355064"))
for yy in (437, 481, 525, 569):
    c.line(x0, yy, x2, yy)
c.setStrokeColor(colors.HexColor("#7D94A5"))
c.setDash(3, 3)
c.line(x1, yb, x1, yt)
c.setDash()
c.setStrokeColor(GREY)
c.setLineWidth(2.4)
p = c.beginPath()
p.moveTo(79, 501)
for x, y in [(115, 510),(151, 492),(188, 520),(226, 513),(265, 529),(295, 522),(325, 530)]:
    p.lineTo(x,y)
c.drawPath(p)
c.setStrokeColor(AMBER)
c.setLineWidth(3)
c.setDash(6, 4)
c.line(325, 530, 488, 564)
c.setDash()
c.setStrokeColor(CYAN)
c.setLineWidth(3)
p = c.beginPath()
p.moveTo(325,530)
for x, y in [(357,531),(391,525),(424,542),(454,536),(488,548)]:
    p.lineTo(x,y)
c.drawPath(p)
c.setStrokeColor(WHITE)
c.setDash(2, 3)
c.line(488,548,488,564)
c.setDash()
for xx, yy, col in ((488,564,AMBER),(488,548,CYAN)):
    c.setFillColor(col)
    c.circle(xx,yy,5,stroke=0,fill=1)
c.setFillColor(colors.HexColor("#C8DBE7"))
c.setFont("Arial", 8.2)
c.drawCentredString(325, 405, "Forecast made")
c.drawCentredString(488, 405, "Outcome")
c.setFont("Arial-Bold", 9.1)
for xx, name, col in ((62,"RECORDED HISTORY",GREY),(220,"MODEL PROJECTION",AMBER),(388,"ACTUAL PRICE",CYAN)):
    c.setFillColor(col)
    c.roundRect(xx,380,12,5,2,stroke=0,fill=1)
    c.setFillColor(WHITE)
    c.drawString(xx+18,378,name)
label(44, 335, "What each part of the interface means")
card(44, 223, 244, 96, "Forecast panel",
     "Shows the predicted class and probabilities for Down, Flat, and Up. “Direction matched” means the top class equaled the actual class.")
card(307, 223, 244, 96, "Endpoint cards",
     "Orange is the projected price; blue is the recorded price. The “Price gap” is their absolute difference at the horizon.")
card(44, 109, 244, 96, "Second chart",
     "Shows both prices as changes from the forecast point in USD. This makes the forecast error easy to compare.")
card(307, 109, 244, 96, "Market context",
     "Shows the best bid and ask, spread, and a collapsible view of the order book and recent executed trades.")
c.showPage()

# Page 3
base(3, "Results and presentation")
label(44, 764, "Evidence and Q&A")
title(44, 728, "What can we actually claim?")
text(44, 707, 507,
     "The current pilot uses <b>real archived Coinbase BTC-USD data</b> supplied through Tardis.dev: one hour from 1 June 2025, with 14,398 book snapshots and 10,411 trades. Training, validation, and test periods follow time order.")
for x, value, caption in ((44,"0.436","Selected softmax macro F1"),(216,"0.375","Last-move baseline"),(388,"712","3s test decisions")):
    c.setFillColor(NAVY)
    c.roundRect(x,566,163,77,10,stroke=0,fill=1)
    c.setFillColor(colors.HexColor("#76D8EA"))
    c.setFont("Arial-Bold", 22)
    c.drawString(x+14,605,value)
    c.setFillColor(colors.HexColor("#DAE8F0"))
    c.setFont("Arial", 8.5)
    c.drawString(x+14,582,caption)
label(44, 540, "How to describe the result")
text(44, 527, 507,
     "At the 3-second horizon, the selected model beats the simple rule that repeats the last movement by <b>0.061 macro F1</b> on this test period. Macro F1 averages quality across Down, Flat, and Up, so the frequent Flat class cannot dominate the score. The 5-second selected model does <b>not</b> beat its persistence baseline on the test period.", "body")
label(44, 453, "Important limits")
text(44, 440, 507,
     "This is a <b>one-hour, one-exchange pilot</b>. It does not fulfill the originally planned 48-72 hour team-collected recording. Model probabilities are not guaranteed to be calibrated. The orange price is a training-class median illustration, not a separately trained price regressor. Paper-trading results depend on fee, spread, slippage, and delay assumptions. No live orders are placed.", "body")
c.setFillColor(PALE)
c.roundRect(44, 247, 507, 124, 10, stroke=0, fill=1)
label(59, 350, "A 45-second explanation")
text(59, 338, 476,
     "“We study very short Bitcoin price movements. We replay real Coinbase order-book and trade data, calculate indicators from what was known at each moment, and let a trained model predict Down, Flat, or Up. In this chart, gray is earlier price history, orange is a price illustration derived from the model's predicted class, and blue is what the market actually did. For this 3-second example, the model correctly predicted Down. Across the full test period, its macro F1 was 0.436 versus 0.375 for a last-move baseline. This is useful research evidence, but one hour is too short to claim a reliable trading system.”", "quote")
label(44, 219, "Four questions you may be asked")
questions = [
    ("Why use the mid-price?", "It is a consistent reference from the best bid and ask; actual trades face spread and costs."),
    ("How do you avoid looking into the future?", "Features end at the forecast time; train, validation, and test are chronological; the projection uses training data only."),
    ("Why macro F1?", "It gives Down, Flat, and Up equal importance when Flat is common."),
    ("Does this make money?", "The dashboard does not prove it. Paper simulation is separate and sensitive to execution costs."),
]
y = 205
for q, a in questions:
    c.setFillColor(TEAL)
    c.setFont("Arial-Bold", 9.5)
    c.drawString(44, y, q)
    y = text(44, y-5, 507, a, "small") - 13
c.showPage()
c.save()
print(OUT)
