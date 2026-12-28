"""Draw a vector figure for the first page from completed paired runs."""
import csv, math
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor


def plot(data, filename='results_figure.pdf'):
    c = Canvas(str(filename), pagesize=(488, 155))
    c.setTitle('Root fidelity after Z errors on the critical Ising ring')
    ink = '#163041'
    gray = '#4A6377'
    grid = '#D8E2E6'
    teal = '#006C62'
    rust = '#BB4312'

    def line(a, b, d, e, col, lw=0.6):
        c.setStrokeColor(HexColor(col))
        c.setLineWidth(lw)
        c.line(a, b, d, e)

    def label(x, y, t, s=8.7, font='Helvetica', co=ink, align='left'):
        c.setFillColor(HexColor(co))
        c.setFont(font, s)
        {'left': c.drawString, 'right': c.drawRightString, 'center': c.drawCentredString}[align](x, y, t)

    def dot(x, y, r, color):
        c.setFillColor(HexColor(color))
        c.circle(x, y, r, fill=1, stroke=0)

    def mark(x, y):
        line(x - 5, y - 5, x + 5, y + 5, ink, 1.3)
        line(x - 5, y + 5, x + 5, y - 5, ink, 1.3)

    def interval(x1, x2, y):
        line(x1, y, x2, y, teal, 3.2)
        for x in [x1, x2]:
            line(x, y - 5, x, y + 5, teal, 1.5)
    interval(6, 28, 146)
    label(35, 143, 'Liu-Zou interval', 9.2, 'Helvetica-Bold')
    dot(140, 146, 3.35, rust)
    label(149, 143, 'Lee-Moon estimate at time limit', 9.2, 'Helvetica-Bold')
    mark(357, 146)
    label(367, 143, 'Exact diagonalization', 9.2, 'Helvetica-Bold')
    xf = lambda f: 58 + 412 * f / 0.7
    for i in range(8):
        x = xf(i / 10)
        line(x, 24, x, 132, grid)
        label(x, 11, f'{i / 10:.1f}', 8.5, 'Helvetica', gray, 'center')
    for k, s in enumerate(data):
        a, b, est = (float(s[t]) for t in ('F_L', 'F_U', 'LM_estimate'))
        y = 114 - 35 * k
        line(58, y, 470, y, grid, 0.55)
        label(1, y - 3, 'N = ' + str(int(s['N'])), 9.7, 'Helvetica-Bold')
        interval(xf(a), xf(b), y)
        dot(xf(est), y, 3.6, rust)
        if k == 0:
            mark(xf(float(s['exact_F'])), y)
        else:
            label(xf(est), y - 12, f'{est:.4f}', 8.3, 'Helvetica', rust, 'center')
            label(xf((a + b) / 2), y + 9, f'[{math.floor(a * 10000.0) / 10000.0:.4f}, {math.ceil(b * 10000.0) / 10000.0:.4f}]',
                8.3, 'Helvetica', teal, 'center')
    line(58, 24, 470, 24, gray, 0.7)
    c.showPage()
    c.save()
if __name__ == '__main__':
    with open('Ising_Z_matched.csv') as f:
        plot(list(csv.DictReader(f)))
