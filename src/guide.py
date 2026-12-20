from refs import *
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.lib.utils import simpleSplit
from matplotlib.font_manager import findfont, FontProperties

for k, w in [("D", "normal"), ("B", "bold")]:
    fm.registerFont(TTFont(k, findfont(FontProperties(family="DejaVu Sans", weight=w))))


def write(x, y, s, size=11, font="D", c="#294759"):
    f.setFont(font, size)
    f.setFillColor(c)
    f.drawString(x, y, s)
    assert x + fm.stringWidth(s, font, size) < 583, s


def header(title, label):
    write(40, 795, "YZM209    /    " + label, 10, "B", "#007973")
    write(40, 748, title, 21, "B", "#102B42")
    write(40, 28, "AeroFlow-CV     /     Deniz Yücel Uzunay", 9)
    write(529, 28, str(f.getPageNumber()).zfill(2), 9, "B")
    f.setStrokeColor("#c5d6da")
    f.line(40, 49, 556, 49)
    f.line(40, 724, 556, 724)


def render(kind):
    qa = kind == "sorular"
    blocks = Path("docs/" + kind + ".txt").read_text(encoding="utf8").strip().split("\n%\n")
    n = 0
    for b in blocks:
        title, *parts = b.splitlines()
        header(title, "SÖZLÜ SUNUM" if qa else "PROJE REHBERİ")
        for j, row in enumerate(parts):
            n += 1
            h, *paragraphs = row.split("|")
            y = 692 - 131 * j
            write(40, y, (f"{n:02d}   " if qa else "") + h, 12, "B", "#007973")
            y -= 21
            for m, p in enumerate(paragraphs):
                z = 10.7 if not qa or m else 11
                for s in simpleSplit(p, "D", z, 510):
                    write(40, y, s, z, "D", "#102b42" if m == 0 else "#506373")
                    y -= 15
                y -= 4
            assert y > 692 - 131 * (j + 1) - 2, h
        f.showPage()
    if qa:
        assert n == 40
    else:
        header("Kaynak belgeler", "BAĞLANTILAR")
        for j, (org, t, detail, url) in enumerate(sources):
            y = 690 - 68 * j
            write(40, y, f"[{j+1}] " + org, 10, "B", "#007973")
            for i, line in enumerate(simpleSplit(t, "D", 10, 510)):
                write(40, y - 15 * (i + 1), line, 10)
            write(40, y - 45, detail, 9)
            f.linkURL(url, (38, y - 50, 555, y + 12))
        write(40, 72, "Belgeyi açmak için ilgili kaynağa tıkla. Erişim 20.12.2026.", 9)
        f.showPage()


if __name__ == "__main__":
    for name, kinds in [
        ("Projeyi_Anlama_Rehberi", ["rehber"]),
        ("Hoca_Sorulari_ve_Cevaplari", ["sorular"]),
        ("AeroFlow_Savunma", ["rehber", "sorular"]),
    ]:
        f = Canvas(str(dirs[7] / (name + ".pdf")), pagesize=(595, 842))
        f.setTitle(name.replace("_", " "))
        f.setAuthor("Deniz Yücel Uzunay")
        for k in kinds:
            render(k)
        f.save()
