"""Small layout kit on top of python-pptx used by build_deck.py.

Why a kit: every slide of the deck is generated from the result JSON files, so no number is ever typed
by hand. The kit keeps the visual system (grid, colours, type scale) in one place.
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

# Palette shared with the figures (readmit_ab.analysis.style).
INK = RGBColor(0x1F, 0x29, 0x33)
MUTED = RGBColor(0x5F, 0x6B, 0x7A)
FAINT = RGBColor(0xE4, 0xE7, 0xEB)
PAPER = RGBColor(0xFF, 0xFF, 0xFF)
WASH = RGBColor(0xF4, 0xF6, 0xF8)
A_COL = RGBColor(0x5B, 0x6C, 0x7D)
B_COL = RGBColor(0x0F, 0x8B, 0x8D)
ACCENT = RGBColor(0xE3, 0xA0, 0x08)
BAD = RGBColor(0xC0, 0x39, 0x2B)
B_WASH = RGBColor(0xE3, 0xF3, 0xF3)
ACCENT_WASH = RGBColor(0xFD, 0xF3, 0xD9)
BAD_WASH = RGBColor(0xFB, 0xE9, 0xE7)

FONT = "Segoe UI"
FONT_BOLD = "Segoe UI Semibold"
MONO = "Consolas"

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)
MARGIN = Inches(0.6)
CONTENT_TOP = Inches(1.55)
CONTENT_W = SLIDE_W - 2 * MARGIN
CONTENT_BOTTOM = Inches(6.85)


class Deck:
    """A presentation with a fixed 16:9 canvas, numbered footers and speaker notes on every slide."""

    def __init__(self, footer: str) -> None:
        self.prs = Presentation()
        self.prs.slide_width = SLIDE_W
        self.prs.slide_height = SLIDE_H
        self.footer = footer
        self._blank = self.prs.slide_layouts[6]

    # ---- slide scaffolding -------------------------------------------------------------------
    def slide(self, title: str, notes: str, kicker: str | None = None, title_size: int = 24):
        """Add a content slide. `title` is an action title: it states the finding, not the topic."""
        s = self.prs.slides.add_slide(self._blank)
        bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.18), SLIDE_H)
        _fill(bar, B_COL)
        if kicker:
            self.text(
                s,
                kicker.upper(),
                MARGIN,
                Inches(0.38),
                CONTENT_W,
                Inches(0.3),
                size=11,
                color=B_COL,
                bold=True,
                spacing=1.5,
            )
        self.text(
            s,
            title,
            MARGIN,
            Inches(0.62),
            CONTENT_W,
            Inches(0.85),
            size=title_size,
            color=INK,
            bold=True,
            anchor=MSO_ANCHOR.TOP,
        )
        n = len(self.prs.slides)
        self.text(s, self.footer, MARGIN, Inches(7.02), Inches(9), Inches(0.3), size=9, color=MUTED)
        self.text(
            s,
            str(n),
            SLIDE_W - MARGIN - Inches(1),
            Inches(7.02),
            Inches(1),
            Inches(0.3),
            size=9,
            color=MUTED,
            align=PP_ALIGN.RIGHT,
        )
        self.notes(s, notes)
        return s

    def blank(self, notes: str):
        s = self.prs.slides.add_slide(self._blank)
        self.notes(s, notes)
        return s

    @staticmethod
    def notes(slide, text: str) -> None:
        slide.notes_slide.notes_text_frame.text = text.strip()

    # ---- primitives --------------------------------------------------------------------------
    @staticmethod
    def text(
        slide,
        text,
        x,
        y,
        w,
        h,
        *,
        size=14,
        color=INK,
        bold=False,
        align=PP_ALIGN.LEFT,
        anchor=MSO_ANCHOR.TOP,
        font=None,
        italic=False,
        spacing=None,
        line_spacing=None,
    ):
        """Add a text box. `text` may be a string or a list of runs/paragraphs (see _write)."""
        tb = slide.shapes.add_textbox(x, y, w, h)
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = anchor
        _write(
            tf,
            text,
            size=size,
            color=color,
            bold=bold,
            align=align,
            font=font,
            italic=italic,
            spacing=spacing,
            line_spacing=line_spacing,
        )
        return tb

    @staticmethod
    def box(slide, x, y, w, h, *, fill=WASH, line=None, radius=0.06, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
        b = slide.shapes.add_shape(shape, x, y, w, h)
        _fill(b, fill)
        if line is None:
            b.line.fill.background()
        else:
            b.line.color.rgb = line
            b.line.width = Pt(1)
        if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
            b.adjustments[0] = radius
        b.shadow.inherit = False
        return b

    def card(
        self,
        slide,
        x,
        y,
        w,
        h,
        heading,
        body,
        *,
        fill=WASH,
        heading_color=INK,
        body_size=13,
        heading_size=14,
        accent=None,
    ):
        """A tinted card with a heading and body text; optional coloured left edge."""
        self.box(slide, x, y, w, h, fill=fill)
        pad = Inches(0.2)
        if accent is not None:
            edge = slide.shapes.add_shape(
                MSO_SHAPE.RECTANGLE, x, y + Inches(0.08), Inches(0.07), h - Inches(0.16)
            )
            _fill(edge, accent)
        self.text(
            slide,
            heading,
            x + pad,
            y + Inches(0.14),
            w - 2 * pad,
            Inches(0.35),
            size=heading_size,
            color=heading_color,
            bold=True,
        )
        self.text(
            slide,
            body,
            x + pad,
            y + Inches(0.52),
            w - 2 * pad,
            h - Inches(0.62),
            size=body_size,
            color=INK,
            line_spacing=1.08,
        )

    def stat(self, slide, x, y, w, value, label, *, color=B_COL, value_size=34, sub=None):
        """A big number with a caption underneath."""
        self.text(slide, value, x, y, w, Inches(0.7), size=value_size, color=color, bold=True)
        self.text(slide, label, x, y + Inches(0.72), w, Inches(0.5), size=12, color=MUTED)
        if sub:
            self.text(slide, sub, x, y + Inches(1.18), w, Inches(0.4), size=11, color=INK)

    @staticmethod
    def image(slide, path: str | Path, x, y, w=None, h=None):
        """Place a picture, keeping aspect ratio (give w or h, or both for a bounding box)."""
        path = str(path)
        if w is not None and h is not None:
            from PIL import Image

            with Image.open(path) as im:
                iw, ih = im.size
            box_ratio = w / h
            img_ratio = iw / ih
            if img_ratio >= box_ratio:
                pic = slide.shapes.add_picture(path, x, y, width=w)
                pic.top = int(y + (h - pic.height) / 2)
            else:
                pic = slide.shapes.add_picture(path, x, y, height=h)
                pic.left = int(x + (w - pic.width) / 2)
            return pic
        return slide.shapes.add_picture(path, x, y, width=w, height=h)

    @staticmethod
    def line(slide, x1, y1, x2, y2, *, color=FAINT, width=1.0):
        ln = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, x1, y1, x2, y2)
        ln.line.color.rgb = color
        ln.line.width = Pt(width)
        return ln

    @staticmethod
    def arrow(slide, x1, y1, x2, y2, *, color=MUTED, width=1.5):
        ln = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, x1, y1, x2, y2)
        ln.line.color.rgb = color
        ln.line.width = Pt(width)
        # python-pptx has no API for arrow heads: set the tail end marker in the XML.
        from pptx.oxml.ns import qn

        ln_el = ln.line._get_or_add_ln()
        tail = ln_el.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"})
        ln_el.append(tail)
        return ln

    def node(self, slide, x, y, w, h, title, sub=None, *, fill=WASH, color=INK, line=None, title_size=13):
        """A labelled box for architecture diagrams."""
        self.box(slide, x, y, w, h, fill=fill, line=line)
        if sub:
            self.text(
                slide,
                title,
                x,
                y + Inches(0.1),
                w,
                Inches(0.3),
                size=title_size,
                color=color,
                bold=True,
                align=PP_ALIGN.CENTER,
            )
            self.text(
                slide,
                sub,
                x + Inches(0.08),
                y + Inches(0.42),
                w - Inches(0.16),
                h - Inches(0.46),
                size=10,
                color=MUTED if color == INK else color,
                align=PP_ALIGN.CENTER,
            )
        else:
            self.text(
                slide,
                title,
                x,
                y,
                w,
                h,
                size=title_size,
                color=color,
                bold=True,
                align=PP_ALIGN.CENTER,
                anchor=MSO_ANCHOR.MIDDLE,
            )

    def table(
        self,
        slide,
        x,
        y,
        w,
        rows,
        col_widths,
        *,
        header=True,
        size=12,
        row_h=0.36,
        zebra=True,
        align=None,
        bold_first_col=False,
        highlight_rows=(),
    ):
        """A light table drawn from text boxes (native pptx tables fight the theme)."""
        total = sum(col_widths)
        xs = [x]
        for cw in col_widths[:-1]:
            xs.append(xs[-1] + int(w * cw / total))
        widths = [int(w * cw / total) for cw in col_widths]
        rh = Inches(row_h)
        for r, row in enumerate(rows):
            top = y + r * rh
            is_head = header and r == 0
            if is_head:
                self.box(slide, x, top, w, rh, fill=INK, shape=MSO_SHAPE.RECTANGLE)
            elif r in highlight_rows:
                self.box(slide, x, top, w, rh, fill=B_WASH, shape=MSO_SHAPE.RECTANGLE)
            elif zebra and r % 2 == 0:
                self.box(slide, x, top, w, rh, fill=WASH, shape=MSO_SHAPE.RECTANGLE)
            for c, cell in enumerate(row):
                a = align[c] if align else PP_ALIGN.LEFT
                # A cell may be (text, {"color": .., "bold": ..}) to style one cell.
                opts = {}
                if isinstance(cell, tuple):
                    cell, opts = cell
                self.text(
                    slide,
                    str(cell),
                    xs[c] + Inches(0.1),
                    top,
                    widths[c] - Inches(0.2),
                    rh,
                    size=size,
                    color=PAPER if is_head else opts.get("color", INK),
                    bold=is_head
                    or opts.get("bold", False)
                    or (bold_first_col and c == 0)
                    or (r in highlight_rows),
                    align=a,
                    anchor=MSO_ANCHOR.MIDDLE,
                )
        return y + len(rows) * rh

    def chip(self, slide, x, y, w, h, label, *, fill=B_COL, color=PAPER, size=13):
        """A small pill with a centred label (status, alias, verdict)."""
        self.box(slide, x, y, w, h, fill=fill, radius=0.5)
        self.text(
            slide,
            label,
            x,
            y,
            w,
            h,
            size=size,
            color=color,
            bold=True,
            align=PP_ALIGN.CENTER,
            anchor=MSO_ANCHOR.MIDDLE,
        )

    def code(self, slide, x, y, w, h, lines, *, size=12):
        """A dark block of monospaced text (commands)."""
        self.box(slide, x, y, w, h, fill=INK, radius=0.04)
        self.text(
            slide,
            lines,
            x + Inches(0.18),
            y,
            w - Inches(0.36),
            h,
            size=size,
            color=PAPER,
            font=MONO,
            anchor=MSO_ANCHOR.MIDDLE,
            line_spacing=1.15,
        )

    def caption(self, slide, text, x, y, w, *, color=MUTED, size=11, h=None):
        """Small source / reading note under a figure."""
        h = Inches(0.5) if h is None else h
        return self.text(slide, text, x, y, w, h, size=size, color=color, line_spacing=1.05)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.prs.save(str(path))


# ---- helpers ---------------------------------------------------------------------------------
def _fill(shape, color: RGBColor) -> None:
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()


def _write(tf, text, *, size, color, bold, align, font, italic, spacing, line_spacing) -> None:
    """Write text into a frame.

    `text` is a string (one paragraph per line) or a list of paragraphs, where a paragraph is a string or
    a list of runs, and a run is a string or a tuple (string, {"bold": .., "color": .., "size": .., "font": ..}).
    A paragraph string starting with "- " becomes a bullet.
    """
    paragraphs = text.split("\n") if isinstance(text, str) else text
    first = True
    for para in paragraphs:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.alignment = align
        if line_spacing:
            p.line_spacing = line_spacing
        runs = [para] if isinstance(para, (str, tuple)) else para
        bullet = False
        if runs and isinstance(runs[0], str) and runs[0].startswith("- "):
            runs = [runs[0][2:], *runs[1:]]
            bullet = True
        if bullet:
            lead = p.add_run()
            lead.text = "•  "
            _style(lead, size=size, color=B_COL, bold=True, font=font, italic=False, spacing=None)
            p.space_before = Pt(4)
        for run in runs:
            r = p.add_run()
            opts = {}
            if isinstance(run, tuple):
                run, opts = run
            r.text = run
            _style(
                r,
                size=opts.get("size", size),
                color=opts.get("color", color),
                bold=opts.get("bold", bold),
                font=opts.get("font", font),
                italic=opts.get("italic", italic),
                spacing=spacing,
            )


def _style(run, *, size, color, bold, font, italic, spacing) -> None:
    f = run.font
    f.size = Pt(size)
    f.color.rgb = color
    f.bold = False
    f.italic = italic
    f.name = font or (FONT_BOLD if bold else FONT)
    if spacing is not None:
        rpr = run._r.get_or_add_rPr()
        rpr.set("spc", str(int(spacing * 100)))


__all__ = [
    "ACCENT",
    "ACCENT_WASH",
    "A_COL",
    "BAD",
    "BAD_WASH",
    "B_COL",
    "B_WASH",
    "CONTENT_BOTTOM",
    "CONTENT_TOP",
    "CONTENT_W",
    "FAINT",
    "FONT",
    "FONT_BOLD",
    "INK",
    "MARGIN",
    "MONO",
    "MSO_ANCHOR",
    "MSO_SHAPE",
    "MUTED",
    "PAPER",
    "PP_ALIGN",
    "SLIDE_H",
    "SLIDE_W",
    "WASH",
    "Deck",
    "Emu",
    "Inches",
    "Pt",
]
