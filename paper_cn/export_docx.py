#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Export paper_cn/C1_1_manuscript_full.md to a publication-ready Chinese journal
submission Word document (paper_cn/C1_1_manuscript_submission.docx).

Formatting aligns with 《审计研究》 / domestic top-tier accounting & economics
journal double-blind submission conventions:
- A4 layout (portrait 210x297 mm; automatic landscape section for ultra-wide
  14-column correlation table so numbers never wrap awkwardly)
- Chinese fonts: 宋体 (body/tables/refs) & 黑体 (titles/headings/table titles)
- Latin & numeric font: Times New Roman; native Word OMML (Cambria Math) for
  numbered equations (1)-(7) and algebraic expressions
- Strict three-line academic tables (1.5pt top/bottom, 0.75pt header-bottom,
  no vertical borders, repeating header rows, keep-with-next on coef/t-stat pairs)
- High-resolution (300 DPI) embedded PNG figures with keep-with-caption
- Running blind-review header (suppressed on page 1) and continuous Arabic page numbers
- GB/T 7714-2015 references with tab-aligned hanging indentation

Zero third-party dependencies required (pure Python 3 standard library).
"""

from __future__ import annotations

import argparse
import re
import struct
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape as xml_escape

# ---------------------------------------------------------------------------
# OOXML Namespaces
# ---------------------------------------------------------------------------
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
WP_NS = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
PIC_NS = "http://schemas.openxmlformats.org/drawingml/2006/picture"
XML_NS = "http://www.w3.org/XML/1998/namespace"

ET.register_namespace("w", W_NS)
ET.register_namespace("m", M_NS)
ET.register_namespace("r", R_NS)
ET.register_namespace("wp", WP_NS)
ET.register_namespace("a", A_NS)
ET.register_namespace("pic", PIC_NS)


def w_tag(name: str) -> str:
    return f"{{{W_NS}}}{name}"


def m_tag(name: str) -> str:
    return f"{{{M_NS}}}{name}"


def r_tag(name: str) -> str:
    return f"{{{R_NS}}}{name}"


def wp_tag(name: str) -> str:
    return f"{{{WP_NS}}}{name}"


def a_tag(name: str) -> str:
    return f"{{{A_NS}}}{name}"


def pic_tag(name: str) -> str:
    return f"{{{PIC_NS}}}{name}"


def sub_el(parent: ET.Element, tag: str, attrs: Optional[Dict[str, str]] = None, text: Optional[str] = None) -> ET.Element:
    el = ET.SubElement(parent, tag, attrs or {})
    if text is not None:
        el.text = text
    return el


# ---------------------------------------------------------------------------
# Page geometry constants (twips: 1 cm = 566.929 twips; 1 pt = 20 twips)
# ---------------------------------------------------------------------------
A4_W = 11906  # 210 mm
A4_H = 16838  # 297 mm
MARGIN_TOP = 1417     # 2.50 cm
MARGIN_BOTTOM = 1417  # 2.50 cm
MARGIN_LEFT = 1247    # 2.20 cm (gives 16.6 cm text width in portrait)
MARGIN_RIGHT = 1247   # 2.20 cm
PORTRAIT_CONTENT_W = A4_W - MARGIN_LEFT - MARGIN_RIGHT  # 9412 twips (~16.6 cm)
LANDSCAPE_CONTENT_W = A4_H - MARGIN_LEFT - MARGIN_RIGHT  # 14344 twips (~25.3 cm)

CM_TO_EMU = 360000


def read_png_size(path: Path) -> Tuple[int, int]:
    """Read pixel (width, height) directly from PNG IHDR header."""
    with path.open("rb") as f:
        sig = f.read(8)
        if sig != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"Not a valid PNG file: {path}")
        _length = f.read(4)
        chunk_type = f.read(4)
        if chunk_type != b"IHDR":
            raise ValueError(f"Invalid PNG IHDR chunk: {path}")
        width, height = struct.unpack(">II", f.read(8))
    return width, height


# ---------------------------------------------------------------------------
# Native Word OMML (Office Math ML) Recursive LaTeX Parser
# ---------------------------------------------------------------------------
LATEX_SYMBOLS = {
    "\\mu": "μ",
    "\\lambda": "λ",
    "\\varepsilon": "ε",
    "\\epsilon": "ϵ",
    "\\theta": "θ",
    "\\gamma": "γ",
    "\\beta": "β",
    "\\sigma": "σ",
    "\\tau": "τ",
    "\\eta": "η",
    "\\rho": "ρ",
    "\\kappa": "κ",
    "\\to": "→",
    "\\le": "≤",
    "\\ge": "≥",
    "\\equiv": "≡",
    "\\times": "×",
    "\\langle": "⟨",
    "\\rangle": "⟩",
    "\\|": "‖",
    "\\{": "{",
    "\\}": "}",
    "\\_": "_",
    "\\,": "\u2009",
    "\\;": "\u2004",
    "\\!": "",
    "\\quad": "  ",
    "\\qquad": "    ",
}

ACCENT_CHARS = {
    "\\bar": "\u0304",
    "\\tilde": "\u0303",
    "\\hat": "\u0302",
}


class LatexTokenStream:
    TOKEN_RE = re.compile(
        r"""
        (?P<cmd>\\[a-zA-Z]+|\\[\\{},;!|_])
        |(?P<lbrace>\{)
        |(?P<rbrace>\})
        |(?P<subop>_)
        |(?P<supop>\^)
        |(?P<space>\s+)
        |(?P<other>.)
        """,
        re.VERBOSE,
    )

    def __init__(self, tex: str):
        self.tokens: List[Tuple[str, str]] = []
        for m in self.TOKEN_RE.finditer(tex):
            kind = m.lastgroup
            val = m.group(0)
            if kind == "space":
                continue
            self.tokens.append((kind, val))
        self.pos = 0

    def peek(self, offset: int = 0) -> Optional[Tuple[str, str]]:
        idx = self.pos + offset
        if 0 <= idx < len(self.tokens):
            return self.tokens[idx]
        return None

    def next(self) -> Optional[Tuple[str, str]]:
        if self.pos < len(self.tokens):
            tok = self.tokens[self.pos]
            self.pos += 1
            return tok
        return None


def make_omml_run(text: str, sty: str = "i", size_hp: int = 21) -> ET.Element:
    """Create an <m:r> element with Cambria Math font and matching Word bold/italic flags."""
    mr = ET.Element(m_tag("r"))
    mrpr = sub_el(mr, m_tag("rPr"))
    if sty == "p":
        sub_el(mrpr, m_tag("nor"))
    else:
        sub_el(mrpr, m_tag("sty"), {m_tag("val"): sty})
    wrpr = sub_el(mr, w_tag("rPr"))
    sub_el(
        wrpr,
        w_tag("rFonts"),
        {
            w_tag("ascii"): "Cambria Math",
            w_tag("hAnsi"): "Cambria Math",
            w_tag("cs"): "Cambria Math",
            w_tag("eastAsia"): "宋体",
        },
    )
    if sty in ("b", "bi"):
        sub_el(wrpr, w_tag("b"))
        sub_el(wrpr, w_tag("bCs"))
    if sty in ("i", "bi"):
        sub_el(wrpr, w_tag("i"))
        sub_el(wrpr, w_tag("iCs"))
    sub_el(wrpr, w_tag("sz"), {w_tag("val"): str(size_hp)})
    sub_el(wrpr, w_tag("szCs"), {w_tag("val"): str(size_hp)})
    sub_el(mr, m_tag("t"), {f"{{{XML_NS}}}space": "preserve"}, text)
    return mr


def _extract_raw_braced_text(stream: LatexTokenStream) -> str:
    """Extract literal text inside {...} (used by \\text{...})."""
    tok = stream.next()
    if tok is None or tok[0] != "lbrace":
        return tok[1] if tok else ""
    depth = 1
    parts: List[str] = []
    while depth > 0 and stream.peek() is not None:
        k, v = stream.next()
        if k == "lbrace":
            depth += 1
            parts.append(v)
        elif k == "rbrace":
            depth -= 1
            if depth > 0:
                parts.append(v)
        elif k == "cmd" and v in LATEX_SYMBOLS:
            parts.append(LATEX_SYMBOLS[v])
        else:
            parts.append(v)
    return "".join(parts).replace("--", "–")


def _parse_omml_group(
    stream: LatexTokenStream, style: str, size_hp: int, in_script: bool = False
) -> List[ET.Element]:
    tok = stream.peek()
    if tok is None:
        return []
    if tok[0] == "lbrace":
        stream.next()
        return _parse_omml_seq(stream, style, size_hp, stop_on_rbrace=True, in_script=in_script)
    node = _parse_omml_atom(stream, style, size_hp, in_script=in_script)
    return [node] if node is not None else []


def _parse_omml_atom(
    stream: LatexTokenStream, style: str, size_hp: int, in_script: bool = False
) -> Optional[ET.Element]:
    tok = stream.next()
    if tok is None:
        return None
    kind, val = tok

    if kind == "lbrace":
        nodes = _parse_omml_seq(stream, style, size_hp, stop_on_rbrace=True, in_script=in_script)
        if len(nodes) == 1:
            return nodes[0]
        box = ET.Element(m_tag("box"))
        e = sub_el(box, m_tag("e"))
        for n in nodes:
            e.append(n)
        return box

    if kind == "cmd":
        if val == "\\frac":
            num_nodes = _parse_omml_group(stream, style, size_hp, in_script=in_script)
            den_nodes = _parse_omml_group(stream, style, size_hp, in_script=in_script)
            f_el = ET.Element(m_tag("f"))
            fpr = sub_el(f_el, m_tag("fPr"))
            sub_el(fpr, m_tag("type"), {m_tag("val"): "bar"})
            num = sub_el(f_el, m_tag("num"))
            for n in num_nodes:
                num.append(n)
            den = sub_el(f_el, m_tag("den"))
            for n in den_nodes:
                den.append(n)
            return f_el

        if val == "\\sqrt":
            body = _parse_omml_group(stream, style, size_hp, in_script=in_script)
            rad = ET.Element(m_tag("rad"))
            rpr = sub_el(rad, m_tag("radPr"))
            sub_el(rpr, m_tag("degHide"), {m_tag("val"): "1"})
            sub_el(rad, m_tag("deg"))
            e = sub_el(rad, m_tag("e"))
            for n in body:
                e.append(n)
            return rad

        if val in ACCENT_CHARS:
            body = _parse_omml_group(stream, style, size_hp, in_script=in_script)
            acc = ET.Element(m_tag("acc"))
            apr = sub_el(acc, m_tag("accPr"))
            sub_el(apr, m_tag("chr"), {m_tag("val"): ACCENT_CHARS[val]})
            e = sub_el(acc, m_tag("e"))
            for n in body:
                e.append(n)
            return acc

        if val == "\\text":
            txt = _extract_raw_braced_text(stream)
            return make_omml_run(txt, sty="p", size_hp=size_hp)

        if val == "\\mathbf":
            nodes = _parse_omml_group(stream, "b", size_hp, in_script=in_script)
            if len(nodes) == 1:
                return nodes[0]
            box = ET.Element(m_tag("box"))
            e = sub_el(box, m_tag("e"))
            for n in nodes:
                e.append(n)
            return box

        if val == "\\boldsymbol":
            nodes = _parse_omml_group(stream, "bi", size_hp, in_script=in_script)
            if len(nodes) == 1:
                return nodes[0]
            box = ET.Element(m_tag("box"))
            e = sub_el(box, m_tag("e"))
            for n in nodes:
                e.append(n)
            return box

        if val == "\\max":
            # Check if followed immediately by subscript limit (\max_{...})
            if stream.peek() and stream.peek()[0] == "subop":
                stream.next()
                lim_nodes = _parse_omml_group(stream, style, size_hp, in_script=True)
                lim_low = ET.Element(m_tag("limLow"))
                e = sub_el(lim_low, m_tag("e"))
                e.append(make_omml_run("max", sty="p", size_hp=size_hp))
                lim = sub_el(lim_low, m_tag("lim"))
                for n in lim_nodes:
                    lim.append(n)
                return lim_low
            return make_omml_run("max", sty="p", size_hp=size_hp)

        if val == "\\sum":
            sub_nodes: List[ET.Element] = []
            sup_nodes: List[ET.Element] = []
            while stream.peek() and stream.peek()[0] in ("subop", "supop"):
                op = stream.next()[0]
                grp = _parse_omml_group(stream, style, size_hp, in_script=True)
                if op == "subop":
                    sub_nodes = grp
                else:
                    sup_nodes = grp
            nary = ET.Element(m_tag("nary"))
            npr = sub_el(nary, m_tag("naryPr"))
            sub_el(npr, m_tag("chr"), {m_tag("val"): "∑"})
            sub_el(npr, m_tag("limLoc"), {m_tag("val"): "undOvr"})
            if not sub_nodes:
                sub_el(npr, m_tag("subHide"), {m_tag("val"): "1"})
            if not sup_nodes:
                sub_el(npr, m_tag("supHide"), {m_tag("val"): "1"})
            s_el = sub_el(nary, m_tag("sub"))
            for n in sub_nodes:
                s_el.append(n)
            p_el = sub_el(nary, m_tag("sup"))
            for n in sup_nodes:
                p_el.append(n)
            e_el = sub_el(nary, m_tag("e"))
            # Consume next factor as nary operand
            nxt = _parse_omml_with_scripts(stream, style, size_hp, in_script=in_script)
            if nxt is not None:
                e_el.append(nxt)
            return nary

        if val == "\\left":
            beg_tok = stream.next()
            beg_chr = LATEX_SYMBOLS.get(beg_tok[1], beg_tok[1]) if beg_tok else "("
            inner = _parse_omml_seq(stream, style, size_hp, stop_on_right=True, in_script=in_script)
            end_tok = stream.next()
            end_chr = LATEX_SYMBOLS.get(end_tok[1], end_tok[1]) if end_tok else ")"
            d_el = ET.Element(m_tag("d"))
            dpr = sub_el(d_el, m_tag("dPr"))
            sub_el(dpr, m_tag("begChr"), {m_tag("val"): beg_chr})
            sub_el(dpr, m_tag("endChr"), {m_tag("val"): end_chr})
            e = sub_el(d_el, m_tag("e"))
            for n in inner:
                e.append(n)
            return d_el

        if val in LATEX_SYMBOLS:
            sym = LATEX_SYMBOLS[val]
            if not sym:
                return None
            if sym in "→≤≥≡":
                return make_omml_run(sym if in_script else f" {sym} ", sty="p", size_hp=size_hp)
            if sym in "×⟨⟩‖{}_" or sym.isspace():
                return make_omml_run(sym, sty="p", size_hp=size_hp)
            return make_omml_run(sym, sty=style, size_hp=size_hp)

        return make_omml_run(val.lstrip("\\"), sty="p", size_hp=size_hp)

    # Regular character
    if val in "+-=,()[]':/<>|0123456789.":
        if val == "-":
            prev_tok = stream.tokens[stream.pos - 2] if stream.pos >= 2 else None
            if in_script or prev_tok is None or prev_tok[1] in ("(", "{", "[", "=", ","):
                txt = "−"
            else:
                txt = " − "
        elif val in "+=<>":
            txt = val if in_script else f" {val} "
        elif val == ",":
            txt = "," if in_script else ", "
        else:
            txt = val
        return make_omml_run(txt, sty="p", size_hp=size_hp)
    return make_omml_run(val, sty=style, size_hp=size_hp)


def _parse_omml_with_scripts(
    stream: LatexTokenStream, style: str, size_hp: int, in_script: bool = False
) -> Optional[ET.Element]:
    base = _parse_omml_atom(stream, style, size_hp, in_script=in_script)
    if base is None:
        return None
    sub_nodes: Optional[List[ET.Element]] = None
    sup_nodes: Optional[List[ET.Element]] = None
    while stream.peek() and stream.peek()[0] in ("subop", "supop"):
        op = stream.next()[0]
        grp = _parse_omml_group(stream, "i", size_hp, in_script=True)
        if op == "subop":
            sub_nodes = grp
        else:
            sup_nodes = grp
    if sub_nodes is not None and sup_nodes is not None:
        el = ET.Element(m_tag("sSubSup"))
        sub_el(el, m_tag("e")).append(base)
        s = sub_el(el, m_tag("sub"))
        for n in sub_nodes:
            s.append(n)
        p = sub_el(el, m_tag("sup"))
        for n in sup_nodes:
            p.append(n)
        return el
    if sub_nodes is not None:
        el = ET.Element(m_tag("sSub"))
        sub_el(el, m_tag("e")).append(base)
        s = sub_el(el, m_tag("sub"))
        for n in sub_nodes:
            s.append(n)
        return el
    if sup_nodes is not None:
        el = ET.Element(m_tag("sSup"))
        sub_el(el, m_tag("e")).append(base)
        p = sub_el(el, m_tag("sup"))
        for n in sup_nodes:
            p.append(n)
        return el
    return base


def _parse_omml_seq(
    stream: LatexTokenStream,
    style: str,
    size_hp: int,
    stop_on_rbrace: bool = False,
    stop_on_right: bool = False,
    in_script: bool = False,
) -> List[ET.Element]:
    nodes: List[ET.Element] = []
    while stream.peek() is not None:
        k, v = stream.peek()
        if stop_on_rbrace and k == "rbrace":
            stream.next()
            break
        if stop_on_right and k == "cmd" and v == "\\right":
            stream.next()
            break
        node = _parse_omml_with_scripts(stream, style, size_hp, in_script=in_script)
        if node is not None:
            nodes.append(node)
    return nodes


def latex_to_omath(tex: str, size_hp: int = 21) -> ET.Element:
    """Compile a LaTeX math string into a native Word <m:oMath> element."""
    stream = LatexTokenStream(tex.strip())
    omath = ET.Element(m_tag("oMath"))
    for node in _parse_omml_seq(stream, "i", size_hp):
        omath.append(node)
    return omath


# ---------------------------------------------------------------------------
# Word Run & Paragraph Helpers
# ---------------------------------------------------------------------------
def add_run(
    p: ET.Element,
    text: str,
    east_asia: str = "宋体",
    ascii_font: str = "Times New Roman",
    size_hp: int = 21,
    bold: bool = False,
    italic: bool = False,
    vert_align: Optional[str] = None,
    color: Optional[str] = None,
) -> ET.Element:
    r = sub_el(p, w_tag("r"))
    rpr = sub_el(r, w_tag("rPr"))
    sub_el(
        rpr,
        w_tag("rFonts"),
        {
            w_tag("ascii"): ascii_font,
            w_tag("hAnsi"): ascii_font,
            w_tag("eastAsia"): east_asia,
            w_tag("cs"): ascii_font,
        },
    )
    if bold:
        sub_el(rpr, w_tag("b"))
        sub_el(rpr, w_tag("bCs"))
    if italic:
        sub_el(rpr, w_tag("i"))
        sub_el(rpr, w_tag("iCs"))
    if color:
        sub_el(rpr, w_tag("color"), {w_tag("val"): color})
    sub_el(rpr, w_tag("sz"), {w_tag("val"): str(size_hp)})
    sub_el(rpr, w_tag("szCs"), {w_tag("val"): str(size_hp)})
    if vert_align:
        sub_el(rpr, w_tag("vertAlign"), {w_tag("val"): vert_align})
    sub_el(r, w_tag("t"), {f"{{{XML_NS}}}space": "preserve"}, text)
    return r


def _is_complex_math(expr: str) -> bool:
    """Decide whether an inline $...$ expression should use native OMML vs. crisp Times New Roman runs."""
    complex_markers = ("\\frac", "\\sqrt", "\\mathbf", "\\boldsymbol", "\\tilde", "\\bar", "\\langle", "\\|", "\\{", "\\sum", "\\max", "\\text")
    return any(m in expr for m in complex_markers)


def append_simple_inline_math(
    p: ET.Element,
    expr: str,
    east_asia: str = "宋体",
    size_hp: int = 21,
    bold: bool = False,
) -> None:
    """Render simple statistical inline math (t=3.32, p<0.01, N=29,941, r_P=0.011**, \\tau, \\kappa) cleanly."""
    expr = expr.strip()
    # Replace simple LaTeX commands with Unicode
    for k, v in (
        ("\\to", "→"),
        ("\\ge", "≥"),
        ("\\le", "≤"),
        ("\\tau", "τ"),
        ("\\eta", "η"),
        ("\\kappa", "κ"),
        ("\\rho", "ρ"),
        ("\\mu", "μ"),
        ("\\sigma", "σ"),
        ("\\times", "×"),
    ):
        expr = expr.replace(k, v)

    # Tokenize into: sub _{...}/_x, sup ^{...}/^x, letters (italicized), or numbers/operators
    tok_re = re.compile(
        r"_(?:\{([^}]+)\}|([A-Za-z0-9,]+))"
        r"|\^(?:\{([^}]+)\}|([A-Za-z0-9*+\-()]+))"
        r"|([A-Za-zτηκρμσ]+)"
        r"|([^A-Za-z_^τηκρμσ]+)"
    )
    for m in tok_re.finditer(expr):
        if m.group(1) or m.group(2):
            sub_txt = m.group(1) or m.group(2)
            add_run(p, sub_txt, east_asia=east_asia, size_hp=size_hp, bold=bold, italic=sub_txt.isalpha(), vert_align="subscript")
        elif m.group(3) or m.group(4):
            sup_txt = m.group(3) or m.group(4)
            add_run(p, sup_txt, east_asia=east_asia, size_hp=size_hp, bold=bold, italic=False, vert_align="superscript")
        elif m.group(5):
            letters = m.group(5)
            # Single-letter statistical variables (t, p, z, N, F, J, Z, r, b, a, c, i, l, m, n, w, Greek) italicized
            add_run(p, letters, east_asia=east_asia, size_hp=size_hp, bold=bold, italic=True)
        elif m.group(6):
            add_run(p, m.group(6), east_asia=east_asia, size_hp=size_hp, bold=bold, italic=False)


# Priority-ordered inline Markdown tokenizer:
# 1. Inline math $...$
# 2. Numeric value with significance asterisks (e.g. -0.0104***, 0.0086***, +0.0059*)
# 3. Inline code `...` (rendered cleanly in Times New Roman without literal backticks)
# 4. Bold **...** (strictly avoiding significance stars!)
# 5. Standalone literal text
INLINE_TOKEN_RE = re.compile(
    r"(?P<math>\$(?!\$)(?P<math_body>[^$\n]+?)\$)"
    r"|(?P<numstar>(?:[+\-−]?\d+(?:,\d{3})*(?:\.\d+)?)(?P<stars>\*{1,3})(?!\*))"
    r"|(?P<code>`(?P<code_body>[^`\n]+?)`)"
    r"|(?P<bold>(?<![\d*])\*\*(?![*\s])(?P<bold_body>[^*\n]+?)(?<![*\s])\*\*(?!\*))",
)


def append_rich_text(
    p: ET.Element,
    text: str,
    east_asia: str = "宋体",
    ascii_font: str = "Times New Roman",
    size_hp: int = 21,
    bold: bool = False,
    italic: bool = False,
    color: Optional[str] = None,
    superscript_stars: bool = True,
) -> None:
    """Parse Markdown inline markup + LaTeX math into clean Word XML runs & OMML."""
    pos = 0
    for m in INLINE_TOKEN_RE.finditer(text):
        if m.start() > pos:
            add_run(p, text[pos : m.start()], east_asia=east_asia, ascii_font=ascii_font, size_hp=size_hp, bold=bold, italic=italic, color=color)

        kind = m.lastgroup
        if kind == "math":
            expr = m.group("math_body")
            if _is_complex_math(expr):
                p.append(latex_to_omath(expr, size_hp=size_hp))
            else:
                append_simple_inline_math(p, expr, east_asia=east_asia, size_hp=size_hp, bold=bold)
        elif kind == "numstar":
            full = m.group("numstar")
            stars = m.group("stars")
            num_part = full[: -len(stars)]
            add_run(p, num_part, east_asia=east_asia, ascii_font=ascii_font, size_hp=size_hp, bold=bold, italic=italic, color=color)
            add_run(
                p,
                stars,
                east_asia=east_asia,
                ascii_font=ascii_font,
                size_hp=size_hp,
                bold=bold,
                italic=False,
                vert_align="superscript" if superscript_stars else None,
                color=color,
            )
        elif kind == "code":
            code_txt = m.group("code_body")
            add_run(p, code_txt, east_asia=east_asia, ascii_font=ascii_font, size_hp=size_hp, bold=bold, italic=italic, color=color)
        elif kind == "bold":
            inner = m.group("bold_body")
            # Recurse inside bold span so nested code/math also works
            append_rich_text(
                p,
                inner,
                east_asia=east_asia,
                ascii_font=ascii_font,
                size_hp=size_hp,
                bold=True,
                italic=italic,
                color=color,
                superscript_stars=superscript_stars,
            )
        pos = m.end()

    if pos < len(text):
        add_run(p, text[pos:], east_asia=east_asia, ascii_font=ascii_font, size_hp=size_hp, bold=bold, italic=italic, color=color)


def make_paragraph(
    align: str = "both",
    before: int = 0,
    after: int = 0,
    line: int = 360,
    line_rule: str = "auto",
    first_line_chars: int = 0,
    first_line_twips: int = 0,
    left_twips: int = 0,
    hanging_twips: int = 0,
    keep_next: bool = False,
    keep_lines: bool = False,
    outline_lvl: Optional[int] = None,
    tab_stop_twips: Optional[int] = None,
) -> ET.Element:
    p = ET.Element(w_tag("p"))
    ppr = sub_el(p, w_tag("pPr"))
    if keep_next:
        sub_el(ppr, w_tag("keepNext"))
    if keep_lines:
        sub_el(ppr, w_tag("keepLines"))
    if tab_stop_twips is not None:
        tabs = sub_el(ppr, w_tag("tabs"))
        sub_el(tabs, w_tag("tab"), {w_tag("val"): "left", w_tag("pos"): str(tab_stop_twips)})
    sub_el(
        ppr,
        w_tag("spacing"),
        {
            w_tag("before"): str(before),
            w_tag("after"): str(after),
            w_tag("line"): str(line),
            w_tag("lineRule"): line_rule,
        },
    )
    ind_attrs: Dict[str, str] = {}
    if left_twips:
        ind_attrs[w_tag("left")] = str(left_twips)
    if hanging_twips:
        ind_attrs[w_tag("hanging")] = str(hanging_twips)
    if first_line_chars:
        ind_attrs[w_tag("firstLineChars")] = str(first_line_chars)
    if first_line_twips:
        ind_attrs[w_tag("firstLine")] = str(first_line_twips)
    if ind_attrs:
        sub_el(ppr, w_tag("ind"), ind_attrs)
    sub_el(ppr, w_tag("jc"), {w_tag("val"): align})
    if outline_lvl is not None:
        sub_el(ppr, w_tag("outlineLvl"), {w_tag("val"): str(outline_lvl)})
    return p


# ---------------------------------------------------------------------------
# Display Equation Block (Borderless 3-Column Table: Centered OMML + Right Tag)
# ---------------------------------------------------------------------------
def build_display_equation(tex_line: str) -> ET.Element:
    body = tex_line.strip()
    if body.startswith("$$") and body.endswith("$$"):
        body = body[2:-2].strip()
    tag_num = ""
    m_tag_re = re.search(r"\\tag\{([^}]+)\}\s*$", body)
    if m_tag_re:
        tag_num = f"({m_tag_re.group(1)})"
        body = body[: m_tag_re.start()].strip()

    tbl = ET.Element(w_tag("tbl"))
    tblpr = sub_el(tbl, w_tag("tblPr"))
    sub_el(tblpr, w_tag("tblW"), {w_tag("w"): str(PORTRAIT_CONTENT_W), w_tag("type"): "dxa"})
    sub_el(tblpr, w_tag("jc"), {w_tag("val"): "center"})
    borders = sub_el(tblpr, w_tag("tblBorders"))
    for b in ("top", "left", "bottom", "right", "insideH", "insideV"):
        sub_el(borders, w_tag(b), {w_tag("val"): "none", w_tag("sz"): "0", w_tag("space"): "0", w_tag("color"): "auto"})
    # ECMA-376 CT_TblPrBase order: tblLayout MUST precede tblCellMar
    sub_el(tblpr, w_tag("tblLayout"), {w_tag("type"): "fixed"})
    eq_mar = sub_el(tblpr, w_tag("tblCellMar"))
    for side in ("top", "bottom", "left", "right"):
        sub_el(eq_mar, w_tag(side), {w_tag("w"): "0", w_tag("type"): "dxa"})

    w_left = 120
    w_right = 560
    w_mid = PORTRAIT_CONTENT_W - w_left - w_right
    grid = sub_el(tbl, w_tag("tblGrid"))
    for wv in (w_left, w_mid, w_right):
        sub_el(grid, w_tag("gridCol"), {w_tag("w"): str(wv)})

    tr = sub_el(tbl, w_tag("tr"))
    trpr = sub_el(tr, w_tag("trPr"))
    sub_el(trpr, w_tag("cantSplit"))

    # Left spacer cell
    tc_l = sub_el(tr, w_tag("tc"))
    tcpr_l = sub_el(tc_l, w_tag("tcPr"))
    sub_el(tcpr_l, w_tag("tcW"), {w_tag("w"): str(w_left), w_tag("type"): "dxa"})
    sub_el(tcpr_l, w_tag("vAlign"), {w_tag("val"): "center"})
    tc_l.append(make_paragraph(align="left", before=40, after=40, line=240))

    # Center OMML cell: stack long multi-part equations cleanly so nothing ever clips!
    tc_m = sub_el(tr, w_tag("tc"))
    tcpr_m = sub_el(tc_m, w_tag("tcPr"))
    sub_el(tcpr_m, w_tag("tcW"), {w_tag("w"): str(w_mid), w_tag("type"): "dxa"})
    sub_el(tcpr_m, w_tag("vAlign"), {w_tag("val"): "center"})

    # Split very wide two-part equations (e.g. Eq 5 with two \sum terms) across two centered lines
    if "\\sum" in body and ", \\qquad " in body:
        sub_eqs = [seg.strip() for seg in body.split(", \\qquad ")]
        for idx_s, seg in enumerate(sub_eqs):
            p_m = make_paragraph(align="center", before=60 if idx_s == 0 else 20, after=20 if idx_s == 0 else 60, line=240)
            p_m.append(latex_to_omath(seg, size_hp=20))
            tc_m.append(p_m)
    else:
        p_m = make_paragraph(align="center", before=70, after=70, line=240)
        # Scale size cleanly for wide single-line equations (e.g., Eq 2, Eq 7) so full width fits without clipping
        if len(body) > 190:
            eq_sz = 18
        elif "\\text{TextControls}" in body:
            eq_sz = 18
        else:
            eq_sz = 20
        ppr_m = p_m.find(w_tag("pPr"))
        if ppr_m is not None:
            rpr_m = sub_el(ppr_m, w_tag("rPr"))
            sub_el(rpr_m, w_tag("sz"), {w_tag("val"): str(eq_sz)})
            sub_el(rpr_m, w_tag("szCs"), {w_tag("val"): str(eq_sz)})
        p_m.append(latex_to_omath(body, size_hp=eq_sz))
        tc_m.append(p_m)

    # Right equation number cell
    tc_r = sub_el(tr, w_tag("tc"))
    tcpr_r = sub_el(tc_r, w_tag("tcPr"))
    sub_el(tcpr_r, w_tag("tcW"), {w_tag("w"): str(w_right), w_tag("type"): "dxa"})
    sub_el(tcpr_r, w_tag("vAlign"), {w_tag("val"): "center"})
    p_r = make_paragraph(align="right", before=40, after=40, line=240)
    if tag_num:
        add_run(p_r, tag_num, size_hp=21)
    tc_r.append(p_r)

    return tbl


# ---------------------------------------------------------------------------
# Strict Academic Three-Line Table Builder (标准学术三线表)
# ---------------------------------------------------------------------------
def _estimate_visual_width(s: str) -> float:
    """Rough visual character width (CJK=2, ASCII=1), ignoring markdown/LaTeX markup."""
    clean = re.sub(r"[`$*]", "", s)
    w = 0.0
    for ch in clean:
        w += 2.0 if ord(ch) > 127 else 1.0
    return max(w, 2.0)


def _estimate_header_twips(text: str, size_hp: int, bold: bool = True) -> float:
    """Calibrated visual width estimate (twips) for Chinese (黑体/宋体) + Times New Roman."""
    clean = re.sub(r"[`$*]", "", text)
    pt = size_hp / 2.0
    cjk_w = pt * 20.0 * (1.02 if bold else 1.00)
    asc_w = pt * 20.0 * (0.46 if bold else 0.43)
    narrow_w = pt * 20.0 * 0.26
    wide_w = pt * 20.0 * 0.60
    total = 0.0
    for ch in clean:
        if ord(ch) > 127:
            total += cjk_w
        elif ch in " ilI.,:;!|()[]/":
            total += narrow_w
        elif ch in "mwMW_~×+=":
            total += wide_w
        elif ch.isupper():
            total += asc_w * 1.15
        else:
            total += asc_w
    return total


def _split_header_lines(text: str, usable_w: float, hdr_hp: int, _depth: int = 0) -> List[str]:
    """Semantically split an overflowing table header while strictly preserving all characters.

    Invariant: ``"".join(result) == text`` so XML ``<w:t>`` concatenation remains
    byte-for-byte identical to the Markdown source.
    """
    if _depth >= 4 or _estimate_header_twips(text.rstrip(), hdr_hp, bold=True) <= usable_w * 0.94:
        return [text]

    cands: List[Tuple[int, int]] = []
    # Priority 1: Before parenthetical specification (" (", "（")
    for m in re.finditer(r"\s+[(（]", text):
        idx = m.start() + len(m.group(0)) - 1
        if 3 < idx < len(text) - 1:
            cands.append((1, idx))
    # Priority 2: After colon delimiter (": " or "：", never ratio "1:1")
    for m in re.finditer(r"(?::\s+|：\s*)", text):
        idx = m.end()
        if 2 < idx < len(text) - 1:
            cands.append((2, idx))
    # Priority 3: Before causal/mapping arrow ("→")
    for m in re.finditer(r"→", text):
        idx = m.start()
        if idx > 3:
            cands.append((3, idx))
    # Priority 4: After comma delimiter (", " or "，")
    for m in re.finditer(r"[,，]\s*", text):
        idx = m.end()
        if 2 < idx < len(text) - 1:
            cands.append((4, idx))
    # Priority 5: Whitespace between tokens (keep column index "(1) " attached unless last resort)
    for m in re.finditer(r"\s+", text):
        idx = m.end()
        if 2 < idx < len(text) - 1:
            if re.match(r"^\(\d+\)\s*$", text[:idx]):
                cands.append((8, idx))
            else:
                cands.append((5, idx))
    # Priority 6: Alphanumeric-to-CJK boundary (e.g., "剔除2020|疫情年", "控AF_Lag1|防自相关")
    for m in re.finditer(r"(?<=[A-Za-z0-9])(?=[\u4e00-\u9fff])", text):
        idx = m.start()
        if 3 < idx < len(text) - 1:
            if text[idx - 1] in "ptzPTZ" and (idx < 2 or not text[idx - 2].isalnum()):
                continue
            cands.append((6, idx))
    # Priority 7: After tilde regression separator ("~")
    for m in re.finditer(r"~", text):
        idx = m.end()
        if 3 < idx < len(text) - 1:
            cands.append((7, idx))

    if not cands:
        return [text]

    best_idx = cands[0][1]
    best_score: Optional[Tuple[int, int, int, float, float]] = None
    limit = usable_w * 0.94
    for prio, idx in cands:
        left, right = text[:idx], text[idx:]
        wl = _estimate_header_twips(left.rstrip(), hdr_hp, bold=True)
        wr = _estimate_header_twips(right.rstrip(), hdr_hp, bold=True)
        left_fits = 0 if wl <= limit else 1
        both_fit = 0 if (wl <= limit and wr <= limit) else 1
        overflow = max(0.0, wl - limit) + max(0.0, wr - limit)
        imbalance = abs(wl - wr) / max(usable_w, 1.0)
        score = (both_fit, left_fits, prio, overflow, imbalance)
        if best_score is None or score < best_score:
            best_score = score
            best_idx = idx

    left, right = text[:best_idx], text[best_idx:]
    parts: List[str] = []
    if _estimate_header_twips(left.rstrip(), hdr_hp, bold=True) > limit and len(left.strip()) > 4:
        parts.extend(_split_header_lines(left, usable_w, hdr_hp, _depth + 1))
    else:
        parts.append(left)
    if _estimate_header_twips(right.rstrip(), hdr_hp, bold=True) > limit and len(right.strip()) > 4:
        parts.extend(_split_header_lines(right, usable_w, hdr_hp, _depth + 1))
    else:
        parts.append(right)
    return parts


def _add_line_break(p: ET.Element, size_hp: int) -> None:
    """Insert a soft line break (<w:br/>) with matching run font size."""
    r = sub_el(p, w_tag("r"))
    rpr = sub_el(r, w_tag("rPr"))
    sub_el(rpr, w_tag("sz"), {w_tag("val"): str(size_hp)})
    sub_el(rpr, w_tag("szCs"), {w_tag("val"): str(size_hp)})
    sub_el(r, w_tag("br"))


def _widths_from_fracs(total_w: int, fracs: List[float]) -> List[int]:
    ws = [int(total_w * f) for f in fracs]
    ws[-1] += total_w - sum(ws)
    return ws


def compute_col_widths(rows: List[List[str]], total_w: int, table_title: str) -> List[int]:
    """Compute balanced column widths (twips) tailored to academic tables."""
    ncols = len(rows[0])
    # Special clean layouts for descriptive/definition tables
    if "表0" in table_title and ncols == 3:
        return _widths_from_fracs(total_w, [0.15, 0.31, 0.54])
    if "表2 Panel A" in table_title and ncols == 3:
        return _widths_from_fracs(total_w, [0.33, 0.19, 0.48])
    if "表8" in table_title and ncols == 4:
        return _widths_from_fracs(total_w, [0.29, 0.255, 0.255, 0.20])
    if "表1 Panel A" in table_title and ncols == 8:
        # Var | Chinese label (wide to prevent single-char orphans) | N | Mean | SD | P25 | Median | P75
        return _widths_from_fracs(total_w, [0.205, 0.315, 0.074, 0.080, 0.082, 0.086, 0.078, 0.080])
    if "表1 Panel B" in table_title and ncols == 8:
        # Balanced widths so headers ("均值检验 t值", "高背离组中位数", "低背离组中位数") stay single-line
        return _widths_from_fracs(total_w, [0.225, 0.108, 0.108, 0.112, 0.110, 0.115, 0.115, 0.107])
    if "表2 附表" in table_title and ncols == 14:
        # Landscape 14-col correlation matrix: Col 0 variable name, Cols 1-13 equal numeric cols
        w0 = int(total_w * 0.105)
        rem = total_w - w0
        each = rem // 13
        ws = [w0] + [each] * 13
        ws[0] += total_w - sum(ws)
        return ws
    if "表2 Panel B" in table_title and ncols == 7:
        return _widths_from_fracs(total_w, [0.175, 0.135, 0.145, 0.135, 0.132, 0.140, 0.138])
    if "表3 Panel C" in table_title and ncols == 7:
        return _widths_from_fracs(total_w, [0.160, 0.135, 0.140, 0.135, 0.148, 0.134, 0.148])
    if "表4 Panel A" in table_title and ncols == 8:
        return _widths_from_fracs(total_w, [0.180, 0.098, 0.104, 0.104, 0.132, 0.132, 0.126, 0.124])
    if "表4 Panel B" in table_title and ncols == 8:
        return _widths_from_fracs(total_w, [0.210, 0.112, 0.124, 0.115, 0.105, 0.110, 0.112, 0.112])
    if "表4 Panel C" in table_title and ncols == 7:
        return _widths_from_fracs(total_w, [0.200, 0.130, 0.130, 0.140, 0.140, 0.130, 0.130])
    if "表5" in table_title and ncols == 10:
        return _widths_from_fracs(total_w, [0.166, 0.091, 0.091, 0.091, 0.091, 0.091, 0.091, 0.106, 0.091, 0.091])
    if "表6" in table_title and ncols == 7:
        # Wide Col 0 eliminates orphan "度"; generous padding + Col 5/6 spacing avoids header collision
        return _widths_from_fracs(total_w, [0.232, 0.124, 0.126, 0.130, 0.124, 0.140, 0.124])
    if "表7 Panel A" in table_title and ncols == 8:
        return _widths_from_fracs(total_w, [0.156, 0.123, 0.123, 0.119, 0.122, 0.122, 0.115, 0.120])
    if "表7 Panel B" in table_title and ncols == 6:
        return _widths_from_fracs(total_w, [0.166, 0.152, 0.152, 0.164, 0.156, 0.210])

    # Regression tables: give first column (variable name) enough space, divide remaining equally
    first_max = max(_estimate_visual_width(r[0]) for r in rows)
    if ncols >= 9:
        f0 = 0.18 if first_max > 18 else 0.16
    elif ncols == 8:
        f0 = 0.22 if first_max > 22 else 0.17
    elif ncols == 7:
        f0 = 0.19 if first_max > 18 else 0.18
    elif ncols == 6:
        f0 = 0.22
    else:
        f0 = 0.34
    w0 = int(total_w * f0)
    rem = total_w - w0
    each = rem // (ncols - 1)
    ws = [w0] + [each] * (ncols - 1)
    ws[0] += total_w - sum(ws)
    return ws


def build_three_line_table(
    rows: List[List[str]],
    alignments: List[str],
    table_title: str,
    landscape: bool = False,
    has_following_note: bool = False,
) -> ET.Element:
    """Build a strict Chinese academic three-line table (三线表)."""
    ncols = len(rows[0])
    total_w = LANDSCAPE_CONTENT_W if landscape else PORTRAIT_CONTENT_W
    col_ws = compute_col_widths(rows, total_w, table_title)

    # Smart font size (half-points) & padding: prevent mid-token header wraps & horizontal collisions
    if landscape:
        font_hp = 15  # 7.5pt data in 14-col landscape table
        hdr_hp = 13   # 6.5pt header so ALL 14 headers stay single-line
        pad_lr = 14
    elif ncols >= 9:
        font_hp = 15  # 7.5pt
        hdr_hp = 13
        pad_lr = 14
    elif "表4 Panel A" in table_title:
        font_hp = 15  # 7.5pt
        hdr_hp = 13   # 6.5pt with wider padding to keep Col 4-7 headers cleanly separated
        pad_lr = 24
    elif "表4 Panel B" in table_title and ncols == 8:
        font_hp = 15  # 7.5pt
        hdr_hp = 13
        pad_lr = 18
    elif "表6" in table_title:
        font_hp = 15  # 7.5pt
        hdr_hp = 13   # 6.5pt + 36-twip side padding prevents Col 5/6 header collision
        pad_lr = 36
    elif "表3 Panel C" in table_title or "表4 Panel C" in table_title:
        font_hp = 16  # 8.0pt
        hdr_hp = 14   # 7.0pt
        pad_lr = 28
    elif "表7 Panel B" in table_title:
        font_hp = 17  # 8.5pt
        hdr_hp = 14   # 7.0pt so Col 5 fits cleanly on two lines without splitting "自复制"
        pad_lr = 28
    elif ncols >= 7:
        font_hp = 16  # 8.0pt
        hdr_hp = 13 if ("表2 Panel B" in table_title or "表7 Panel A" in table_title) else 14
        pad_lr = 22 if "表7 Panel A" in table_title else 16
    elif "表0" in table_title or "表2 Panel A" in table_title:
        font_hp = 18  # 9.0pt (小五号)
        hdr_hp = 18
        pad_lr = 50
    elif "表8" in table_title:
        font_hp = 18  # 9.0pt (小五号)
        hdr_hp = 18
        pad_lr = 45
    else:
        font_hp = 17  # 8.5pt
        hdr_hp = 16
        pad_lr = 45

    tbl = ET.Element(w_tag("tbl"))
    tblpr = sub_el(tbl, w_tag("tblPr"))
    sub_el(tblpr, w_tag("tblW"), {w_tag("w"): str(total_w), w_tag("type"): "dxa"})
    sub_el(tblpr, w_tag("jc"), {w_tag("val"): "center"})

    # Three-line table outer borders: top 1.5pt (12), bottom 1.5pt (12), no vertical or inside borders
    borders = sub_el(tblpr, w_tag("tblBorders"))
    sub_el(borders, w_tag("top"), {w_tag("val"): "single", w_tag("sz"): "12", w_tag("space"): "0", w_tag("color"): "000000"})
    sub_el(borders, w_tag("bottom"), {w_tag("val"): "single", w_tag("sz"): "12", w_tag("space"): "0", w_tag("color"): "000000"})
    for b in ("left", "right", "insideH", "insideV"):
        sub_el(borders, w_tag(b), {w_tag("val"): "none", w_tag("sz"): "0", w_tag("space"): "0", w_tag("color"): "auto"})

    n_rows = len(rows)
    # Keep all single-page tables (<=32 rows) completely intact on one page; only >32-row tables (Table 1A) flow across pages
    keep_whole = (n_rows <= 32)
    compact_tall = (22 <= n_rows <= 36)
    pad_tb = 20 if compact_tall else 30
    # ECMA-376 CT_TblPrBase order: tblLayout MUST precede tblCellMar
    sub_el(tblpr, w_tag("tblLayout"), {w_tag("type"): "fixed"})
    cell_mar = sub_el(tblpr, w_tag("tblCellMar"))
    sub_el(cell_mar, w_tag("top"), {w_tag("w"): str(pad_tb), w_tag("type"): "dxa"})
    sub_el(cell_mar, w_tag("bottom"), {w_tag("w"): str(pad_tb), w_tag("type"): "dxa"})
    sub_el(cell_mar, w_tag("left"), {w_tag("w"): str(pad_lr), w_tag("type"): "dxa"})
    sub_el(cell_mar, w_tag("right"), {w_tag("w"): str(pad_lr), w_tag("type"): "dxa"})

    grid = sub_el(tbl, w_tag("tblGrid"))
    for cw in col_ws:
        sub_el(grid, w_tag("gridCol"), {w_tag("w"): str(cw)})

    for r_idx, row in enumerate(rows):
        is_header = r_idx == 0
        is_last = r_idx == n_rows - 1
        # Keep coefficient row attached to its parenthesized (t-stat) row directly underneath
        next_is_tstat = (
            not is_header
            and r_idx + 1 < n_rows
            and rows[r_idx + 1][0] == ""
            and any(c.startswith("(") and c.endswith(")") for c in rows[r_idx + 1][1:])
        )
        is_tstat_row = (
            not is_header
            and row[0] == ""
            and any(c.startswith("(") and c.endswith(")") for c in row[1:])
        )

        # Strict 3-line table: ONLY header bottom gets 0.75pt (sz=6) line!
        tr = sub_el(tbl, w_tag("tr"))
        trpr = sub_el(tr, w_tag("trPr"))
        sub_el(trpr, w_tag("cantSplit"))
        if is_header:
            sub_el(trpr, w_tag("tblHeader"))

        for c_idx, cell_text in enumerate(row):
            tc = sub_el(tr, w_tag("tc"))
            tcpr = sub_el(tc, w_tag("tcPr"))
            sub_el(tcpr, w_tag("tcW"), {w_tag("w"): str(col_ws[c_idx]), w_tag("type"): "dxa"})
            if is_header:
                tcb = sub_el(tcpr, w_tag("tcBorders"))
                sub_el(tcb, w_tag("bottom"), {w_tag("val"): "single", w_tag("sz"): "6", w_tag("space"): "0", w_tag("color"): "000000"})
            sub_el(tcpr, w_tag("vAlign"), {w_tag("val"): "center"})

            jc = alignments[c_idx] if c_idx < len(alignments) else "center"
            if is_header:
                jc = "left" if c_idx == 0 else "center"
            elif "表0" in table_title or "表2 Panel A" in table_title:
                jc = "left" if c_idx != 1 or "表0" in table_title else "center"
            elif c_idx == 0:
                jc = "left"
            elif "表1 Panel A" in table_title and c_idx == 1:
                jc = "left"
            else:
                jc = "center"

            # Tighter spacing between coef row and its (t-stat) row
            sp_before = (4 if compact_tall else 8) if is_tstat_row else (12 if compact_tall else 20)
            sp_after = (2 if compact_tall else 5) if next_is_tstat else (12 if compact_tall else 20)
            if is_header:
                sp_before, sp_after = 32, 32

            row_keep_next = (
                is_header
                or next_is_tstat
                or (keep_whole and not is_last)
                or (is_last and has_following_note)
            )
            p = make_paragraph(
                align=jc,
                before=sp_before,
                after=sp_after,
                line=195 if compact_tall else 215,
                line_rule="auto",
                keep_next=row_keep_next,
            )
            if is_header:
                usable_w = max(col_ws[c_idx] - 2 * pad_lr, 200)
                hdr_lines = _split_header_lines(cell_text, usable_w, hdr_hp)
                for seg_idx, seg in enumerate(hdr_lines):
                    if seg_idx > 0:
                        _add_line_break(p, hdr_hp)
                    append_rich_text(
                        p,
                        seg,
                        east_asia="黑体",
                        ascii_font="Times New Roman",
                        size_hp=hdr_hp,
                        bold=True,
                        superscript_stars=True,
                    )
            else:
                append_rich_text(
                    p,
                    cell_text,
                    east_asia="宋体",
                    ascii_font="Times New Roman",
                    size_hp=font_hp,
                    bold=False,
                    superscript_stars=True,
                )
            tc.append(p)

    return tbl


# ---------------------------------------------------------------------------
# High-Resolution Image Drawing Element
# ---------------------------------------------------------------------------
def build_image_paragraph(rel_id: str, doc_pr_id: int, img_name: str, cx: int, cy: int) -> ET.Element:
    p = make_paragraph(align="center", before=120, after=40, line=240, keep_next=True)
    r = sub_el(p, w_tag("r"))
    drawing = sub_el(r, w_tag("drawing"))
    inline = sub_el(drawing, wp_tag("inline"), {"distT": "0", "distB": "0", "distL": "0", "distR": "0"})
    sub_el(inline, wp_tag("extent"), {"cx": str(cx), "cy": str(cy)})
    sub_el(inline, wp_tag("effectExtent"), {"l": "0", "t": "0", "r": "0", "b": "0"})
    sub_el(inline, wp_tag("docPr"), {"id": str(doc_pr_id), "name": img_name})
    c_nv = sub_el(inline, wp_tag("cNvGraphicFramePr"))
    sub_el(c_nv, a_tag("graphicFrameLocks"), {"noChangeAspect": "1"})

    graphic = sub_el(inline, a_tag("graphic"))
    gdata = sub_el(graphic, a_tag("graphicData"), {"uri": PIC_NS})
    pic = sub_el(gdata, pic_tag("pic"))
    nv_pic = sub_el(pic, pic_tag("nvPicPr"))
    sub_el(nv_pic, pic_tag("cNvPr"), {"id": str(doc_pr_id), "name": img_name})
    sub_el(nv_pic, pic_tag("cNvPicPr"))

    blip_fill = sub_el(pic, pic_tag("blipFill"))
    sub_el(blip_fill, a_tag("blip"), {r_tag("embed"): rel_id})
    stretch = sub_el(blip_fill, a_tag("stretch"))
    sub_el(stretch, a_tag("fillRect"))

    sp_pr = sub_el(pic, pic_tag("spPr"))
    xfrm = sub_el(sp_pr, a_tag("xfrm"))
    sub_el(xfrm, a_tag("off"), {"x": "0", "y": "0"})
    sub_el(xfrm, a_tag("ext"), {"cx": str(cx), "cy": str(cy)})
    prst = sub_el(sp_pr, a_tag("prstGeom"), {"prst": "rect"})
    sub_el(prst, a_tag("avLst"))

    return p


# ---------------------------------------------------------------------------
# Section Property Helpers (Portrait / Landscape with Continuous Page Numbers)
# ---------------------------------------------------------------------------
def make_sect_pr(
    landscape: bool = False,
    first_section: bool = False,
    hdr_rid: str = "rIdHdr1",
    hdr_first_rid: str = "rIdHdrFirst",
    ftr_rid: str = "rIdFtr1",
) -> ET.Element:
    """Build strictly ECMA-376 CT_SectPr-ordered section properties."""
    sect = ET.Element(w_tag("sectPr"))
    sub_el(sect, w_tag("headerReference"), {w_tag("type"): "default", r_tag("id"): hdr_rid})
    if first_section:
        sub_el(sect, w_tag("headerReference"), {w_tag("type"): "first", r_tag("id"): hdr_first_rid})
    sub_el(sect, w_tag("footerReference"), {w_tag("type"): "default", r_tag("id"): ftr_rid})
    if first_section:
        sub_el(sect, w_tag("footerReference"), {w_tag("type"): "first", r_tag("id"): ftr_rid})
    if landscape:
        sub_el(sect, w_tag("pgSz"), {w_tag("w"): str(A4_H), w_tag("h"): str(A4_W), w_tag("orient"): "landscape"})
    else:
        sub_el(sect, w_tag("pgSz"), {w_tag("w"): str(A4_W), w_tag("h"): str(A4_H)})
    sub_el(
        sect,
        w_tag("pgMar"),
        {
            w_tag("top"): str(MARGIN_TOP),
            w_tag("right"): str(MARGIN_RIGHT),
            w_tag("bottom"): str(MARGIN_BOTTOM),
            w_tag("left"): str(MARGIN_LEFT),
            w_tag("header"): "851",
            w_tag("footer"): "851",
            w_tag("gutter"): "0",
        },
    )
    sub_el(sect, w_tag("cols"), {w_tag("space"): "425"})
    # ECMA-376 CT_SectPr order: titlePg MUST appear after cols and before docGrid
    if first_section:
        sub_el(sect, w_tag("titlePg"))
    sub_el(sect, w_tag("docGrid"), {w_tag("type"): "lines", w_tag("linePitch"): "312"})
    return sect


def make_section_break_paragraph(landscape_ending: bool, first_section: bool = False) -> ET.Element:
    """Paragraph whose pPr/sectPr ends the current section (Word convention)."""
    p = ET.Element(w_tag("p"))
    ppr = sub_el(p, w_tag("pPr"))
    sub_el(ppr, w_tag("spacing"), {w_tag("before"): "0", w_tag("after"): "0", w_tag("line"): "20", w_tag("lineRule"): "exact"})
    ppr.append(make_sect_pr(landscape=landscape_ending, first_section=first_section))
    return p


# ---------------------------------------------------------------------------
# Supporting OOXML Parts (Header, Footer, Styles, Settings, Rels, ContentTypes)
# ---------------------------------------------------------------------------
def build_header_xml(running_title: str) -> bytes:
    hdr = ET.Element(w_tag("hdr"))
    p = ET.SubElement(hdr, w_tag("p"))
    ppr = sub_el(p, w_tag("pPr"))
    pbdr = sub_el(ppr, w_tag("pBdr"))
    sub_el(pbdr, w_tag("bottom"), {w_tag("val"): "single", w_tag("sz"): "4", w_tag("space"): "3", w_tag("color"): "808080"})
    sub_el(ppr, w_tag("jc"), {w_tag("val"): "center"})
    add_run(p, running_title, east_asia="宋体", size_hp=17, color="595959")
    return b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n' + ET.tostring(hdr, encoding="utf-8")


def build_blank_header_xml() -> bytes:
    """Empty first-page header so page 1 suppresses the running header while keeping its page number."""
    hdr = ET.Element(w_tag("hdr"))
    ET.SubElement(hdr, w_tag("p"))
    return b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n' + ET.tostring(hdr, encoding="utf-8")


def _make_footer_rpr(r: ET.Element) -> None:
    rpr = sub_el(r, w_tag("rPr"))
    sub_el(
        rpr,
        w_tag("rFonts"),
        {
            w_tag("ascii"): "Times New Roman",
            w_tag("hAnsi"): "Times New Roman",
            w_tag("eastAsia"): "宋体",
            w_tag("cs"): "Times New Roman",
        },
    )
    sub_el(rpr, w_tag("color"), {w_tag("val"): "404040"})
    sub_el(rpr, w_tag("sz"), {w_tag("val"): "18"})
    sub_el(rpr, w_tag("szCs"), {w_tag("val"): "18"})


def build_footer_xml() -> bytes:
    ftr = ET.Element(w_tag("ftr"))
    p = ET.SubElement(ftr, w_tag("p"))
    ppr = sub_el(p, w_tag("pPr"))
    sub_el(ppr, w_tag("jc"), {w_tag("val"): "center"})

    add_run(p, "— ", size_hp=18, color="404040")
    # PAGE field with consistent rPr across begin / instrText / separate / value / end
    r1 = sub_el(p, w_tag("r"))
    _make_footer_rpr(r1)
    sub_el(r1, w_tag("fldChar"), {w_tag("fldCharType"): "begin"})

    r2 = sub_el(p, w_tag("r"))
    _make_footer_rpr(r2)
    sub_el(r2, w_tag("instrText"), {f"{{{XML_NS}}}space": "preserve"}, " PAGE ")

    r3 = sub_el(p, w_tag("r"))
    _make_footer_rpr(r3)
    sub_el(r3, w_tag("fldChar"), {w_tag("fldCharType"): "separate"})

    add_run(p, "1", size_hp=18, color="404040")

    r4 = sub_el(p, w_tag("r"))
    _make_footer_rpr(r4)
    sub_el(r4, w_tag("fldChar"), {w_tag("fldCharType"): "end"})
    add_run(p, " —", size_hp=18, color="404040")

    return b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n' + ET.tostring(ftr, encoding="utf-8")


def build_styles_xml() -> bytes:
    styles = ET.Element(w_tag("styles"))
    doc_def = sub_el(styles, w_tag("docDefaults"))
    rpr_def = sub_el(doc_def, w_tag("rPrDefault"))
    rpr = sub_el(rpr_def, w_tag("rPr"))
    sub_el(
        rpr,
        w_tag("rFonts"),
        {
            w_tag("ascii"): "Times New Roman",
            w_tag("hAnsi"): "Times New Roman",
            w_tag("eastAsia"): "宋体",
            w_tag("cs"): "Times New Roman",
        },
    )
    sub_el(rpr, w_tag("sz"), {w_tag("val"): "21"})
    sub_el(rpr, w_tag("szCs"), {w_tag("val"): "21"})
    sub_el(rpr, w_tag("lang"), {w_tag("val"): "en-US", w_tag("eastAsia"): "zh-CN"})

    ppr_def = sub_el(doc_def, w_tag("pPrDefault"))
    ppr = sub_el(ppr_def, w_tag("pPr"))
    sub_el(ppr, w_tag("spacing"), {w_tag("after"): "0", w_tag("line"): "360", w_tag("lineRule"): "auto"})

    # Normal style
    st = sub_el(styles, w_tag("style"), {w_tag("type"): "paragraph", w_tag("default"): "1", w_tag("styleId"): "Normal"})
    sub_el(st, w_tag("name"), {w_tag("val"): "Normal"})
    sub_el(st, w_tag("qFormat"))
    return b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n' + ET.tostring(styles, encoding="utf-8")


def build_settings_xml() -> bytes:
    settings = ET.Element(w_tag("settings"))
    sub_el(settings, w_tag("zoom"), {w_tag("percent"): "100"})
    sub_el(settings, w_tag("defaultTabStop"), {w_tag("val"): "420"})
    sub_el(settings, w_tag("characterSpacingControl"), {w_tag("val"): "compressPunctuation"})
    sub_el(settings, w_tag("updateFields"), {w_tag("val"): "true"})
    compat = sub_el(settings, w_tag("compat"))
    sub_el(compat, w_tag("spaceForUL"))
    sub_el(compat, w_tag("balanceSingleByteDoubleByteWidth"))
    sub_el(compat, w_tag("doNotLeaveBackslashAlone"))
    sub_el(compat, w_tag("ulTrailSpace"))
    sub_el(compat, w_tag("doNotExpandShiftReturn"))
    sub_el(compat, w_tag("adjustLineHeightInTable"))
    sub_el(compat, w_tag("useFELayout"))
    mpr = sub_el(settings, m_tag("mathPr"))
    sub_el(mpr, m_tag("mathFont"), {m_tag("val"): "Cambria Math"})
    sub_el(mpr, m_tag("brkBin"), {m_tag("val"): "before"})
    sub_el(mpr, m_tag("brkBinSub"), {m_tag("val"): "--"})
    sub_el(mpr, m_tag("smallFrac"), {m_tag("val"): "0"})
    sub_el(mpr, m_tag("dispDef"))
    sub_el(mpr, m_tag("lMargin"), {m_tag("val"): "0"})
    sub_el(mpr, m_tag("rMargin"), {m_tag("val"): "0"})
    sub_el(mpr, m_tag("defJc"), {m_tag("val"): "centerGroup"})
    sub_el(mpr, m_tag("wrapIndent"), {m_tag("val"): "1440"})
    sub_el(mpr, m_tag("intLim"), {m_tag("val"): "subSup"})
    sub_el(mpr, m_tag("naryLim"), {m_tag("val"): "undOvr"})
    return b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n' + ET.tostring(settings, encoding="utf-8")


def build_content_types_xml() -> bytes:
    xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Default Extension="png" ContentType="image/png"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
  <Override PartName="/word/settings.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.settings+xml"/>
  <Override PartName="/word/header1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.header+xml"/>
  <Override PartName="/word/header_first.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.header+xml"/>
  <Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>
  <Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
  <Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>
</Types>
"""
    return xml.encode("utf-8")


def build_root_rels_xml() -> bytes:
    xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>
</Relationships>
"""
    return xml.encode("utf-8")


def build_doc_rels_xml(image_rels: List[Tuple[str, str]]) -> bytes:
    lines = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">',
        '  <Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>',
        '  <Relationship Id="rIdSettings" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/settings" Target="settings.xml"/>',
        '  <Relationship Id="rIdHdr1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/header" Target="header1.xml"/>',
        '  <Relationship Id="rIdHdrFirst" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/header" Target="header_first.xml"/>',
        '  <Relationship Id="rIdFtr1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/>',
    ]
    for rid, target in image_rels:
        lines.append(
            f'  <Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="{target}"/>'
        )
    lines.append("</Relationships>")
    return ("\n".join(lines) + "\n").encode("utf-8")


def build_core_xml(title: str) -> bytes:
    safe_title = xml_escape(title)
    xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
  xmlns:dc="http://purl.org/dc/elements/1.1/"
  xmlns:dcterms="http://purl.org/dc/terms/"
  xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <dc:title>{safe_title}</dc:title>
  <dc:creator></dc:creator>
  <dc:language>zh-CN</dc:language>
</cp:coreProperties>
"""
    return xml.encode("utf-8")


def build_app_xml() -> bytes:
    xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties">
  <Application>Microsoft Office Word</Application>
</Properties>
"""
    return xml.encode("utf-8")


# ---------------------------------------------------------------------------
# Markdown Manuscript Parser -> OOXML Body
# ---------------------------------------------------------------------------
def parse_md_table(lines: List[str], start: int) -> Tuple[List[List[str]], List[str], int]:
    """Parse a pipe-delimited Markdown table, properly handling escaped pipes (\\|)."""
    rows: List[List[str]] = []
    alignments: List[str] = []
    i = start
    while i < len(lines) and lines[i].strip().startswith("|"):
        raw = lines[i].strip().strip("|")
        cells = [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", raw)]
        if all(set(c) <= set("-: ") for c in cells):
            alignments = []
            for c in cells:
                if c.startswith(":") and c.endswith(":"):
                    alignments.append("center")
                elif c.endswith(":"):
                    alignments.append("right")
                else:
                    alignments.append("left")
        else:
            rows.append(cells)
        i += 1
    if not alignments and rows:
        alignments = ["left"] + ["center"] * (len(rows[0]) - 1)
    return rows, alignments, i


def _resolve_figure_path(base_dir: Path, rel_path: str) -> Path:
    """Resolve Markdown image path cleanly across同目录相对路径 and results/figures_cn/."""
    candidates = [
        (base_dir / rel_path).resolve(),
        (base_dir / Path(rel_path).name).resolve(),
        (base_dir.parent / "results" / "figures_cn" / Path(rel_path).name).resolve(),
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Embedded figure not found in {[str(c) for c in candidates]}")


def convert_markdown_to_docx(
    md_path: Path,
    out_docx: Path,
    journal: str = "audit_econ",
    check_only: bool = False,
) -> Dict[str, object]:
    lines = md_path.read_text(encoding="utf-8").splitlines()
    base_dir = md_path.parent

    doc = ET.Element(w_tag("document"))
    body = sub_el(doc, w_tag("body"))

    image_rels: List[Tuple[str, str]] = []
    media_files: List[Tuple[str, Path]] = []
    img_counter = 0

    stats: Dict[str, object] = {
        "journal": journal,
        "title": "",
        "cn_abstract_chars": 0,
        "warnings": [],
        "tables": 0,
        "table_data_rows": 0,
        "equations": 0,
        "images": 0,
        "references": 0,
    }

    in_references = False
    first_section_active = True
    pending_table_title: Optional[str] = None
    in_landscape_table_block = False
    # For 《审计研究》 (`audit_research`), defer English title/abstract/keywords to AFTER references!
    deferred_english_elements: List[ET.Element] = []

    i = 0
    n = len(lines)
    while i < n:
        s = lines[i].strip()
        if not s or s == "---":
            i += 1
            continue

        # 1. Main Title (# ...)
        if s.startswith("# ") and not s.startswith("## "):
            title_txt = s[2:].strip()
            stats["title"] = title_txt
            main_part = re.split(r"[—－:：]", title_txt)[0].strip()
            if journal == "audit_econ" and len(main_part) > 20:
                stats["warnings"].append(f"《审计与经济研究》主标题建议不超过20字，当前主标题为 {len(main_part)} 字：{main_part}")
            p = make_paragraph(align="center", before=120, after=100, line=280, keep_next=True)
            append_rich_text(p, title_txt, east_asia="黑体", size_hp=36, bold=True)  # 18pt (小二号黑体居中)
            body.append(p)
            i += 1
            continue

        # 2. English Title (first bold-only ASCII-majority paragraph right after Chinese title)
        if (
            i <= 6
            and s.startswith("**")
            and s.endswith("**")
            and s.count("**") == 2
            and sum(ch.isascii() and ch.isalpha() for ch in s) > len(s) * 0.5
        ):
            en_title = s[2:-2].strip()
            p = make_paragraph(align="center", before=40, after=200, line=260, keep_next=True)
            add_run(p, en_title, east_asia="宋体", ascii_font="Times New Roman", size_hp=24, bold=True)
            if journal == "audit_research":
                deferred_english_elements.append(p)
            else:
                body.append(p)
            i += 1
            continue

        # 3. Level 1 Heading (## ...)
        if s.startswith("## "):
            h1 = s[3:].strip()
            if "参考文献" in h1:
                in_references = True
            p = make_paragraph(align="left", before=240, after=120, line=300, keep_next=True, outline_lvl=0)
            append_rich_text(p, h1, east_asia="黑体", size_hp=28, bold=True)  # 14pt 四号黑体
            body.append(p)
            i += 1
            continue

        # 4. Level 2 Heading (### ...)
        if s.startswith("### "):
            h2 = s[4:].strip()
            p = make_paragraph(
                align="left",
                before=180,
                after=80,
                line=300,
                first_line_chars=200,
                first_line_twips=480,
                keep_next=True,
                outline_lvl=1,
            )
            append_rich_text(p, h2, east_asia="黑体", size_hp=24, bold=True)  # 12pt 小四号黑体
            body.append(p)
            i += 1
            continue

        # 5. Table Title vs Level 3 Heading (#### ...)
        if s.startswith("#### "):
            h4 = s[5:].strip()
            if h4.startswith("表"):
                # Peek ahead to see if the upcoming table is ultra-wide (>=12 cols -> landscape section)
                j = i + 1
                while j < n and not lines[j].strip():
                    j += 1
                use_landscape = False
                if j < n and lines[j].strip().startswith("|"):
                    raw_hdr = lines[j].strip().strip("|")
                    ncols_peek = len(re.split(r"(?<!\\)\|", raw_hdr))
                    if ncols_peek >= 12:
                        use_landscape = True
                if use_landscape:
                    # End previous portrait section and enter landscape section
                    body.append(make_section_break_paragraph(landscape_ending=False, first_section=first_section_active))
                    first_section_active = False
                    in_landscape_table_block = True
                pending_table_title = h4
                p = make_paragraph(align="center", before=180, after=80, line=280, keep_next=True)
                append_rich_text(p, h4, east_asia="黑体", size_hp=21, bold=True)  # 10.5pt 五号黑体居中
                body.append(p)
            else:
                p = make_paragraph(
                    align="left",
                    before=120,
                    after=40,
                    line=320,
                    first_line_chars=200,
                    first_line_twips=420,
                    keep_next=True,
                    outline_lvl=2,
                )
                append_rich_text(p, h4, east_asia="黑体", size_hp=21, bold=True)  # 10.5pt 五号黑体
                body.append(p)
            i += 1
            continue

        # 6. Display Equation ($$ ... $$)
        if s.startswith("$$") and s.endswith("$$"):
            body.append(build_display_equation(s))
            stats["equations"] += 1
            i += 1
            continue

        # 7. Markdown Table
        if s.startswith("|"):
            rows, aligns, next_i = parse_md_table(lines, i)
            k = next_i
            while k < n and not lines[k].strip():
                k += 1
            has_note = k < n and lines[k].strip().startswith(">")
            tbl_title = pending_table_title or ""
            tbl_el = build_three_line_table(
                rows,
                aligns,
                tbl_title,
                landscape=in_landscape_table_block,
                has_following_note=has_note,
            )
            body.append(tbl_el)
            stats["tables"] += 1
            stats["table_data_rows"] += max(0, len(rows) - 1)
            pending_table_title = None
            i = next_i

            if in_landscape_table_block and not has_note:
                body.append(make_section_break_paragraph(landscape_ending=True, first_section=False))
                in_landscape_table_block = False
            continue

        # 8. Table Note (> 注：...)
        if s.startswith("> "):
            note_txt = s[2:].strip()
            p = make_paragraph(align="both", before=40, after=140, line=260, first_line_chars=0)
            append_rich_text(p, note_txt, east_asia="宋体", size_hp=17)  # 8.5pt 紧凑小注
            body.append(p)
            if in_landscape_table_block:
                body.append(make_section_break_paragraph(landscape_ending=True, first_section=False))
                in_landscape_table_block = False
            i += 1
            continue

        # 9. Embedded Image (![alt](path))
        img_m = re.match(r"^!\[(.*?)\]\((.*?)\)$", s)
        if img_m:
            rel_path = img_m.group(2)
            abs_img = _resolve_figure_path(base_dir, rel_path)
            pw, ph = read_png_size(abs_img)
            img_counter += 1
            rid = f"rIdImg{img_counter}"
            media_name = f"image{img_counter}.png"
            image_rels.append((rid, f"media/{media_name}"))
            media_files.append((f"word/media/{media_name}", abs_img))

            # Fit cleanly within 15.6 cm width (max height 11.5 cm) preserving aspect ratio
            target_w_cm = 15.6 if pw / ph > 2.0 else 15.2
            cx = int(target_w_cm * CM_TO_EMU)
            cy = int(cx * ph / pw)
            max_cy = int(11.5 * CM_TO_EMU)
            if cy > max_cy:
                cy = max_cy
                cx = int(cy * pw / ph)

            body.append(build_image_paragraph(rid, img_counter, abs_img.name, cx, cy))
            stats["images"] += 1
            i += 1
            continue

        # 10. Figure Caption (*图1：...*)
        if s.startswith("*") and s.endswith("*") and not s.startswith("**") and re.match(r"^\*图\d+[：:]", s):
            cap_txt = s[1:-1].strip()
            p = make_paragraph(align="center", before=40, after=180, line=260)
            m_cap = re.match(r"^(图\d+[：:])(.*)$", cap_txt)
            if m_cap:
                add_run(p, m_cap.group(1), east_asia="黑体", size_hp=18, bold=True)
                append_rich_text(p, m_cap.group(2), east_asia="宋体", size_hp=18)
            else:
                append_rich_text(p, cap_txt, east_asia="宋体", size_hp=18)
            body.append(p)
            i += 1
            continue

        # 11. References: supports BOTH numbered GB/T 7714 ([1] ...) and Author-Year hanging entries
        if in_references and re.match(r"^\[\d+\]\s+", s):
            m_ref = re.match(r"^(\[\d+\])\s+(.*)$", s)
            ref_num, ref_body = m_ref.group(1), m_ref.group(2)
            p = make_paragraph(
                align="both", before=0, after=50, line=280,
                left_twips=460, hanging_twips=460, tab_stop_twips=460,
            )
            add_run(p, ref_num, east_asia="宋体", ascii_font="Times New Roman", size_hp=18)
            r_tab = sub_el(p, w_tag("r"))
            sub_el(r_tab, w_tag("tab"))
            append_rich_text(p, ref_body, east_asia="宋体", ascii_font="Times New Roman", size_hp=18)
            body.append(p)
            stats["references"] += 1
            i += 1
            continue

        if in_references and not s.startswith("#") and not s.startswith("**Abstract**") and not s.startswith("**Keywords**"):
            p = make_paragraph(align="both", before=0, after=50, line=280, left_twips=420, hanging_twips=420)
            append_rich_text(p, s, east_asia="宋体", ascii_font="Times New Roman", size_hp=18)
            body.append(p)
            stats["references"] += 1
            i += 1
            continue

        # 12. Front Matter (Abstract / Keywords / CLC / English Abstract / Keywords)
        if s.startswith("**摘要**") or s.startswith("**关键词**") or s.startswith("**中图分类号**"):
            if s.startswith("**摘要**"):
                abs_body = re.sub(r"^\*\*摘要\*\*[：:]?\s*", "", s).strip()
                stats["cn_abstract_chars"] = len(abs_body)
                if journal == "audit_research" and len(abs_body) > 300:
                    stats["warnings"].append(f"《审计研究》中文摘要应控制在300字以内，当前约 {len(abs_body)} 字符。")
                if journal == "audit_econ":
                    if len(abs_body) > 260:
                        stats["warnings"].append(f"《审计与经济研究》中文摘要建议约200字，当前约 {len(abs_body)} 字符。")
                    if abs_body.startswith(("本文", "作者")):
                        stats["warnings"].append("《审计与经济研究》摘要尽量不用“本文”“作者”作主语。")
            p = make_paragraph(
                align="both",
                before=40 if s.startswith("**摘要**") else 20,
                after=120 if s.startswith("**中图分类号**") else 40,
                line=300,
                first_line_chars=200,
                first_line_twips=420,
            )
            parts = re.split(r"(\*\*(?:摘要|关键词|中图分类号|文献标识码)\*\*：?)", s)
            for part in parts:
                if not part:
                    continue
                if part.startswith("**"):
                    lbl = part.replace("**", "")
                    add_run(p, lbl, east_asia="黑体", size_hp=21, bold=True)
                else:
                    append_rich_text(p, part, east_asia="宋体", size_hp=21)
            body.append(p)
            i += 1
            continue

        if s.startswith("**Abstract**") or s.startswith("**Keywords**"):
            p = make_paragraph(
                align="both",
                before=60 if s.startswith("**Abstract**") else 20,
                after=180 if s.startswith("**Keywords**") else 40,
                line=290,
                first_line_twips=420,
            )
            append_rich_text(p, s, east_asia="宋体", ascii_font="Times New Roman", size_hp=20)
            if journal == "audit_research":
                deferred_english_elements.append(p)
            else:
                body.append(p)
            i += 1
            continue

        # 13. Hypothesis paragraphs (**假说1（H1）**...)
        if s.startswith("**假说"):
            p = make_paragraph(
                align="both",
                before=80,
                after=80,
                line=340,
                first_line_chars=200,
                first_line_twips=420,
                keep_lines=True,
            )
            append_rich_text(p, s, east_asia="宋体", size_hp=21)
            body.append(p)
            i += 1
            continue

        # 14. Standard Body Paragraph
        p = make_paragraph(
            align="both",
            before=0,
            after=0,
            line=360,
            first_line_chars=200,
            first_line_twips=420,
        )
        append_rich_text(p, s, east_asia="宋体", size_hp=21)
        body.append(p)
        i += 1

    # Append deferred English title/abstract/keywords after references for 《审计研究》
    if deferred_english_elements:
        for el in deferred_english_elements:
            body.append(el)

    # Final section properties (Portrait A4)
    body.append(make_sect_pr(landscape=False, first_section=first_section_active))

    # Dynamic title & anonymous running header (zero hardcoded legacy title!)
    parsed_title = str(stats["title"] or md_path.stem)
    running_title = re.split(r"[—－:：]", parsed_title)[0].strip()[:32]
    stats["running_title"] = running_title

    if check_only:
        return stats

    doc_xml = b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n' + ET.tostring(doc, encoding="utf-8")
    out_docx.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_docx, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", build_content_types_xml())
        zf.writestr("_rels/.rels", build_root_rels_xml())
        zf.writestr("word/document.xml", doc_xml)
        zf.writestr("word/_rels/document.xml.rels", build_doc_rels_xml(image_rels))
        zf.writestr("word/styles.xml", build_styles_xml())
        zf.writestr("word/settings.xml", build_settings_xml())
        zf.writestr("word/header1.xml", build_header_xml(running_title))
        zf.writestr("word/header_first.xml", build_blank_header_xml())
        zf.writestr("word/footer1.xml", build_footer_xml())
        zf.writestr("docProps/core.xml", build_core_xml(parsed_title))
        zf.writestr("docProps/app.xml", build_app_xml())
        for arcname, disk_path in media_files:
            zf.write(disk_path, arcname)

    return stats


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Export Markdown manuscript to journal-compliant anonymous .docx")
    parser.add_argument("md_path", nargs="?", default=str(repo_root / "paper_cn" / "C1_1_manuscript_full.md"))
    parser.add_argument("out_docx", nargs="?", default=str(repo_root / "paper_cn" / "C1_1_manuscript_submission.docx"))
    parser.add_argument(
        "--journal",
        choices=["audit_econ", "acct_econ", "audit_research"],
        default="audit_econ",
        help="Target journal layout: audit_econ (《审计与经济研究》), acct_econ (《会计与经济研究》), audit_research (《审计研究》)",
    )
    parser.add_argument("--check-only", action="store_true", help="Validate formatting, figures & journal compliance without writing .docx")
    args = parser.parse_args()

    md_path = Path(args.md_path)
    out_docx = Path(args.out_docx)
    stats = convert_markdown_to_docx(md_path, out_docx, journal=args.journal, check_only=args.check_only)
    if args.check_only:
        print(f"[export_docx --check-only] journal={args.journal} | title='{stats['title']}' | running='{stats['running_title']}'")
    else:
        size_kb = out_docx.stat().st_size / 1024.0
        print(f"[export_docx] Exported ({args.journal}): {out_docx} ({size_kb:.1f} KB)")
    print(
        f"[export_docx] Summary: {stats['tables']} tables ({stats['table_data_rows']} data rows), "
        f"{stats['equations']} OMML equations, {stats['images']} embedded PNGs, "
        f"{stats['references']} refs, CN abstract={stats['cn_abstract_chars']} chars."
    )
    for w in stats["warnings"]:
        print(f"  [COMPLIANCE WARNING] {w}")


if __name__ == "__main__":
    main()
