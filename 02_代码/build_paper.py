# -*- coding: utf-8 -*-
"""把 paper.md（轻量标记）排版为符合《计算机应用研究》投稿格式的 docx。

标记约定
--------
# 一级标题
## 二级标题
### 三级标题
普通行                    -> 正文段落（首行缩进 2 字符）
[ABS] 文本                 -> 摘要正文（小五，楷体）
[KW] 文本                  -> 关键词行
[TITLE] 文本               -> 中文题名
[ETITLE] 文本              -> 英文题名
[AUTHOR] 文本              -> 作者行
[AFFIL] 文本               -> 单位行
[EABS] 文本                -> 英文摘要
[EKW] 文本                 -> 英文关键词
[CLC] 文本                 -> 中图分类号 / 文献标志码行
[TABLE] 表题 | 表头1;表头2 || 行1列1;行1列2 | 行2列1;行2列2
[FIG] 图题 | 图片相对路径 | 宽度cm
[EQ] 公式文本 | 编号
[ALG] 算法伪代码块标题
[CODE] 代码行（等宽，小五，无缩进）
[REF] 参考文献条目
[PAGEBREAK]
"""

from __future__ import annotations

import os
import sys

import docx
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 工程根
CN_BODY = "宋体"
CN_HEI = "黑体"
CN_KAI = "楷体"
EN = "Times New Roman"


def style_run(run, cn=CN_BODY, en=EN, size=10.5, bold=False, italic=False,
              color=None):
    run.font.name = en
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    if color:
        run.font.color.rgb = color
    rpr = run._element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.append(fonts)
    fonts.set(qn("w:ascii"), en)
    fonts.set(qn("w:hAnsi"), en)
    fonts.set(qn("w:eastAsia"), cn)


def para(doc, text="", *, cn=CN_BODY, en=EN, size=10.5, bold=False,
         align=None, indent=True, space_before=0, space_after=0,
         line=1.25, keep=False, first_line_chars=2):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    if align is not None:
        p.alignment = align
    if indent:
        # 中文首行缩进按字符数计，避免不同字号下缩进量不一致
        pf.first_line_indent = Pt(size * first_line_chars)
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = line
    pf.keep_with_next = keep
    if text:
        run = p.add_run(text)
        style_run(run, cn=cn, en=en, size=size, bold=bold)
    return p


def add_rich(doc, segments, *, size=10.5, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
             indent=True, space_before=0, space_after=0, line=1.25):
    """segments: [(text, {'bold':..,'italic':..,'cn':..,'size':..}), ...]"""
    p = doc.add_paragraph()
    pf = p.paragraph_format
    p.alignment = align
    if indent:
        pf.first_line_indent = Pt(size * 2)
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = line
    for text, kw in segments:
        r = p.add_run(text)
        style_run(r, cn=kw.get("cn", CN_BODY), en=kw.get("en", EN),
                  size=kw.get("size", size), bold=kw.get("bold", False),
                  italic=kw.get("italic", False))
    return p


def h1(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.2
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    style_run(r, cn=CN_HEI, size=12, bold=False)
    return p


def h2(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.2
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    style_run(r, cn=CN_HEI, size=10.5, bold=False)
    return p


def set_cell(cell, text, *, bold=False, size=9, align=WD_ALIGN_PARAGRAPH.CENTER):
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = align
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(1)
    p.paragraph_format.line_spacing = 1.0
    r = p.add_run(text)
    style_run(r, cn=CN_BODY, size=size, bold=bold)


def add_table(doc, caption, header, rows, widths=None):
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_before = Pt(8)
    cap.paragraph_format.space_after = Pt(2)
    cap.paragraph_format.keep_with_next = True
    r = cap.add_run(caption)
    style_run(r, cn=CN_HEI, size=9)

    table = doc.add_table(rows=1, cols=len(header))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    for i, h in enumerate(header):
        set_cell(table.rows[0].cells[i], h, bold=True)
    for row in rows:
        cells = table.add_row().cells
        for i, v in enumerate(row):
            align = WD_ALIGN_PARAGRAPH.LEFT if i == 0 and len(header) > 3 else WD_ALIGN_PARAGRAPH.CENTER
            set_cell(cells[i], v, align=align)
    if widths:
        for row in table.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)

    # 首行作为重复表头；除末行外禁止跨页断开，保证表格整体呈现
    from docx.oxml.ns import qn as _qn
    tr_pr = table.rows[0]._tr.get_or_add_trPr()
    header_el = OxmlElement("w:tblHeader")
    header_el.set(_qn("w:val"), "true")
    tr_pr.append(header_el)
    for ri, row in enumerate(table.rows):
        tr_pr = row._tr.get_or_add_trPr()
        cant = OxmlElement("w:cantSplit")
        tr_pr.append(cant)
        if ri < len(table.rows) - 1:
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.keep_with_next = True
    # 表后留一点空隙
    gap = doc.add_paragraph()
    gap.paragraph_format.space_before = Pt(0)
    gap.paragraph_format.space_after = Pt(0)
    gap.paragraph_format.line_spacing = 1.0
    gr = gap.add_run("")
    style_run(gr, size=6)


def add_figure(doc, caption, rel_path, width_cm):
    path = os.path.join(ROOT, rel_path.replace("/", os.sep))
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(path, width=Cm(float(width_cm)))

    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_before = Pt(0)
    cap.paragraph_format.space_after = Pt(8)
    r = cap.add_run(caption)
    style_run(r, cn=CN_HEI, size=9)


def add_equation(doc, formula, number, centered_only=False):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(2 if centered_only else 4)
    p.paragraph_format.space_after = Pt(2 if centered_only else 4)
    p.paragraph_format.line_spacing = 1.2
    p.paragraph_format.keep_with_next = True
    if centered_only:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(formula)
        style_run(r, cn=CN_BODY, en="Cambria Math", size=10.5)
        return
    # 用制表位实现"公式居中、编号右对齐"
    tab_stops = p.paragraph_format.tab_stops
    tab_stops.add_tab_stop(Cm(7.3), WD_ALIGN_PARAGRAPH.CENTER)
    tab_stops.add_tab_stop(Cm(14.6), WD_ALIGN_PARAGRAPH.RIGHT)
    r0 = p.add_run("\t")
    style_run(r0, size=10.5)
    r = p.add_run(formula)
    style_run(r, cn=CN_BODY, en="Cambria Math", size=10.5, italic=False)
    r2 = p.add_run("\t" + number)
    style_run(r2, size=10.5)


def add_code(doc, line):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.left_indent = Cm(0.6)
    r = p.add_run(line)
    style_run(r, cn=CN_BODY, en="Consolas", size=8.5)


def cover(doc, meta):
    """封面：与课程模版保持一致的要素与排布。"""
    for _ in range(2):
        para(doc, "", indent=False)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("《人工智能》期末课程论文")
    style_run(r, cn=CN_HEI, size=24)

    for _ in range(2):
        para(doc, "", indent=False)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(meta["title"])
    style_run(r, cn=CN_HEI, size=18)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("——基于语义引导的混合路径搜索框架与系统实现")
    style_run(r, cn=CN_HEI, size=13)

    for _ in range(6):
        para(doc, "", indent=False)

    fields = [
        ("学    院", meta["college"]),
        ("专    业", meta["major"]),
        ("班    级", meta["klass"]),
        ("姓    名", meta["name"]),
        ("学    号", meta["sid"]),
        ("指导教师", meta["teacher"]),
        ("Github网址", meta["github"]),
        ("拟投期刊", meta["journal"]),
        ("提交日期", meta["date"]),
    ]
    for label, value in fields:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(3.2)
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.line_spacing = 1.5
        size = 14 if len(value) <= 24 else 11
        r = p.add_run(f"{label}：")
        style_run(r, cn=CN_BODY, size=14)
        r2 = p.add_run(value)
        style_run(r2, cn=CN_BODY, size=size)
        # 下划线更像正式封面
        r2.font.underline = bool(value)

    doc.add_page_break()


def main():
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper.md")
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "01_论文", "paper.docx")
    with open(src, encoding="utf-8") as fh:
        lines = fh.read().splitlines()

    doc = docx.Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.54)
    sec.bottom_margin = Cm(2.54)
    sec.left_margin = Cm(3.17)
    sec.right_margin = Cm(3.17)

    normal = doc.styles["Normal"]
    normal.font.name = EN
    normal.font.size = Pt(10.5)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), CN_BODY)

    meta = {
        "title": "面向知识图谱多跳问答的语义引导混合路径搜索方法",
        "college": "数学与信息学院（软件学院）",
        "major": "计算机科学与技术",
        "klass": "24 计算机 7 班",
        "name": "郑彦翔",
        "sid": "202425310726",
        "teacher": "王美华    职称  副教授",
        "github": "https://github.com/123133414/kgpathsearch",
        "journal": "《计算机应用研究》",
        "date": "2026 年 1 月 10 日",
    }
    cover(doc, meta)

    in_alg = False
    for raw in lines:
        line = raw.rstrip()
        if not line.strip():
            continue
        if line.startswith("[PAGEBREAK]"):
            doc.add_page_break()
            continue
        if line.startswith("[ALG]"):
            add_table  # noqa: 占位，避免 lint 误报
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(line[5:].strip())
            style_run(r, cn=CN_HEI, size=9)
            in_alg = True
            continue
        if line.startswith("[CODE]"):
            add_code(doc, line[6:])
            continue
        if line.startswith("[TITLE]"):
            para(doc, line[7:].strip(), cn=CN_HEI, size=16, align=WD_ALIGN_PARAGRAPH.CENTER,
                 indent=False, space_before=6, space_after=6, line=1.2)
            continue
        if line.startswith("[ETITLE]"):
            para(doc, line[8:].strip(), cn=EN, en=EN, size=12,
                 align=WD_ALIGN_PARAGRAPH.CENTER, indent=False,
                 space_before=4, space_after=4, line=1.2)
            continue
        if line.startswith("[AUTHOR]"):
            para(doc, line[8:].strip(), size=11, align=WD_ALIGN_PARAGRAPH.CENTER,
                 indent=False, space_after=2)
            continue
        if line.startswith("[AFFIL]"):
            para(doc, line[7:].strip(), size=9, align=WD_ALIGN_PARAGRAPH.CENTER,
                 indent=False, space_after=8)
            continue
        if line.startswith("[ABS]"):
            p = add_rich(doc, [("摘  要：", {"cn": CN_HEI, "size": 9}),
                               (line[5:].strip(), {"size": 9})],
                         size=9, space_before=4)
            continue
        if line.startswith("[KW]"):
            add_rich(doc, [("关键词：", {"cn": CN_HEI, "size": 9}),
                           (line[4:].strip(), {"size": 9})], size=9, indent=False,
                     space_after=4)
            continue
        if line.startswith("[EABS]"):
            add_rich(doc, [("Abstract: ", {"size": 9, "bold": True}),
                           (line[6:].strip(), {"size": 9})], size=9, space_before=4)
            continue
        if line.startswith("[EKW]"):
            add_rich(doc, [("Key words: ", {"size": 9, "bold": True}),
                           (line[5:].strip(), {"size": 9})], size=9, indent=False,
                     space_after=4)
            continue
        if line.startswith("[CLC]"):
            add_rich(doc, [(line[5:].strip(), {"cn": CN_HEI, "size": 9})],
                     size=9, indent=False, space_after=8)
            continue
        if line.startswith("[TABLE]"):
            body = line[7:].strip()
            cap, rest = body.split("|", 1)
            head_part, rows_part = rest.split("||", 1)
            header = [h.strip() for h in head_part.split(";")]
            rows = []
            for r in rows_part.split("|"):
                r = r.strip()
                if not r:
                    continue
                rows.append([c.strip() for c in r.split(";")])
            add_table(doc, cap.strip(), header, rows)
            continue
        if line.startswith("[FIG]"):
            body = line[5:].strip()
            cap, rest = body.split("|", 1)
            rel, width = rest.split("|", 1)
            add_figure(doc, cap.strip(), rel.strip(), width.strip())
            continue
        if line.startswith("[EQ2]"):
            add_equation(doc, line[5:].strip(), "", centered_only=True)
            continue
        if line.startswith("[EQ]"):
            body = line[4:].strip()
            if ";;" in body:
                formula, num = body.rsplit(";;", 1)
            else:
                formula, num = body, ""
            add_equation(doc, formula.strip(), num.strip())
            continue
        if line.startswith("[REF]"):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.left_indent = Cm(0.75)
            p.paragraph_format.first_line_indent = Cm(-0.75)
            r = p.add_run(line[5:].strip())
            style_run(r, cn=CN_BODY, size=9)
            continue
        if line.startswith("# "):
            h1(doc, line[2:].strip())
            in_alg = False
            continue
        if line.startswith("## "):
            h2(doc, line[3:].strip())
            continue
        if line.startswith("### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(line[4:].strip())
            style_run(r, cn=CN_KAI, size=10.5, bold=True)
            continue
        # 普通段落：解析 **加粗** 标记
        text = line.strip()
        if "**" in text:
            segs = text.split("**")
            rich = []
            for i, seg in enumerate(segs):
                if not seg:
                    continue
                rich.append((seg, {"bold": i % 2 == 1}))
            add_rich(doc, rich, size=10.5 if not in_alg else 9.5)
        else:
            para(doc, text, size=10.5 if not in_alg else 9.5)

    os.makedirs(os.path.dirname(out), exist_ok=True)
    doc.save(out)
    print("saved:", out)


if __name__ == "__main__":
    main()
