#!/usr/bin/env python3
"""Render the generated Chinese Markdown reports as verified-layout PDFs.

The hosted authoring workflow must run its PDF skill marker immediately before
its FIRST PDF creation command. This portable script intentionally does not
invoke a host-only skill path. It renders source files; it never creates or
changes experiment results. --render adds Poppler page PNGs for visual review;
those PNGs must still be inspected before a final layout pass is claimed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfbase.ttfonts import TTFont as ReportlabTTFont
from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Flowable, Frame,
                              HRFlowable, KeepTogether, LongTable, PageBreak,
                              PageTemplate, Paragraph, Spacer, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

ROOT = Path(__file__).resolve().parents[1]
NAVY = colors.HexColor('#183146')
TEAL = colors.HexColor('#117C83')
INK = colors.HexColor('#263445')
MUTED = colors.HexColor('#596B7B')
LINE = colors.HexColor('#D3DEE6')
PALE = colors.HexColor('#F0F5F8')
PAGE_W, PAGE_H = A4
MARGIN_L, MARGIN_R = 18 * mm, 18 * mm
BODY_WIDTH = PAGE_W - MARGIN_L - MARGIN_R


def clean(text):
    text=str(text).replace('\u2011','-').replace('\u2013','-').replace('\u2014','-')
    powers={0x2070:'0',0x00b9:'1',0x00b2:'2',0x00b3:'3',0x2074:'4',0x2075:'5',0x2076:'6',0x2077:'7',0x2078:'8',0x2079:'9',0x207a:'+',0x207b:'-'}
    return re.sub('10(['+''.join(chr(c) for c in powers)+']+)',lambda m:'10^'+m.group(1).translate(powers),text)


def prepare_fonts(text: str, font_source: Path):
    """Subset first, then instantiate 400/600 weight; retain license separately."""
    assets = ROOT / 'assets' / 'fonts'
    temp = ROOT / 'audit' / 'pdf_fonts';temp.mkdir(parents=True,exist_ok=True)
    characters = clean(text + '\n' + Path(__file__).read_text(encoding='utf-8')) + ''.join(chr(i) for i in range(32,127))
    meta = {'source':str(font_source),'requested_characters':len(set(characters))}
    if font_source.is_file():
        from fontTools.ttLib import TTFont as ToolsTTFont
        from fontTools import subset
        from fontTools.varLib.instancer import instantiateVariableFont
        font = ToolsTTFont(font_source)
        cmap = font.getBestCmap()
        absent=sorted({c for c in characters if ord(c)>32 and ord(c) not in cmap})
        if absent:
            raise ValueError('Source font is missing required visible characters: '+repr(absent))
        options=subset.Options();options.recalc_bounds=True
        sub=subset.Subsetter(options=options);sub.populate(text=characters);sub.subset(font)
        for name,weight in [('TPRegular',400),('TPBold',600)]:
            instantiated=instantiateVariableFont(font,{'wght':weight},inplace=False) if 'fvar' in font else font
            target=temp/(name+'.ttf');instantiated.save(target)
            pdfmetrics.registerFont(ReportlabTTFont(name,str(target)))
        meta.update(embedded=True,font='Noto Sans SC',license='assets/fonts/OFL.txt',missing_glyphs=[])
    else:
        # Portable fallback only. The hosted delivery uses the bundled font and
        # verifies rendered Chinese glyphs rather than relying on this fallback.
        pdfmetrics.registerFont(UnicodeCIDFont('STSong-Light'))
        pdfmetrics.registerFontFamily('STSong-Light',normal='STSong-Light',bold='STSong-Light',italic='STSong-Light',boldItalic='STSong-Light')
        meta.update(embedded=False,font='STSong-Light',warning='CID fallback; external viewer CJK support must be checked')
        return 'STSong-Light','STSong-Light',meta
    pdfmetrics.registerFontFamily('TPRegular',normal='TPRegular',bold='TPBold',italic='TPRegular',boldItalic='TPBold')
    return 'TPRegular','TPBold',meta


def inline(text):
    text=clean(text)
    # Preserve readable link labels and printable targets; do not expose any
    # transient signed URLs or renderer-specific citation tokens.
    text=re.sub(r'\[([^\]]+)\]\(([^)]+)\)',lambda m:m.group(1)+' ('+m.group(2)+')',text)
    text=html.escape(text)
    text=re.sub(r'\*\*(.+?)\*\*',r'<b>\1</b>',text)
    text=re.sub(r'`([^`]+)`',r'<font color="#0D6269">\1</font>',text)
    return text


def styles(regular,bold):
    return {
        'body':ParagraphStyle('TPBody',fontName=regular,fontSize=10.5,leading=16,textColor=INK,spaceAfter=7,
                              wordWrap='CJK',splitLongWords=True,allowWidows=0,allowOrphans=0),
        'small':ParagraphStyle('TPSmall',fontName=regular,fontSize=8.5,leading=12.5,textColor=MUTED,spaceAfter=6,
                               wordWrap='CJK',splitLongWords=True),
        'h2':ParagraphStyle('TPH2',fontName=bold,fontSize=16,leading=22,textColor=NAVY,spaceBefore=12,spaceAfter=9,
                            wordWrap='CJK',keepWithNext=True),
        'h3':ParagraphStyle('TPH3',fontName=bold,fontSize=12.5,leading=18,textColor=TEAL,spaceBefore=9,spaceAfter=6,
                            wordWrap='CJK',keepWithNext=True),
        'h4':ParagraphStyle('TPH4',fontName=bold,fontSize=11,leading=16,textColor=INK,spaceBefore=7,spaceAfter=5,
                            wordWrap='CJK',keepWithNext=True),
        'code':ParagraphStyle('TPCode',fontName=regular,fontSize=8.3,leading=12,textColor=INK,backColor=PALE,
                              borderPadding=8,spaceBefore=4,spaceAfter=9,wordWrap='CJK',splitLongWords=True),
        'cell':ParagraphStyle('TPCell',fontName=regular,fontSize=8.3,leading=11.7,textColor=INK,wordWrap='CJK',splitLongWords=True),
        'header':ParagraphStyle('TPHeader',fontName=bold,fontSize=8.6,leading=12,textColor=colors.white,wordWrap='CJK',splitLongWords=True),
        'cover':ParagraphStyle('TPCover',fontName=bold,fontSize=27,leading=38,textColor=NAVY,spaceAfter=14,wordWrap='CJK'),
        'subtitle':ParagraphStyle('TPSubtitle',fontName=regular,fontSize=15,leading=23,textColor=TEAL,spaceAfter=16,wordWrap='CJK'),
        'toc0':ParagraphStyle('TPTOC0',fontName=bold,fontSize=11,leading=17,textColor=INK,spaceBefore=5,leftIndent=0,firstLineIndent=0),
        'toc1':ParagraphStyle('TPTOC1',fontName=regular,fontSize=9.5,leading=14,textColor=MUTED,leftIndent=12,firstLineIndent=0),
    }


def char_units(text):
    return sum(1.8 if ord(c)>255 else 1.0 for c in re.sub(r'[*`]', '',text))


def make_table(lines,sty):
    rows=[[s.strip() for s in line.strip().strip('|').split('|')] for line in lines]
    rows=[r for r in rows if not all(re.fullmatch(r':?-{2,}:?',s.replace(' ','')) for s in r)]
    n=len(rows[0]);rows=[(r+['']*n)[:n] for r in rows]
    weights=[]
    for column in range(n):
        lengths=sorted(char_units(r[column]) for r in rows[1:]) or [8]
        typical=lengths[int(.75*(len(lengths)-1))]
        weights.append(max(6,min(36,max(char_units(rows[0][column])*.8,typical*.68))))
    # Give exact numbers and short identifiers enough room to stay readable.
    # Remaining columns retain the original content-weighted allocation.
    minimum=[]
    for column in range(n):
        header=re.sub(r'[*`]', '',clean(rows[0][column]))
        header_width=pdfmetrics.stringWidth(header,sty['header'].fontName,sty['header'].fontSize)+11
        floor=header_width if header_width<=72 else 44
        for row in rows[1:]:
            value=re.sub(r'[*`]', '',clean(row[column]))
            atomic=(re.fullmatch(r'[+-]?\d[\d,]*(?:\.\d+)?(?:[eE][+-]?\d+)?%?',value)
                    or re.fullmatch(r'[A-Za-z_][A-Za-z0-9_ =./-]*',value)
                    or re.fullmatch(r'TabM式 K=\d+',value))
            if atomic:
                needed=pdfmetrics.stringWidth(value,sty['cell'].fontName,sty['cell'].fontSize)+11
                if needed<=115:floor=max(floor,needed)
        minimum.append(floor)
    if sum(minimum)>BODY_WIDTH:
        minimum=[x*BODY_WIDTH/sum(minimum) for x in minimum]
    widths=[0.0]*n;pending=set(range(n));remaining=BODY_WIDTH
    while pending:
        total=sum(weights[c] for c in pending)
        fixed=[c for c in pending if remaining*weights[c]/total<minimum[c]]
        if not fixed:
            for c in pending:widths[c]=remaining*weights[c]/total
            break
        for c in fixed:
            widths[c]=minimum[c];remaining-=widths[c];pending.remove(c)
    formatted=[]
    for i,row in enumerate(rows):
        style=sty['header'] if i==0 else sty['cell']
        cells=[]
        for column,value in enumerate(row):
            markup=inline(value)
            plain=re.sub(r'[*`]', '',clean(value))
            if pdfmetrics.stringWidth(plain,style.fontName,style.fontSize)>widths[column]-10:
                # CJK paragraph wrapping may split an exponent or Top20 label.
                # Use a natural break immediately before those short tokens.
                markup=re.sub(r'(?<=[\u4e00-\u9fff；，])((?:Top\d+)|(?:\d+(?:\.\d+)?×10\^[+-]?\d+))',r'<br/>\1',markup)
            cells.append(Paragraph(markup,style))
        formatted.append(cells)
    t=LongTable(formatted,colWidths=widths,repeatRows=1,hAlign='LEFT',splitByRow=1,splitInRow=1)
    commands=[('BACKGROUND',(0,0),(-1,0),NAVY),('VALIGN',(0,0),(-1,-1),'TOP'),
              ('LEFTPADDING',(0,0),(-1,-1),5),('RIGHTPADDING',(0,0),(-1,-1),5),
              ('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5),
              ('LINEBELOW',(0,0),(-1,0),.6,NAVY),('LINEBELOW',(0,1),(-1,-1),.25,LINE)]
    for i in range(1,len(rows)):
        if i%2==0:commands.append(('BACKGROUND',(0,i),(-1,i),PALE))
    t.setStyle(TableStyle(commands))
    lead=Spacer(1,4);lead.keepWithNext=True
    return [lead,t,Spacer(1,10)]


class SummaryBars(Flowable):
    """Precise data chart, drawn directly from the saved primary result CSV."""
    def __init__(self,regular,bold):
        super().__init__();self.width=BODY_WIDTH;self.height=238
        self.regular,self.bold=regular,bold
        self.rows=[]
        guarded=ROOT/'results/constant_guard/main_comparison.csv'
        self.is_guard=guarded.is_file()
        path=guarded if self.is_guard else ROOT/'results/main_comparison.csv'
        self.source=str(path.relative_to(ROOT))
        if path.is_file():
            with path.open(encoding='utf-8') as f:
                records=list(csv.DictReader(f))
            order=['plain_mlp','symmetric_mlp','tabm1','tabm4','tabm8','tabm16','independent_ensemble','hgb']
            labels=['普通MLP','对称MLP','TabM式 K=1','TabM式 K=4','TabM式 K=8','TabM式 K=16','独立MLP集成','HGB']
            if self.is_guard:
                order=['original_tabm8',*order];labels=['原TabM8（同池）',*labels]
            for name,label in zip(order,labels):
                values=[r for r in records if r['family']=='coordination' and r['regime']=='B' and r['method']==name]
                if len(values)==1:self.rows.append((name,label,float(values[0]['expected_net_per_user'])))
    def draw(self):
        canvas=self.canv
        canvas.setFont(self.bold,11);canvas.setFillColor(NAVY)
        canvas.drawString(0,self.height-13,'事后修复补充：时间协调 / 新事件 B' if self.is_guard else '原V1主分析：时间协调 / 留出好友对 B')
        if not self.rows:return
        canvas.setFont(self.regular,8.5);canvas.setFillColor(MUTED)
        canvas.drawString(0,self.height-29,'期望净效用 / 用户机会。同一候选池，原模型与策略固定；同一模拟世界。' if self.is_guard else '期望净效用 / 用户机会。保留冻结运行数值，缺陷与补充研究另列。')
        left,right=106,self.width-60
        minimum=min(0,min(x[2] for x in self.rows));maximum=max(x[2] for x in self.rows)*1.12
        spread=max(maximum-minimum,1e-8)
        def xpos(value):return left+(value-minimum)/spread*(right-left)
        zero=xpos(0);top=self.height-49
        canvas.setStrokeColor(LINE);canvas.setLineWidth(.4);canvas.line(zero,23,zero,top+4)
        for i,(name,label,value) in enumerate(self.rows):
            y=top-i*19
            canvas.setFillColor(INK);canvas.setFont(self.regular,8.7);canvas.drawString(0,y+2,label)
            end=xpos(value)
            canvas.setFillColor(TEAL if name.startswith('tabm') else colors.HexColor('#8FA7B8'))
            canvas.rect(min(zero,end),y,max(abs(end-zero),.3),11,stroke=0,fill=1)
            canvas.setFillColor(INK);canvas.setFont(self.regular,8.5);canvas.drawString(right+7,y+1,f'{value:.5f}')
        canvas.setFont(self.regular,7.7);canvas.setFillColor(MUTED)
        canvas.drawString(0,13,'guard在V1缺陷发现后实施，不替代原主分析；不是独立世界或真实用户效果。' if self.is_guard else 'V1已发现训练覆盖和恒定列处理缺陷；图中差异不能作为纯架构收益证据。')
        canvas.drawString(0,2,'来源：'+self.source+'。')


class ResearchDoc(BaseDocTemplate):
    def __init__(self,path,title,regular,bold,metadata):
        super().__init__(str(path),pagesize=A4,leftMargin=MARGIN_L,rightMargin=MARGIN_R,
                         topMargin=19*mm,bottomMargin=18*mm,title=title,author='TogetherPlay Research',
                         pageCompression=1,allowSplitting=1)
        self.display_title=title;self.regular=regular;self.bold=bold;self.metadata=metadata
        frame=Frame(MARGIN_L,18*mm,BODY_WIDTH,PAGE_H-37*mm,id='body',leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)
        self.addPageTemplates(PageTemplate(id='all',frames=frame,onPage=self.decorate))
    def decorate(self,canvas,doc):
        canvas.saveState()
        if doc.page==1:
            canvas.setFillColor(TEAL);canvas.rect(0,PAGE_H-9*mm,PAGE_W,9*mm,stroke=0,fill=1)
        else:
            canvas.setFont(self.regular,8);canvas.setFillColor(MUTED)
            canvas.drawString(MARGIN_L,PAGE_H-11*mm,'一起玩什么 | CPU重建研究')
            canvas.setStrokeColor(LINE);canvas.setLineWidth(.35)
            canvas.line(MARGIN_L,PAGE_H-14*mm,PAGE_W-MARGIN_R,PAGE_H-14*mm)
        canvas.setStrokeColor(LINE);canvas.line(MARGIN_L,13*mm,PAGE_W-MARGIN_R,13*mm)
        canvas.setFont(self.regular,7.7);canvas.setFillColor(MUTED)
        canvas.drawString(MARGIN_L,8.4*mm,'数据、模拟假设、方法与实际核验分别陈述')
        canvas.drawRightString(PAGE_W-MARGIN_R,8.4*mm,f'{doc.page}')
        canvas.restoreState()
    def beforeDocument(self):
        self.heading_counter=0
    def afterFlowable(self,flowable):
        if self.page == 1:
            return
        if isinstance(flowable,Paragraph) and flowable.style.name in ['TPH2','TPH3']:
            level=0 if flowable.style.name=='TPH2' else 1
            text=flowable.getPlainText();self.heading_counter+=1
            key='section-'+str(self.heading_counter)
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(text,key,level=level,closed=True)
            self.notify('TOCEntry',(level,text,self.page,key))


def parse_markdown(lines,sty):
    flow=[];i=0;paragraph=[]
    def flush():
        if paragraph:
            text=' '.join(paragraph).strip();paragraph.clear()
            if text:flow.append(Paragraph(inline(text),sty['small'] if text.startswith('证据：') else sty['body']))
    while i<len(lines):
        line=lines[i].rstrip()
        if not line.strip():flush();i+=1;continue
        if line.startswith('```'):
            flush();i+=1;block=[]
            while i<len(lines) and not lines[i].startswith('```'):
                block.append(lines[i]);i+=1
            code='<br/>'.join(html.escape(clean(s)).replace('  ','&#160;&#160;') for s in block)
            flow.append(Paragraph(code,sty['code']));i+=1;continue
        if line.startswith('|'):
            flush();block=[]
            while i<len(lines) and lines[i].startswith('|'):
                block.append(lines[i]);i+=1
            flow.extend(make_table(block,sty));continue
        match=re.match(r'^(#{1,4})\s+(.+)',line)
        if match:
            flush();level=len(match.group(1));name='h2' if level<=2 else 'h3' if level==3 else 'h4'
            # keepWithNext already joins headings to the following content.
            # An intervening CondPageBreak would sever adjacent heading chains.
            flow.append(Paragraph(inline(match.group(2)),sty[name]));i+=1;continue
        if re.match(r'^\s*[-*]\s+',line):
            flush();text=re.sub(r'^\s*[-*]\s+','- ',line)
            flow.append(Paragraph(inline(text),sty['body']));i+=1;continue
        paragraph.append(line);i+=1
    flush();return flow


def render(source:Path,regular,bold,sty,add_chart:bool):
    text=source.read_text(encoding='utf-8');lines=text.splitlines()
    first=next(i for i,x in enumerate(lines) if x.strip())
    title=lines.pop(first).lstrip('#').strip();subtitle='可检查的代码、模型、结果与复现证据'
    nonempty=[i for i,x in enumerate(lines) if x.strip()]
    if source.name=='TECHNICAL_REPORT_zh.md' and nonempty and lines[nonempty[0]].startswith('## ') and not re.match(r'##\s+\d',lines[nonempty[0]]):
        subtitle=lines.pop(nonempty[0])[3:]
    metadata=''
    for i,line in enumerate(lines):
        if line.startswith(('版本：','任务日期：','日期：')):
            metadata=line;lines.pop(i);break
    cover_notes={
        'HISTORICAL_REPRODUCTION_zh.md':'按实际附件、来源哈希、保存结果复算和检查点回放分别判断历史恢复程度。缺失原件与本次新建成果明确区分。',
        'REPRODUCTION_GUIDE_zh.md':'从文件核验、检查点回放到单配置重训和新目录恢复，按实际公开入口操作。V1与guard补充研究使用独立结果和证据。',
        'ACCEPTANCE_REPORT_zh.md':'逐项说明附件认证、历史恢复、新实验、事后修复、跨目录恢复与实际交付状态。未完成项目保留明确边界。',
    }
    cover_note=cover_notes.get(source.name,'真实好友与拥有数据支撑候选；共同参与和体验由独立模拟器产生。原V1已发现训练覆盖和恒定列处理缺陷，冻结结果、事后诊断及补充修复分别陈述。')
    output=source.with_suffix('.pdf')
    doc=ResearchDoc(output,title,regular,bold,metadata)
    story=[Spacer(1,28*mm),Paragraph(inline(title),sty['cover']),Paragraph(inline(subtitle),sty['subtitle']),
           HRFlowable(width='100%',thickness=1.2,color=TEAL),Spacer(1,7*mm),Paragraph(inline(metadata),sty['small']),Spacer(1,7*mm),
           Paragraph(cover_note,sty['body'])]
    if add_chart:story.extend([Spacer(1,10*mm),SummaryBars(regular,bold)])
    else:story.extend([Spacer(1,16*mm),Paragraph('建议阅读顺序',sty['h3']),
        Paragraph('文件完整性 → 检查点回放 → 独立指标复算 → 单配置重训 → 完整搜索重跑。各层证据分别核验。',sty['body'])])
    story.extend([PageBreak(),Paragraph('阅读导航',ParagraphStyle('Navigation',parent=sty['h2'])),Spacer(1,6)])
    toc=TableOfContents();toc.levelStyles=[sty['toc0'],sty['toc1']];story.extend([toc,PageBreak()])
    story.extend(parse_markdown(lines,sty))
    doc.multiBuild(story)
    from pypdf import PdfReader
    reader=PdfReader(output)
    extracted=[page.extract_text() or '' for page in reader.pages]
    return {'source':str(source.relative_to(ROOT)),'pdf':str(output.relative_to(ROOT)),
            'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
            'pages':len(reader.pages),'bytes':output.stat().st_size,
            'sha256':hashlib.sha256(output.read_bytes()).hexdigest(),
            'pages_with_text':sum(bool(x.strip()) for x in extracted),
            'contains_project_title':any('一起玩什么' in x for x in extracted),
            'visual_qa_status':'PENDING: page PNGs still require visual inspection'}


def main(args):
    sources=[p if p.is_absolute() else ROOT/p for p in args.inputs]
    for p in sources:
        if not p.is_file():raise FileNotFoundError(p)
    texts='\n'.join(p.read_text(encoding='utf-8') for p in sources)
    font_source=args.font if args.font.is_absolute() else ROOT/args.font
    regular,bold,font_meta=prepare_fonts(texts,font_source);sty=styles(regular,bold)
    results=[]
    for p in sources:
        item=render(p,regular,bold,sty,p.name=='TECHNICAL_REPORT_zh.md');results.append(item)
        print(json.dumps(item,ensure_ascii=False),flush=True)
    if args.render:
        renderer=None
        for candidate in [shutil.which('pdftoppm'),'/usr/bin/pdftoppm','/usr/local/bin/pdftoppm']:
            if candidate and Path(candidate).is_file():
                check=subprocess.run([candidate,'-v'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=False)
                if check.returncode==0:
                    renderer=candidate;break
        if not renderer:raise RuntimeError('A working pdftoppm is required for rendered visual QA')
        for item in results:
            pdf=ROOT/item['pdf'];folder=ROOT/'audit'/'pdf_render'/pdf.stem;folder.mkdir(parents=True,exist_ok=True)
            # Remove only generated page images so a shorter rerender cannot
            # leave stale pages in the contact sheets or delivery manifest.
            for stale in folder.glob('page-*.png'):stale.unlink()
            subprocess.run([renderer,'-png','-scale-to',str(args.scale),str(pdf),str(folder/'page')],check=True)
            item['rendered_pngs']=[str(p.relative_to(ROOT)) for p in sorted(folder.glob('page-*.png'))]
    manifest={'fonts':font_meta,'reports':results,'visual_review_passed':False,
              'note':'Text extraction and successful rendering do not replace visual layout inspection.'}
    target=ROOT/'audit'/'pdf_layout_generation.json';target.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',nargs='+',type=Path,default=[Path('reports/TECHNICAL_REPORT_zh.md'),Path('reports/HISTORICAL_REPRODUCTION_zh.md'),Path('reports/FRONTIER_VALIDATION_zh.md'),Path('reports/REPRODUCTION_GUIDE_zh.md'),Path('reports/ACCEPTANCE_REPORT_zh.md')])
    p.add_argument('--font',type=Path,default=Path('assets/fonts/NotoSansSC.ttf'))
    p.add_argument('--render',action='store_true')
    p.add_argument('--scale',type=int,default=1300)
    main(p.parse_args())

# 生成 PDF 技术报告
