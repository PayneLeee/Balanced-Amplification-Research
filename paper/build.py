"""用同一份中文底稿生成 LaTeX 和 Word。在 paper 目录执行 python build.py。"""
import os,re
from pathlib import Path
from docx import Document
from docx.shared import Mm,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
os.chdir(Path(__file__).resolve().parent)
pages=[p.strip().splitlines() for p in re.split(r'^%% *$',Path('paper.txt').read_text(encoding='utf-8-sig'),flags=re.M)]
assert len(pages)==6 and all(p.count('||')==2 for p in pages)
def blocks(lines):
    i=0
    while i<len(lines):
        line=lines[i];i+=1
        if line.startswith('|') and line!='||':
            rows=[line[1:].split('|')]
            while i<len(lines) and lines[i].startswith('|') and lines[i]!='||':
                rows.append(lines[i][1:].split('|'));i+=1
            yield '|',rows
        elif line=='||':yield '||',''
        elif line.startswith('!'):yield line[:2],line[3:]
        elif line[0] in '=:#$@~':yield tuple(line.split(' ',1))
        else:yield 'body',line
def escape(t):
    for k,v in [('%',r'\%'),('&',r'\&'),('−',r'\ensuremath{-}'),('π₀.₅',r'$\pi_{0.5}$'),('10⁻¹⁴',r'$10^{-14}$'),('°',r'$^\circ$'),('³',r'$^3$'),('×',r'$\times$')]:
        t=t.replace(k,v)
    return t
maths=iter([r'\tau\,dE/dt = -E+[R+u]_+',r'\tau\,dI/dt = -I+[R+0.25u]_+',r'H_{\rm BA}(s)=\frac{0.06s+3.52}{(0.06s+1)(0.06s+1.16)}',r'H_{\rm IIR2}(s)=\frac{196}{s^2+23.8s+196}'])
out=[r"""\documentclass[UTF8,fontset=windows,10pt,a4paper]{ctexart}
\usepackage[left=18mm,right=18mm,top=15mm,bottom=15mm]{geometry}
\usepackage{graphicx,booktabs,xcolor,amsmath}
\definecolor{navy}{HTML}{14364D}
\definecolor{teal}{HTML}{086D70}
\definecolor{ink}{HTML}{1A2931}
\definecolor{rust}{HTML}{A9421A}
\renewcommand{\baselinestretch}{1}
\newcommand{\sz}[2]{\fontsize{#1pt}{#2pt}\selectfont}
\setlength{\parindent}{0pt}
\setlength{\parskip}{0pt}
\pagestyle{empty}
\raggedbottom
\begin{document}
\color{ink}\emergencystretch=2em"""]
add=out.append
for n,page in enumerate(pages,1):
    if n>1:add(r'\newpage')
    add(r'{\sffamily\heiti\color{teal}\sz{9}{12}神经与认知计算 \quad 2026\hfill 运动反转与机器人控制\qquad 0%d\enspace/\enspace 06\par\kern3pt\hrule height .7pt}\vspace{9pt}'%n)
    col=0
    for k,v in blocks(page):
        if k=='||':
            if col:add(r'\end{minipage}\hfill%')
            col+=1
            add(r'\noindent\begin{minipage}[t]{.479\linewidth}\vspace{0pt}\setlength{\parindent}{0pt}')
        elif k=='|':
            add(r'{\sz{9.4}{12.7}\renewcommand{\arraystretch}{1.08}\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrr@{}}\toprule')
            for j,row in enumerate(v):
                add(' & '.join([r'\textcolor{teal}{\heiti '+escape(t)+'}' if not j else escape(t) for t in row])+r'\\')
                if not j:add(r'\midrule')
            add(r'\bottomrule\end{tabular*}\par}\vspace{4pt}')
        elif k=='$':
            add(r'{\centering\sz{10.5}{14}\color{navy}$\displaystyle '+next(maths)+r'$\par}\vspace{4pt}')
        elif k.startswith('!'):
            add(r'\noindent\includegraphics[width=\linewidth]{fig'+k[1]+r'.pdf}\par\kern4pt{\color{navy}\sz{9.5}{13.6}'+escape(v)+r'\par}\vspace{9pt}')
        else:
            st={'#':('20.3','28','navy',6),'=':('12.6','17','teal',6),':':('10.5','16','teal',11),'##':('16','22','navy',7),'###':('12','17','teal',4),'@':('10','13','rust',4),'~':('9.1','11.6','navy',3)}
            default=[('11.4','18','ink',6),('10.8','16.8','ink',5),('10.7','16.7','ink',5),('10.7','16.6','ink',5),('10.9','17','ink',5),('11','17.8','ink',5)][n-1]
            a,b,c,d=st.get(k,default)
            if k=='###':add(r'\vspace{2pt}')
            f=r'\heiti\sffamily ' if k in ('#','##','###',':','@','=') else ''
            add(r'{\sz{'+a+'}{'+b+r'}\color{'+c+'}'+f+escape(v)+r'\par}\vspace{'+str(d)+'pt}')
    add(r'\end{minipage}\par')
    if n==1:
        add(r"""\vspace{15pt}{\color{teal}\hrule height .7pt}\vspace{9pt}
\noindent\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lll@{}}
\heiti\color{teal}方向判断 &\heiti\color{teal}动作修正 &\heiti\color{teal}任务完成\\[4pt]
\sz{10.5}{15}延迟、误报与漏报 &\sz{10.5}{15}末端过冲与跟踪误差 &\sz{10.5}{15}抓取并放入篮中的次数
\end{tabular*}""")
add(r'\end{document}')
Path('report.tex').write_text('\n'.join(out),encoding='utf-8')

doc=Document()
sec=doc.sections[0]
sec.page_height=Mm(297);sec.page_width=Mm(210)
sec.left_margin=sec.right_margin=Mm(20)
sec.top_margin=Mm(19);sec.bottom_margin=Mm(17)
sec.header_distance=Mm(9);sec.footer_distance=Mm(8)
doc.core_properties.title=pages[0][0][2:];doc.core_properties.author='神经与认知计算课程项目组'
navy='14364D';teal='086D70';ink='1A2931';rust='A9421A'
def put(p,t,size,line,color=ink,bold=False,before=0,after=3,align=0):
    f=p.paragraph_format;f.space_before=Pt(before);f.space_after=Pt(after);f.line_spacing=Pt(line);p.alignment=align
    f.widow_control=False
    snap=OxmlElement('w:snapToGrid');snap.set(qn('w:val'),'0');p._p.get_or_add_pPr().append(snap)
    r=p.add_run(t);r.font.name='Calibri';r.font.bold=bold;r.font.size=Pt(size);r.font.color.rgb=RGBColor.from_string(color)
    r._element.rPr.rFonts.set(qn('w:eastAsia'),'微软雅黑' if bold else '宋体')
    return p
put(sec.header.paragraphs[0],'神经与认知计算    /    2026                                          运动反转与机器人控制',9,13,teal,True)
fp=put(sec.footer.paragraphs[0],'平衡放大与运动反转       /       ',9,12,navy,False,0,0,2)
field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');fp._p.append(field)
for n,page in enumerate(pages,1):
    for j,(k,v) in enumerate(blocks(page)):
        if k=='||':continue
        if k=='|':
            table=doc.add_table(rows=len(v),cols=4);table.autofit=False
            for i,row in enumerate(v):
                for m,t in enumerate(row):
                    cell=table.cell(i,m)
                    sh=OxmlElement('w:shd');sh.set(qn('w:fill'),navy if not i else ('EDF4F5' if i%2 else 'FAFCFC'));cell._tc.get_or_add_tcPr().append(sh)
                    put(cell.paragraphs[0],t,9.5,13.6,'FFFFFF' if not i else navy,not i,0,0,1)
            continue
        if k.startswith('!'):
            p=doc.add_paragraph();p.alignment=1;p.paragraph_format.space_after=Pt(2);p.paragraph_format.line_spacing=1.0
            p.add_run().add_picture('fig'+k[1]+'.png',width=Mm(159))
            k='caption'
        st={'#':(19.3,32,navy,True,10,5),'=':(12,18,teal,True,0,8),':':(10,18,teal,True,0,9),'##':(15.5,23,navy,True,2,6),'###':(11.5,17,teal,True,3,3),'@':(10,15,rust,True,2,2),'~':(9,11,navy,False,0,2),'$':(10.5,15,navy,False,0,1,1),'caption':(9.5,13,navy,False,0,5)}
        default=[(11,17,ink,False,0,5),(10.5,16.2),(10.5,16.4),(10.5,15.1),(10.5,16.2),(10.5,15.8)][n-1]
        style={'#':'Title','##':'Heading 1','###':'Heading 2'}.get(k,'Normal')
        p=put(doc.add_paragraph(style=style),v,*st.get(k,default))
        if k=='body' and j>0 and page[j-1].startswith('|') and page[j-1]!='||':p.paragraph_format.space_before=Pt(5)
        if not j and n>1:p.paragraph_format.page_break_before=True
doc.save('report.docx')
