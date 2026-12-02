# -*- coding: utf-8 -*-
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN
from pptx.dml.color import RGBColor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIG = str(ROOT / "docs" / "figures")
OUT = str(ROOT / "out" / "RayPort_EL_Presentation.pptx")

NAVY = RGBColor(0x1F, 0x38, 0x64)
GREY = RGBColor(0x44, 0x44, 0x44)
GREEN = RGBColor(0x1E, 0x6B, 0x3A)
RED = RGBColor(0x9C, 0x1B, 0x1B)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]

def add_title_slide(title, subtitle):
    slide = prs.slides.add_slide(BLANK)
    tb = slide.shapes.add_textbox(Inches(0.6), Inches(1.8), Inches(12.1), Inches(1.8))
    p = tb.text_frame.paragraphs[0]
    r = p.add_run(); r.text = title; r.font.size = Pt(40); r.font.bold = True; r.font.color.rgb = NAVY
    p.alignment = PP_ALIGN.CENTER
    sb = slide.shapes.add_textbox(Inches(0.6), Inches(3.8), Inches(12.1), Inches(2.2))
    tf = sb.text_frame; tf.word_wrap = True
    first = True
    for line in subtitle:
        para = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        run = para.add_run(); run.text = line; run.font.size = Pt(17); run.font.color.rgb = GREY
        para.alignment = PP_ALIGN.CENTER
    return slide

def fill_bullets(tf, items, size=13, color=None):
    first = True
    for it in items:
        if isinstance(it, tuple):
            txt, level = it
        else:
            txt, level = it, 0
        para = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        para.level = level
        run = para.add_run(); run.text = txt; run.font.size = Pt(size if level==0 else size-1)
        if color is not None:
            run.font.color.rgb = color
        para.space_after = Pt(3)

def add_paper_slide(title, subtitle, left, good, gap, note=None, figure=None):
    """One paper per slide: left = what they did/how; right-top good; right-bottom gap."""
    slide = prs.slides.add_slide(BLANK)
    tb = slide.shapes.add_textbox(Inches(0.4), Inches(0.25), Inches(12.5), Inches(0.6))
    p = tb.text_frame.paragraphs[0]
    r = p.add_run(); r.text = title; r.font.size = Pt(22); r.font.bold = True; r.font.color.rgb = NAVY
    if subtitle:
        sb = slide.shapes.add_textbox(Inches(0.4), Inches(0.8), Inches(12.5), Inches(0.35))
        p2 = sb.text_frame.paragraphs[0]
        r2 = p2.add_run(); r2.text = subtitle; r2.font.size = Pt(12); r2.font.italic = True; r2.font.color.rgb = GREY
    # left panel: what they did / how
    lb = slide.shapes.add_textbox(Inches(0.4), Inches(1.25), Inches(6.0), Inches(5.9))
    tf = lb.text_frame; tf.word_wrap = True
    h = tf.paragraphs[0]; hr = h.add_run(); hr.text = "What they did / how achieved"; hr.font.bold = True; hr.font.size = Pt(14); hr.font.color.rgb = NAVY
    fill_bullets(tf, left, size=12)
    # right top: good (learn)
    gb = slide.shapes.add_textbox(Inches(6.7), Inches(1.25), Inches(6.2), Inches(2.9))
    tf2 = gb.text_frame; tf2.word_wrap = True
    h2 = tf2.paragraphs[0]; hr2 = h2.add_run(); hr2.text = "Good \u2014 what we learn"; hr2.font.bold = True; hr2.font.size = Pt(14); hr2.font.color.rgb = GREEN
    fill_bullets(tf2, good, size=12, color=GREEN)
    # right bottom: gap (improve)
    gapb = slide.shapes.add_textbox(Inches(6.7), Inches(4.25), Inches(6.2), Inches(2.9))
    tf3 = gapb.text_frame; tf3.word_wrap = True
    h3 = tf3.paragraphs[0]; hr3 = h3.add_run(); hr3.text = "Gap / not there \u2014 what we improve"; hr3.font.bold = True; hr3.font.size = Pt(14); hr3.font.color.rgb = RED
    fill_bullets(tf3, gap, size=12, color=RED)
    if figure:
        slide.shapes.add_picture(figure, Inches(0.4), Inches(5.6), width=Inches(4.0))
    if note:
        nb = slide.shapes.add_textbox(Inches(0.4), Inches(7.0), Inches(12.5), Inches(0.4))
        p = nb.text_frame.paragraphs[0]
        r = p.add_run(); r.text = note; r.font.size = Pt(10); r.font.italic = True; r.font.color.rgb = GREY
    return slide

def add_slide(title, bullets=None, figure=None, table=None, note=None, fig_width=5.8, fig_right=True):
    slide = prs.slides.add_slide(BLANK)
    tb = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(12.3), Inches(0.7))
    p = tb.text_frame.paragraphs[0]
    r = p.add_run(); r.text = title; r.font.size = Pt(25); r.font.bold = True; r.font.color.rgb = NAVY
    if figure:
        if fig_right:
            fig_left = Inches(6.9); text_width = Inches(6.3); text_left = Inches(0.5)
        else:
            fig_left = Inches(0.5); text_width = Inches(6.3); text_left = Inches(6.9)
        slide.shapes.add_picture(figure, fig_left, Inches(1.2), width=Inches(fig_width))
    else:
        text_left = Inches(0.5); text_width = Inches(12.3)
    if bullets:
        btb = slide.shapes.add_textbox(text_left, Inches(1.2), text_width, Inches(5.5))
        tf = btb.text_frame; tf.word_wrap = True
        first = True
        for b in bullets:
            if isinstance(b, tuple):
                txt, level = b
            else:
                txt, level = b, 0
            para = tf.paragraphs[0] if first else tf.add_paragraph()
            first = False
            para.level = level
            run = para.add_run(); run.text = txt; run.font.size = Pt(16 if level==0 else 14)
            para.space_after = Pt(5)
    if table:
        rows, cols = len(table), len(table[0])
        tshape = slide.shapes.add_table(rows, cols, Inches(0.5), Inches(1.3), Inches(12.3), Inches(0.38*rows))
        tbl = tshape.table
        for i, row in enumerate(table):
            for j, val in enumerate(row):
                cell = tbl.cell(i, j)
                cell.text = str(val)
                for para in cell.text_frame.paragraphs:
                    for run in para.runs:
                        run.font.size = Pt(11)
                        if i == 0:
                            run.font.bold = True
    if note:
        nb = slide.shapes.add_textbox(Inches(0.5), Inches(6.9), Inches(12.3), Inches(0.4))
        p = nb.text_frame.paragraphs[0]
        r = p.add_run(); r.text = note; r.font.size = Pt(10); r.font.italic = True; r.font.color.rgb = GREY
    return slide

# ---------------- 0 title
add_title_slide("RayPort",
    ["Literature \u2192 gaps \u2192 what we improve",
     "The Portability Tax of Real-Time Volume Rendering",
     "",
     "Yuva T (1RV23CS301) \u00b7 Sanvi H S (1RV23CS308) \u00b7 Yadamreddy Navaneeth (1RV23CS295)",
     "CSE, RV College of Engineering, Bengaluru",
     "CS372IA PAGP \u00b7 CS373IA CGVR \u2014 Semester VII Theory EL"])

# ---------------- 1 EL shape
add_slide("1. The EL shape we are defending",
    table=[["Deliverable","Why it exists","Weight"],
           ["Working artifact (repo + demo)","30 practical hours + 50 lab marks","must exist"],
           ["Paper-shaped writeup","\u201cbased on a paper\u201d requirement","must be defensible"],
           ["Presentation (~15\u201318 min, ~15 slides)","Theory EL itself","graded live"]],
    note="Syllabus coverage claimed explicitly: CGVR III, IV, V  \u00b7  PAGP I, III, IV, V. One fused project covering both subjects.")

# ---------------- 2 motivation
add_slide("2. Research question (not just a demo)",
    bullets=[("Performance is now portable \u2014 but at what *programmer cost*?",0),
             ("Pennycook (2016) efficiency metric is routine",1),
             ("Marowka (2026): no convincing productivity\u2013portability relation exists",1),
             ("",0),
             ("We ask: does the *effort* axis transfer to a texture-bandwidth-bound,",0),
             ("deadline-constrained kernel (real-time volume rendering)?",1),
             ("",0),
             ("Two sub-questions we did not expect to be the interesting ones:",0),
             ("  1. How much of a speed-up depends on the operating point vs. what it removes?",1),
             ("  2. Does a line-count proxy rank models the same as a concept-based one?",1)])

# ---------------- section header
add_title_slide("Part A \u2014 VR / Gaussian-splatting papers",
    ["Why we did NOT do foveated 3DGS in VR (novelty check)",
     "One paper per slide: what they did \u00b7 good \u00b7 gap"])

# ---------------- paper VRSplat
add_paper_slide("VRSplat \u2014 Fast & Robust Gaussian Splatting for VR",
    "arXiv 2505.10144 \u00b7 I3D\u201925 (PACMCGIT) \u00b7 co-author: Bernhard Kerbl (3DGS author)",
    left=[("Foveated rasteriser for VR in a single GPU launch",0),
          ("72+ FPS; controlled user study (n=25)",1),
          ("How: foveated rendering of 3D Gaussians",1),
          ("Key result: foveated 3DGS feasible at VR frame rates",1)],
    good=[("Shows foveated 3DGS in VR is feasible at 72+ FPS",0),
          ("User-study methodology we can reuse for our own demo",1)],
    gap=[("Niche occupied by 3DGS's own author \u2192 we cannot beat it",0),
         ("Quest 3 has NO eye tracking \u2192 foveation closed by our hardware",1),
         ("We pivot to volume rendering instead",1)])

# ---------------- A3FR
add_paper_slide("A3FR \u2014 Agile 3DGS with Gaze-Tracked Foveated Rendering",
    "arXiv 2507.04147 \u00b7 ACM ICS\u201925",
    left=[("Gaze-tracked foveated 3DGS",0),
          ("Parallelised tracking; up to 2\u00d7 latency reduction",1)],
    good=[("Demonstrates gaze-tracked foveation pipeline",0),
          ("Latency-reduction metric (2\u00d7) we can cite as benchmark",1)],
    gap=[("Requires eye tracking \u2192 unavailable on Quest 3",0),
         ("Also saturated niche; nothing new for us to add",1)])

# ---------------- VR-Splatting
add_paper_slide("VR-Splatting \u2014 Foveated Radiance Field Rendering",
    "arXiv 2410.17932 \u00b7 ACM (2024/25)",
    left=[("Hybrid peripheral-GS + foveal neural points",0),
          ("User study included",1)],
    good=[("Hybrid representation idea (peripheral vs foveal) is elegant",0)],
    gap=[("Again needs eye tracking",0),
         ("We cannot run the foveal path on Quest 3",1)])

# ---------------- PowerGS
add_paper_slide("PowerGS \u2014 Display-Rendering Power Co-Optimisation in XR",
    "arXiv 2509.21702 \u00b7 SIGGRAPH Asia\u201925",
    left=[("Joint render + display power minimisation for 3DGS in XR",0),
          ("Includes foveation",1)],
    good=[("Power/energy as a first-class metric \u2014 PAGP angle we adopt",0)],
    gap=[("XR-specific, power-focused; not our kernel class",0),
         ("We instead measure throughput vs. measured roofline",1)])

# ---------------- EyeNavGS
add_paper_slide("EyeNavGS \u2014 6-DoF Head+Gaze Navigation",
    "arXiv 2506.02380 \u00b7 ACM MM\u201925",
    left=[("6-DoF head+gaze navigation dataset",0),
          ("46 participants, 12 3DGS scenes, Quest Pro, open SIBR viewer fork",1)],
    good=[("Open dataset + viewer fork = reproducible baseline",0),
          ("Quest Pro (has eye tracking) confirms why they chose it, not Quest 3",1)],
    gap=[("Dataset is 3DGS scenes, not volume data",0),
         ("Our data is scalar volumes \u2192 different regime",1)])

# ---------------- Beyond Monoscopic
add_paper_slide("Beyond Monoscopic Viewing",
    "arXiv 2609.38525 \u00b7 2026",
    left=[("Shows PSNR/SSIM/LPIPS *fail* to predict stereo 3DGS quality in an HMD",0)],
    good=[("Cautionary result: image metrics \u2260 perceptual quality",0),
          ("Motivates our own 'report image-error budget' discipline",1)],
    gap=[("About 3DGS perceptual metrics, not volume rendering",0),
         ("We still report PSNR but pair it with exactness (max diff 0)",1)])

# ---------------- Super-Gaussian
add_paper_slide("Super-Gaussian \u2014 Volumetric Visualisation + Editing in VR",
    "IEEE VIS\u201926 \u00b7 arXiv 2608.04475",
    left=[("GS-based volumetric visualisation and editing in VR",0)],
    good=[("Confirms volumetric VR viz is a live, occupied niche",0)],
    gap=[("Closes 'Idea E / OctreeVR' for us",0),
         ("We avoid competing; stay on classical grid + portability",1)])

# ---------------- Hybrid Foveated PT
add_paper_slide("Hybrid Foveated Path Tracing + Peripheral Gaussians",
    "IEEE VR\u201926 \u00b7 arXiv 2601.22026",
    left=[("Foveated path tracing + peripheral Gaussians for immersive anatomy",0)],
    good=[("Combines high-quality foveal + cheap peripheral \u2014 design pattern",0)],
    gap=[("Anatomy/medical, foveated PT \u2014 out of our scope",0),
         ("Reinforces: don't enter foveated rendering race",1)])

# ---------------- VR papers comparison table
add_slide("VR / 3DGS papers \u2014 comparison (table)",
    table=[["Paper","Method","Hardware","Needs eye tracking?","Our takeaway"],
           ["VRSplat","Foveated rasteriser, single GPU launch","VR HMD","Yes (foveated)","Niche saturated; can't beat Kerbl"],
           ["A3FR","Gaze-tracked foveated 3DGS","VR HMD","Yes","Latency \u22122\u00d7; not for Quest 3"],
           ["VR-Splatting","Peripheral GS + foveal neural points","VR HMD","Yes","Hybrid rep idea only"],
           ["PowerGS","Render+display power co-opt","XR","Yes","Energy metric we adopt"],
           ["EyeNavGS","6-DoF nav dataset + SIBR fork","Quest Pro","Yes","Open data; why Quest Pro not 3"],
           ["Beyond Monoscopic","PSNR/SSIM/LPIPS fail for stereo","HMD","n/a","Image metrics \u2260 perception"],
           ["Super-Gaussian","Volumetric viz + editing in VR","VR","n/a","Closes our Idea E"],
           ["Hybrid Foveated PT","Foveated PT + peripheral GS","VR","Yes","Don't enter foveated race"]])

# ---------------- section B
add_title_slide("Part B \u2014 Volume rendering / ESS papers",
    ["Existing empty-space-skipping & volume work",
     "One paper per slide: what they did \u00b7 good \u00b7 gap"])

# ---------------- Zellmann
add_paper_slide("Zellmann \u2014 k-d trees, BVHs, uniform grids",
    "Comparing acceleration structures for volume rendering",
    left=[("Compares k-d trees, BVHs, uniform grids for empty-space skipping",0),
          ("Asks whether a build-vs-render trade-off exists",1)],
    good=[("Systematic comparison methodology we mirror",0),
          ("Build-vs-render trade-off framing we adopt",1)],
    gap=[("Does not ask which survives *porting* across models/microarchitectures",0),
         ("No programmer-effort dimension",1)])

# ---------------- Rauter
add_paper_slide("Rauter et al. \u2014 Volumetric Distance Maps (fastest known)",
    "Establishes distance maps as fastest ESS technique; rebuild cost \u221230\u00d7",
    left=[("Volumetric distance maps = currently fastest ESS",0),
          ("Cuts rebuild cost up to 30\u00d7 when transfer function changes",1),
          ("Key result: distance maps beat octree; rebuild is the bottleneck",1)],
    good=[("We implement a conservative city-block distance map (F22)",0),
          ("3.27\u00d7 / 3.48\u00d7 speed-up, bit-exact",1)],
    gap=[("Does not report portability across programming models",0),
         ("We add the portability + effort axis",1)])

# ---------------- Morrical
add_paper_slide("Morrical et al. \u2014 Hardware RT Cores for Skipping",
    "Uses RT cores for empty-space skipping",
    left=[("Uses hardware ray-tracing cores for empty-space skipping",0)],
    good=[("Shows skipping can exploit fixed-function hardware",0)],
    gap=[("RT-core-specific \u2192 not portable to CPU/SIMD/MPI",0),
         ("We focus on portable models instead",1)])

# ---------------- Zellmann 2025 NanoVDB
add_paper_slide("Zellmann et al. \u2014 NanoVDB Hierarchical Compression",
    "IEEE/... 2025 \u00b7 hierarchical compression for 3D-texture renderers",
    left=[("Hierarchical compression (NanoVDB) for 3D-texture renderers",0),
          ("Cuts memory for classical DVR",1)],
    good=[("Direct evidence the kernel is *bandwidth-bound*",0),
          ("Supports our roofline / MTPL/s framing",1)],
    gap=[("Memory-focused, not effort-focused",0),
         ("We keep classical grid; measure bandwidth demand",1)])

# ---------------- ESVR
add_paper_slide("ESVR \u2014 Jeon et al. (VIS 2026)",
    "Sparse ellipsoid primitives, 43\u2013223 FPS on RTX 3090",
    left=[("Renders sparse ellipsoid primitives at 43\u2013223 FPS (RTX 3090)",0),
          ("Up to 4 orders of magnitude compression",1)],
    good=[("Compression magnitude we cite as upper bound",0)],
    gap=[("Moves away from grid \u2192 different representation",0),
         ("We deliberately stay on the grid (portability literature rests on it)",1)])

# ---------------- OpenVDB-Gaussian
add_paper_slide("OpenVDB\u2192Gaussian Modelling \u2014 Sharma & Schmalstieg",
    "2025",
    left=[("OpenVDB-to-Gaussian modelling",0),
          ("Cuts primitive counts by up to 3 orders",1)],
    good=[("Primitive-count reduction metric",0)],
    gap=[("Again moves field toward primitives/neural",0),
         ("We keep grid; our question is portability of the classical kernel",1)])

# ---------------- Lossless-INR
add_paper_slide("Lossless-INR \u2014 Tang et al.",
    "2026",
    left=[("Bit-exact neural reconstruction",0)],
    good=[("Bit-exactness as a first-class requirement \u2014 we adopt it",0)],
    gap=[("Neural representation \u2192 not our portable-model question",0),
         ("Our exactness is algorithmic, not learned",1)])

# ---------------- Sahistan
add_paper_slide("Sahistan \u2014 Implicit Neural Volumes",
    "2026",
    left=[("Implicit neural volumes break the 3D-texture assumption of classical DVR",0)],
    good=[("Warns classical texture assumption is under pressure",0)],
    gap=[("Out of scope for our portability study",0),
         ("We note it as a threat in \u00a7threats",1)])

# ---------------- ESS papers comparison table
add_slide("Volume / ESS papers \u2014 comparison (table)",
    table=[["Paper","Technique","Key result","Gap for us"],
           ["Zellmann","k-d / BVH / uniform grid","Build-vs-render trade-off","No portability/effort axis"],
           ["Rauter 2024","Volumetric distance maps","Fastest known; rebuild \u221230\u00d7","No model/portability"],
           ["Morrical","RT cores for skipping","Fixed-fn hardware helps","Not portable to CPU/SIMD"],
           ["NanoVDB (Zellmann 2025)","Hierarchical compression","Bandwidth-bound evidence","Memory focus, not effort"],
           ["ESVR (Jeon)","Sparse ellipsoids","43\u2013223 FPS, 4 orders comp.","Abandons grid"],
           ["OpenVDB\u2192GS","VDB to Gaussians","\u22123 orders primitives","Abandons grid"],
           ["Lossless-INR","Neural recon","Bit-exact","Representation change"],
           ["Sahistan","Neural volumes","Breaks 3D-texture assumption","Threat to classical DVR"]])

# ---------------- section C
add_title_slide("Part C \u2014 Performance-portability & effort papers",
    ["Metrics, efficiency, and programmer effort",
     "One paper per slide: what they did \u00b7 good \u00b7 gap"])

# ---------------- Pennycook
add_paper_slide("Pennycook et al. \u2014 Performance Portability Metric",
    "2016",
    left=[("Defines performance portability as harmonic mean of application efficiency",0),
          ("P = (sum 1/e_i)^-1, e_i = p_i / p_i^max",1)],
    good=[("Made portability measurable \u2014 now routine",0),
          ("We use it and report Marowka's form alongside",1)],
    gap=[("Prices *hardware* portability only",0),
         ("Leaves programmer effort aside \u2192 our gap",1)])

# ---------------- Marowka
add_paper_slide("Marowka \u2014 Portability Efficiency / Productivity Gap",
    "2024/2026",
    left=[("Shows application efficiency is routinely misused",0),
          ("Proposes 'portability efficiency' immune to that misuse",1),
          ("Argues no convincing productivity\u2013portability relation exists (2026)",1)],
    good=[("We report both forms so a reviewer cannot accuse the error",0),
          ("Frames our entire contribution",1)],
    gap=[("Does not provide the relation either \u2014 that is what we build",0)])

# ---------------- Memeti delta table
add_slide("Memeti 2017 vs RayPort \u2014 the delta (table)",
    table=[["Dimension","Memeti et al. 2017","RayPort (ours)"],
           ["Benchmark","Stencil / SPEC-Rodinia microbenchmarks","Real-time graphics kernel (texture-bound DVR)"],
           ["Models","OpenCL, OpenACC, OpenMP, CUDA","CUDA, OpenACC, MPI, Numba, SIMD"],
           ["Devices","Xeon + one GPU / Xeon Phi","3 NVIDIA microarchitectures (Pascal, Turing, Ampere)"],
           ["Effort metric","% of parallelised lines (CodeStat)","Composite: LOC + concepts + hours"],
           ["Analysis","Numbers reported","Predictive model fitted & validated"],
           ["Algorithm","Fixed","Second axis: which ESS ports best"]])

# ---------------- Memeti
add_paper_slide("Memeti et al. \u2014 Productivity, Performance, Energy",
    "2017 \u00b7 OpenCL, OpenACC, OpenMP, CUDA",
    left=[("Compares 4 models on productivity, performance, energy",0),
          ("Effort = share of lines required to parallelise a kernel",1),
          ("Tool: CodeStat \u2014 % of code lines needed to parallelise",1),
          ("Key result: effort reported, never modelled predictively",1)],
    good=[("Right axis: programmer effort",0),
          ("Closest prior art \u2014 we cite first",1)],
    gap=[("HPC stencil / SPEC-Rodinia microbenchmarks only",0),
         ("Single line-count proxy; findings tabulated, not modelled",1),
         ("We extend: 3D effort, modelled, on a graphics kernel",1)])

# ---------------- Davis
add_paper_slide("Davis et al. \u2014 Taking Performance Portability Seriously",
    "2025",
    left=[("Compares seven models on performance alone",0)],
    good=[("Broad model coverage (7 models)",0)],
    gap=[("Performance only \u2014 no effort dimension",0),
         ("We add the effort axis",1)])

# ---------------- Horold
add_paper_slide("H\u00f6rold et al. \u2014 Framework Expressivity",
    "2026 (icon)",
    left=[("Proposes 'framework expressivity' as a qualitative proxy",0)],
    good=[("Qualitative expressivity is a useful complement",0)],
    gap=[("Qualitative, not measured \u2014 we make it quantitative (concepts)",0)])

# ---------------- Romeo
add_paper_slide("Romeo et al. \u2014 Directive-Based Porting",
    "2026",
    left=[("States quantifying porting effort alongside performance gain",0),
          ("would make findings more actionable",1)],
    good=[("Explicitly calls for effort quantification \u2014 our motivation",0)],
    gap=[("Does not do it \u2014 we do",0)])

# ---------------- research method
add_slide("Research method \u2014 how we did the analysis",
    bullets=[("Retrieved 20 core + 15 addendum papers LIVE from arXiv on 18 Nov 2026",0),
             ("Titles, authors, venues, IDs as returned by the API \u2014 not from memory",1),
             ("Novelty check BEFORE committing (VRSplat, A3FR, PowerGS, Super-Gaussian)",0),
             ("Q1 audit checklist applied to each candidate idea",1),
             ("Two weakeners stated plainly, not hidden (Memeti 2017, Rauter 2024)",0),
             ("",0),
             ("Grouped papers by the ROLE each plays in our paper:",0),
             ("  portability metric \u00b7 its critique \u00b7 effort \u00b7 ESS techniques \u00b7 immersive viz \u00b7 2026 primitive pivot",1),
             ("",0),
             ("Read order = numbered order; each paper tagged: what it establishes, role for us",0)])

# ---------------- gap to approach mapping
add_slide("Gap \u2192 our approach (reasoning chain)",
    table=[["Gap we found in prior work","What we do about it"],
           ["Effort only as line-count, HPC stencils, never modelled","3D effort instrument (LOC+concepts+hours) + predictive model on a graphics kernel"],
           ["No one tests which ESS survives porting","Implement octree + distance-map; compare portability across models"],
           ["Metric misuse (application efficiency)","Report both Pennycook + Marowka forms"],
           ["Clock/thermal state uncontrolled","preflight.ps1 + \u226530 reps median+IQR + measured roofline"],
           ["Image metrics \u2260 perceptual quality","Exactness (max diff 0) paired with PSNR"],
           ["Single-device claims overstated","State the single-device limit plainly in abstract & threats"]])

# ---------------- paper families table
add_slide("Paper families \u2014 what they proved vs what's missing (table)",
    table=[["Family","What they proved","What's missing (our gap)"],
           ["VR / 3DGS (VRSplat, A3FR, PowerGS)","Foveated 3DGS feasible at VR rates","Needs eye tracking; niche saturated"],
           ["Volume / ESS (Zellmann, Rauter, Morrical)","Distance maps fastest; RT cores help","Which survives porting? unmeasured"],
           ["Immersive viz (ESVR, Super-Gaussian)","Primitive/neural reps compress hugely","Abandons the grid our study rests on"],
           ["Portability (Pennycook, Marowka)","Metric exists; misuse identified","Effort stays qualitative"],
           ["Effort (Memeti)","Effort quantifiable as line share","HPC only; not modelled; no concepts/hours"]])

# ---------------- how prior work achieved (mechanisms)
add_slide("How prior work achieved its results \u2014 mechanisms",
    bullets=[("VRSplat: foveated rasteriser in a SINGLE GPU launch (foveal + peripheral)",0),
             ("Rauter: volumetric distance maps + cheap rebuild on transfer-function change (\u221230\u00d7)",0),
             ("Zellmann: k-d/BVH/uniform-grid skipping; build-vs-render trade-off",0),
             ("Morrical: fixed-function RT cores for ray skipping",0),
             ("NanoVDB: hierarchical compression \u2192 bandwidth is the bottleneck",0),
             ("ESVR/OpenVDB-GS: primitive (ellipsoid/Gaussian) representations, not grids",0),
             ("Memeti: CodeStat tool \u2014 % of lines needed to parallelise",0),
             ("Pennycook: harmonic mean of application efficiency across platforms",0),
             ("Marowka: portability efficiency \u2014 immune to the misuse",0)],
    note="We take the mechanism, keep what travels, and measure what does not.")

# ---------------- threats
add_slide("Threats to validity (stated plainly)",
    bullets=[("Single device measured \u2014 principal external-validity limitation",0),
             ("Five models specified; five exist, but OpenACC still todo",1),
             ("Three microarchitectures specified; one measured (cloud T4/P100 pending)",1),
             ("Numba within tolerance (1 LSB), not bit-identical \u2014 float64 intermediates",1),
             ("Clock locking unavailable (needs admin) \u2192 burn-in protocol instead",1),
             ("ncu unavailable \u2192 MTPL/s proxy for throughput",1),
             ("",0),
             ("We state these in the abstract and \u00a7threats; a reviewer can check them in one read",0)])

# ---------------- synthesis good
add_slide("Synthesis \u2014 what we keep vs. what we fix",
    bullets=[("Keep: exactness discipline (Lossless-INR, Beyond Monoscopic caution)",0),
             ("Keep: distance maps as fastest ESS (Rauter) \u2014 we implement conservatively",0),
             ("Keep: bandwidth-bound framing (NanoVDB evidence)",0),
             ("Keep: effort as a first-class axis (Memeti, Romeo's call)",0),
             ("Fix: effort must be 3D, not line-count (rank reversal shows why)",0),
             ("Fix: report both metric forms (Marowka)",0),
             ("Fix: control clocks/thermals or the number is worthless (F5)",0),
             ("Fix: gate runs on measured roofline, not theoretical peak",0)])

# ---------------- portability/effort papers comparison table
add_slide("Portability / effort papers \u2014 comparison (table)",
    table=[["Paper","What it does","Metric","Gap for us"],
           ["Pennycook 2016","Harmonic mean of efficiency","Application efficiency","Prices hardware only"],
           ["Marowka 2024/26","Critique + portability efficiency","Portability efficiency","No productivity relation"],
           ["Memeti 2017","4-model comparison","% parallelised lines","HPC stencils; not modelled"],
           ["Davis 2025","7-model comparison","Performance only","No effort dimension"],
           ["H\u00f6rold 2026","Framework expressivity","Qualitative proxy","Not quantitative"],
           ["Romeo 2026","Directive-based porting","Calls for effort quantif.","Does not do it"]])

# ---------------- section D
add_title_slide("Part D \u2014 Our work (RayPort)",
    ["What we built \u00b7 measured results \u00b7 contributions \u00b7 improvements"])

# ---------------- backends table
add_slide("Backends \u2014 status (table)",
    table=[["Backend","Status","Notes"],
           ["raycast_cpu","done","Scalar reference; single-threaded"],
           ["raycast_cuda","done","sm_86; shared kernel header with CPU"],
           ["raycast_mpi","done","Image-space decomp; bit-exact vs CPU"],
           ["raycast_numba","done","@cuda.jit; within 1 LSB (PSNR ~66 dB)"],
           ["raycast_simd","done","AVX2, 8-wide; bit-exact; slower (F18)"],
           ["raycast_openacc","todo","Needs NVIDIA HPC SDK on WSL2 (gate G3)"]])

# ---------------- what built
add_slide("D1. What is actually built",
    bullets=[("raycast_cpu    \u2014 done (scalar reference)",0),
             ("raycast_cuda   \u2014 done (sm_86, shared kernel header)",0),
             ("raycast_mpi    \u2014 done (image-space decomp, bit-exact)",0),
             ("raycast_numba  \u2014 done (@cuda.jit, within 1 LSB)",0),
             ("raycast_simd   \u2014 done (AVX2, 8-wide, bit-exact)",0),
             ("raycast_openacc \u2014 todo (needs NVIDIA HPC SDK on WSL2)",0),
             ("",0),
             ("ESS modes: dense, brick, octree, distance-map \u2014 all bit-exact",0)])

# ---------------- equivalence
add_slide("D2. Equivalence gate (F1)",
    bullets=[("CPU and CUDA agree to 1 LSB (87\u201389 dB PSNR)",0),
             ("Same arithmetic via shared kernels/common/raycast_kernel.hpp",1),
             ("Different accumulation order \u2192 one rounding to 8 bits",1),
             ("AVX2 written independently \u2192 agreement is evidence, not entailment",0),
             ("Numba within tolerance (PSNR ~66 dB at 64\u00b2), exact lookup counts",0),
             ("MPI reproduces reference image exactly",0),
             ("",0),
             ("Declared 1-LSB tolerance justified by measurement",0)],
             figure=str(Path(FIG) / "fig-render.png"), fig_width=5.5)

# ---------------- ess exactness
add_slide("D3. ESS exactness \u2014 two independent causes (F4)",
    bullets=[("Naive macro-cell ESS perturbs the image (PSNR 35\u201351 dB)",0),
             ("Cause 1: sample-phase decoherence (jump re-phases the march)",1),
             ("Cause 2: trilinear reach across brick boundaries",1),
             ("Phase-align alone fixes typical pixels; dilation alone fixes worst",0),
             ("Only BOTH \u2192 exact (max diff 0)",0),
             ("Exactness costs ~19% of skip benefit (2.67\u00d7 \u2192 2.17\u00d7)",0),
             ("Rule now in spec/kernel_spec.md \u00a73 for all rungs",0)])

# ---------------- ESS variants table
add_slide("ESS variants \u2014 comparison (table)",
    table=[["Variant","Mechanism","Exact?","CPU ms","CUDA ms","Speed-up"],
           ["dense","No skipping (reference)","yes (ref)","540.12","1.281","1.00\u00d7"],
           ["brick (naive)","Macro-cell skip, no fix","no (35\u201351 dB)","-","-","2.25\u00d7"],
           ["brick (exact)","Phase-align + dilate 1","yes (max diff 0)","81.61","0.484","2.65\u00d7"],
           ["octree","2-level hierarchical","yes (verified)","-","-","-"],
           ["distance-map","City-block dist. transform","yes (max diff 0)","15.36","0.326","3.48\u00d7"]],
    note="Values: 128\u00b3, fill 0.05, 512\u00b2, 512 samples. '-' = not benchmarked at this config.")

# ---------------- conditional
add_slide("D4. ESS speed-up is conditional (F3)",
    table=[["Fill","Backend","dense ms","brick ms","Speed-up"],
           ["0.05","CPU","540.12","81.61","6.62\u00d7"],
           ["0.05","CUDA","1.281","0.484","2.65\u00d7"],
           ["0.15","CPU","534.94","91.61","5.84\u00d7"],
           ["0.15","CUDA","0.692","0.338","2.05\u00d7"],
           ["0.60","CPU","32.43","34.60","0.94\u00d7"],
           ["0.60","CUDA","0.198","0.311","0.64\u00d7"]],
    note="128\u00b3 volumes, 512\u00b2, 512 samples, brick 8\u00b3, dilate 1, 30 reps. All exact (max diff 0).",
          figure=str(Path(FIG) / "fig-crossover.png"), fig_width=5.0)

# ---------------- clock
add_slide("D5. Clock state dominates the measurement (F5)",
    bullets=[("nvidia-smi -lgc requires elevation \u2014 unavailable here",0),
             ("Observed swing: P8/210 MHz idle \u2192 P0/1410 MHz after burn-in (6.7\u00d7)",0),
             ("A measurement at P8 is meaningless",0),
             ("",0),
             ("Protocol (tools/preflight.ps1):",0),
             ("1. Preflight; burn in if not P0",1),
             ("2. Discard rep 1",1),
             ("3. \u226530 reps, report median + IQR",1),
             ("4. Report SM clock band in paper",1),
             ("Our own first result was wrong by 4.75\u00d7 for this reason",0)])

# ---------------- effort instrument table
add_slide("Effort instruments \u2014 comparison (table)",
    table=[["Instrument","What it counts","Rank order (our data)"],
           ["Line count (Memeti proxy)","LOC to parallelise","AVX2 highest (misleading)"],
           ["Concept count (ours)","Distinct concepts to learn","Different order than LOC"],
           ["Hours (ours, LOGBOOK)","Productive vs blocked minutes","Pending \u2014 in progress"],
           ["Composite (ours)","LOC + concepts + hours","AVX2: most lines, 2nd-fewest concepts"]])

# ---------------- effort
add_slide("D6. Backend independence + effort (F6)",
    bullets=[("Shared header only for cpu + cuda \u2014 otherwise effort measures wiring",0),
             ("OpenACC / MPI / Numba / SIMD written in their own idiom",1),
             ("",0),
             ("Effort instrument: 3 dimensions",0),
             ("Lines of code \u00b7 concepts \u00b7 hours",1),
             ("",0),
             ("Rank reversal: AVX2 has MOST lines but 2nd-FEWEST concepts",0),
             ("A line-count proxy inverts the ordering",1),
             ("",0),
             ("Logbook (LOGBOOK.md) records productive vs blocked minutes",0)])

# ---------------- mtpl
add_slide("D7. MTPL/s and a bug it caught (F8)",
    bullets=[("ncu unusable on this Windows box (no admin counter access)",0),
             ("Adopted: count trilinear lookups per ray \u2192 MTPL/s",0),
             ("Natural throughput unit for DVR; needs no privileged counters",1),
             ("Achieved demand bandwidth = lookups \u00d7 8 B / time",1),
             ("",0),
             ("Counter found a real bug: CPU 18.67M vs CUDA 24.89M (exact 4/3)",0),
             ("CUDA counter accumulated across warm-up launches",1),
             ("Fixed by zeroing after warm-up",1)])

# ---------------- realisation
add_slide("D8. The realisation law (F11, F12)",
    bullets=[("GPU is latency-bound below ~1024\u00b2",0),
             ("7.0% of peak at 16k rays \u2192 41% at 512\u00b2 \u2192 85% at 2048\u00b2",1),
             ("ESS realisation tracks the operating point",0),
             ("1.78\u00d7 at 512\u00b2 vs 3.41\u00d7 at 2048\u00b2 \u2014 same optimisation, 2\u00d7 apart",1),
             ("",0),
             ("Two-axis model: R\u00b2 0.139 \u2192 0.917",0),
             ("72.7% cell size (implementer lever) vs 19.6% operating point",1),
             ("",0),
             ("Speed-up spans 0.86\u00d7\u20133.60\u00d7; one config 14% SLOWER",0)],
          figure=str(Path(FIG) / "fig-realised-vs-peak.png"), fig_width=5.5)

# ---------------- concurrency
add_slide("D9. Concurrency, not block size (F21, E4)",
    bullets=[("Block shape changes throughput by only ~7%",0),
             ("16\u00d716: 1.80 ms (66.5% peak) \u00b7 32\u00d78: 1.92 ms \u00b7 32\u00d732: 1.95 ms",1),
             ("GPU sits at 62\u201366% of peak regardless of launch geometry",0),
             ("",0),
             ("The lever is concurrency (image size), not block size",0),
             ("12\u00d7 throughput spread from image size alone (E11)",1),
             ("",0),
             ("Honest null result a reviewer trusts",0)],
          figure=str(Path(FIG) / "fig-concurrency.png"), fig_width=5.5)

# ---------------- distmap
add_slide("D10. Distance-map ESS \u2014 a second technique (F22)",
    bullets=[("City-block distance transform of dilated occupancy",0),
             ("CPU: 50.31 ms \u2192 15.36 ms = 3.27\u00d7",1),
             ("CUDA: 1.134 ms \u2192 0.326 ms = 3.48\u00d7",1),
             ("Bit-exact, max diff 0, lookup counts match",0),
             ("",0),
             ("Two implementation lessons:",0),
             ("Dilation must be Chebyshev (cube), not Manhattan (diamond)",1),
             ("Skip distance must be conservative (Manhattan/2)",1),
             ("",0),
             ("Contribution #4: which skipping survives porting",0)])

# ---------------- contributions table
add_slide("Contributions vs prior work (table)",
    table=[["#","Our contribution","Prior work gap it closes"],
           ["1","DVR kernel in 3 rungs, bit-identical incl. lookup counts","Memeti: HPC stencils only; no graphics kernel"],
           ["2","Two-axis realisation law R\u00b2 0.139\u21920.917; 72.7/19.6 split","Prior: speed-ups tabulated, not modelled"],
           ["3","Rank reversal: LOC vs concepts disagree in ORDER","Prior: single line-count proxy"],
           ["4","Measurement discipline: measured roofline + clock/thermal gating","Prior: theoretical peaks; uncontrolled clocks"]])

# ---------------- contributions
add_slide("D11. Contributions (from the paper)",
    bullets=[("1. Real-time DVR kernel in 3 rungs, bit-identical incl. lookup counts",0),
             ("   Exact skipping needs TWO rules; either alone insufficient",1),
             ("2. Two-axis realisation law: R\u00b2 0.139\u21920.917, factorial split 72.7/19.6",0),
             ("   Speed-up 0.86\u00d7\u20133.60\u00d7; one config slower than not optimising",1),
             ("3. Rank reversal: line-count vs concept-count disagree in ORDER",0),
             ("4. Measurement discipline: measured roofline + clock/thermal gating",0),
             ("",0),
             ("What we do NOT claim: novel ESS algo, novel primitive, first effort measure, portability metric",0)])

# ---------------- improvements
add_slide("D12. Improvement plan (table)",
    table=[["Item","Priority","Status / blocker"],
           ["Finish OpenACC backend","High","Needs NVIDIA HPC SDK on WSL2 (gate G3)"],
           ["Second GPU (T4/P100)","High","Cloud access; makes microarchitecture axis real"],
           ["Octree ESS rung","Medium","Syllabus-mandated counterpart"],
           ["Lighting / AO / multi-volume","Low","Out of frozen kernel spec \u2014 scope risk"],
           ["Complete hours dimension","High","LOGBOOK.md in progress"],
           ["Decide headline (model vs rank reversal)","Medium","After second device data"],
           ["State single-device limit","Done","In abstract and \u00a7threats"]])

# ---------------- experiments table
add_slide("Experiments run (table)",
    table=[["Exp","Question","Config","Key result"],
           ["E1_smoke","Equivalence gate","128\u00b3, 256\u00b2, 256 samples","max diff 1, PSNR 87.84 dB"],
           ["E3","ESS crossover","fill 0.05/0.15/0.60","6.62\u00d7/5.84\u00d7/0.94\u00d7 (CPU)"],
           ["E4","Block size lever","1024\u00b2, 30 reps","~7% spread; not the lever"],
           ["E5/E6","Exactness fix","phase + dilate","max diff 0 at all scales"],
           ["E8_mlp","Roofline position","16k\u21924.2M rays","7.0%\u219285% of peak"],
           ["E9","Realised vs op. point","512\u00b2 vs 2048\u00b2","1.78\u00d7 vs 3.41\u00d7"],
           ["E10","Controlled cell size","brick world size fixed","Effect vanishes (F7 retracted)"],
           ["E22","Distance-map ESS","128\u00b3, 256\u00b2","3.27\u00d7/3.48\u00d7, exact"]])

# ---------------- findings summary table
add_slide("Findings summary (table)",
    table=[["ID","Finding","Status"],
           ["F1","CPU/CUDA agree to 1 LSB","CONFIRMED"],
           ["F3","ESS speed-up conditional, crosses over","CONFIRMED"],
           ["F4","Two independent ESS error sources; both fixed","CONFIRMED"],
           ["F5","Clock state dominates (6.7\u00d7 swing)","CONFIRMED"],
           ["F7","ESS grows with volume \u2014 RETRACTED (uncontrolled brick size)","RETRACTED"],
           ["F8","MTPL/s adopted; caught 4/3 warm-up bug","DECIDED"],
           ["F11/F12","Latency-bound; realisation tracks op. point","CONFIRMED"],
           ["F21","Block size not the lever; concurrency is","CONFIRMED"],
           ["F22","Distance-map ESS bit-exact","CONFIRMED"]],
    note="Retracted findings stay in the file with reasons (F3a, F7, F10).")

# ---------------- timing plan
add_slide("Presentation timing plan (table)",
    table=[["Block","Slides","Minutes"],
           ["Part A \u2014 VR/3DGS papers","~10","4"],
           ["Part B \u2014 Volume/ESS papers","~10","4"],
           ["Part C \u2014 Portability/effort","~8","3"],
           ["Part D \u2014 Our work + demo","~15","5"],
           ["Q&A","-","2"],
           ["Total","~43+","~18"]])

# ---------------- anticipated Q&A
add_slide("Anticipated questions (table)",
    table=[["Question","Our answer"],
           ["Why not VR Gaussian splatting?","Saturated by VRSplat (Kerbl); Quest 3 no eye tracking"],
           ["Is your ESS novel?","No \u2014 distance maps are established; we measure portability"],
           ["Why one device?","Stated as principal external-validity limit; cloud T4/P100 pending"],
           ["Why Numba not bit-identical?","float64 intermediates; lookup counts exact"],
           ["Why no OpenACC?","Needs HPC SDK; on roadmap (gate G3)"],
           ["What's the headline?","Realisation law (R\u00b2 0.139\u21920.917) + rank reversal"]])

# ---------------- run
add_slide("D13. How to run the demo",
    bullets=[("Build:",0),
             ("  tools\\build_local.bat   (VS 18 direct route)",1),
             ("  \u2192 build\\raycast_cpu.exe, build\\raycast_cuda.exe",1),
             ("",0),
             ("Generate volume:",0),
             ("  python data\\procgen\\gen_volume.py --n 128 --kind spheres --fill 0.15 --seed 1 --out data\\vol\\s128.vol",1),
             ("",0),
             ("Run + compare:",0),
             ("  build\\raycast_cpu.exe  --volume data\\vol\\s128.vol --out out\\cpu.ppm  --ess dense --width 256 --height 256 --samples 256",1),
             ("  build\\raycast_cuda.exe --volume data\\vol\\s128.vol --out out\\cuda.ppm --ess dense --width 256 --height 256 --samples 256",1),
             ("  python analysis\\imgdiff.py out\\cpu.ppm out\\cuda.ppm --tol 1",1),
             ("",0),
             ("Paper PDF: rayport\\docs\\paper\\main.pdf",0)])

add_title_slide("Questions?", ["Demo: run the two binaries + imgdiff live",
                                "Paper: rayport/docs/paper/main.pdf",
                                "Findings: rayport/docs/FINDINGS.md (authoritative record)"])

Path(OUT).parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT)
print("saved", OUT)
print("slides:", len(prs.slides))
