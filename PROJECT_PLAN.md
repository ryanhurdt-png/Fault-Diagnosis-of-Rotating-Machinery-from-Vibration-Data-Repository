# MECH 492 – T26 Project Plan: Presentation + Final Report

**Topic:** Fault diagnosis of rotating machinery from vibration (CWRU bearing data).
Hand-crafted features + classical classifiers vs a 1D CNN, tested on operating
conditions (and bearings) the models never saw.

**Status date:** 30 Nov 2026

---

## 1. Deadlines and grading

| What | Due | Weight |
|---|---|---|
| One-page plan | Wed 18 Nov (done?) | – |
| **Presentation uploaded to Canvas** | **Mon 7 Dec, midnight** | 15 % |
| Presentation given | 8–10 Dec (dead week) | (same) |
| **Written report** | **Fri 18 Dec, noon** | 35 % |

**Presentation rubric (15 pts):** attention-grabbing intro 2 · clear, readable slides 3 ·
voice and eye contact 2 · **well-reasoned content and results 5** · answers to questions 3.

**Report rubric (40 pts):** **problem, plan, background, method 15** · **chain of reasoning and
implementation (reproducible, verified) 10** · results vs baseline, honest assessment 5 ·
conclusions, lessons, future work 5.

Length: **10 min talk** (15 min if a 2-person team) + questions. Report **10–15 pages** + appendices.

---

## 2. Is the project complete? Status against the brief

| Brief requirement | Status | To do |
|---|---|---|
| Real engineering problem, real data | ✅ CWRU, 40 recordings | – |
| Working implementation | ✅ features+SVM/RF, 1D CNN | – |
| Compare against a baseline | ✅ SVM and RF vs CNN | – |
| Test on cases not used in training | ✅ unseen load (LOLO) + unseen bearing (LOSO) | – |
| "Find the limits" / honest assessment | ✅ strong: LOLO ≈ leaky → LOSO drop to ~0.6 | write it up |
| Checks that intermediate results are right | ✅ leakage asserts, sample-rate check, band-cue check | collect into report |
| **Error vs amount of data** | ✅ `figures/study_learning_curve.png` | write up |
| **Error vs model size** | ✅ `figures/study_model_size.png` | write up |
| **Computational cost vs baseline** (train + predict time) | ✅ `results/study_timing.csv` | table in report |
| Seed variance / longer training | ⏳ you are running it | finish (T1) |
| CNN confusion matrices | ✅ `figures/cnn_confusion_*.png` | – |
| Physics check (defect frequencies in the data) | ✅ `figures/physics_envelope_spectra.png`, `results/envelope_check.csv` | – |
| What did the CNN learn? | ✅ `figures/cnn_conv1_filters.png`, `figures/why_loso_fails.png` | – |
| Software + versions | ✅ known | table in report |
| Code appendix | ✅ code exists | tidy + README |
| **AI-use log + prompts appendix** | ❌ | draft from this session (T9) |
| **References you have opened yourself** | ❌ | verify list in §6 |
| Team contribution statement | ? | only if 2-person team |

**Verdict (updated 30 Nov):** T2–T8 are done (see CLAUDE.md). **Slides v1 built**: `deck/index.html`
(+ PDF `deck/MECH492_T26_slides.pdf`). Still to do: T1 (seeds, you), T9–T10 (AI log, README),
verified references, rehearse + trim the deck to 10 min, then the report.

---

## 3. Remaining technical work

| # | Task | Why (brief) | Effort | Priority |
|---|---|---|---|---|
| T1 | 3 seeds × 80 epochs CNN (you) | trust in numbers | ~30 min compute | **Must** |
| T2 | Learning curve: train on 10 / 25 / 50 / 100 % of training windows (RF + CNN, LOLO + LOSO) | "error vs amount of data" | ~1 h compute | **Must** |
| T3 | Model-size sweep: CNN width × 0.25 / 0.5 / 1 / 2 (params ~2k → 85k) | "error vs model size" | ~40 min compute | **Must** |
| T4 | Timing table: train time, predict time per window, feature-extraction time | "computational cost vs baseline" | 15 min | **Must** |
| T5 | CNN confusion matrices (LOLO 10-class, LOSO 4-class) | results figure | 10 min | **Must** |
| T6 | Envelope spectrum of one IR / Ball / OR clip with BPFI / BPFO / BSF marked | physics check + great slide | 20 min | Should |
| T7 | Frequency response of the 16 learned Conv-1 filters vs signal spectrum | "what the CNN learned", math depth | 20 min | Should |
| T8 | Why LOSO fails: GAP-embedding scatter (t-SNE/PCA) coloured by type and by size | explains the main finding | 30 min | Should |
| T9 | AI-use log + prompts appendix (draft from this session, you edit) | required appendix | 30 min | **Must** |
| T10 | README + clean code appendix | reproducible | 20 min | **Must** |
| T11 | Noise robustness: add white noise at SNR 10 → −4 dB | "find limits" | 30 min | Optional |
| T12 | 2D CNN on spectrograms | original "maybe" | 2–3 h | Skip unless time |

Small correction to note in the report: CWRU's "rolling element" factor 4.7135 is **2 × BSF**
(a ball defect hits both races each spin). Our feature `env_BSF_*` uses that value. Label it
"ball fault frequency (2·BSF)".

---

## 4. Presentation plan (10 min)

### 4.1 Format
- **HTML slide deck, fully offline**, with the 3D CNN embedded live on one slide.
  Also export a **PDF copy** for the Canvas upload (the live demo becomes a screenshot there).
- Dark theme to match the 3D viz. Large type, one idea per slide.
- **Backup:** a 60 s screen recording of the demo, in case the projector machine has no WebGL.

### 4.2 Interactive elements
1. **Hook: "Listen to the bearing."** Play 1 s of a healthy clip, then an outer-race clip,
   slowed down so the ticks are audible. Ask: *can a computer hear the crack?* (rubric: intro)
2. **Tick-rate explorer.** Slider for shaft speed; animated ball passing a crack; the
   BPFO / BPFI / BSF numbers update live from the formulas in §4.4.
3. **Live 3D CNN demo** (`viz/index.html`): step mode + class switching (~90 s).
4. **Split toggle.** One diagram that switches between *leaky random* → *unseen load (LOLO)*
   → *unseen bearing (LOSO)*, showing which recordings go to train and which to test, with
   the matching scores (1.00 → 0.98 → 0.62).

### 4.3 Slide-by-slide outline (≈ 10 min)

| Time | Slide | Content | Math shown |
|---|---|---|---|
| 0:00 | 1. Hook | Bearing sounds (healthy vs cracked) | – |
| 0:45 | 2. Problem | Bearings fail → motor downtime; goal: diagnose type + size from 0.17 s of vibration | – |
| 1:30 | 3. Physics | Why a crack ticks; defect frequencies; tick-rate explorer | BPFO/BPFI/BSF formulas |
| 2:45 | 4. Data | CWRU rig, 40 recordings, 4 loads, 10 classes; windows of 2048 | $N=2048$, $f_s=12$ kHz, $T=0.17$ s |
| 3:15 | 5. Data checks | 48 kHz → 12 kHz; recorder artefact → 5 kHz low-pass; leakage asserts | resampling, filter |
| 4:00 | 6. Baseline | 27 features (RMS, kurtosis, envelope peaks) → SVM / RF | envelope (Hilbert), kurtosis |
| 4:45 | 7. CNN math | conv → BN → ReLU → pool → GAP → softmax; output length; receptive field | §4.4 equations |
| 5:30 | 8. **Live demo** | 3D CNN, step through, switch fault | – |
| 7:00 | 9. Results 1 | LOLO: everything ≈ 99 %, but leaky is also 100 % → suspicious | macro-F1 |
| 7:45 | 10. Results 2 | Unseen-bearing test: ~0.6; confusion → "everything looks like Ball" | – |
| 8:30 | 11. Data / size / cost | learning curve, model size, timing table | – |
| 9:15 | 12. Lessons + trust | what we trust, what we don't, dead ends | – |
| 9:45 | 13. Future work | more bearings (other datasets), domain adaptation, physics-informed input | – |
| — | Backup slides | full derivations, hyper-parameters, per-fold tables | for Q&A |

Rehearse with a timer. Over 15 min gets cut off.

### 4.4 Math to show (define every symbol)

**Bearing kinematics** (shaft speed $f_r=\text{rpm}/60$, $N_b=9$ balls, ball diameter
$d=0.3126$ in, pitch diameter $D=1.537$ in, contact angle $\phi\approx 0$):

$$\text{BPFO}=\tfrac{N_b}{2}f_r\left(1-\tfrac{d}{D}\cos\phi\right)=3.585f_r,\qquad
\text{BPFI}=\tfrac{N_b}{2}f_r\left(1+\tfrac{d}{D}\cos\phi\right)=5.415f_r$$
$$\text{BSF}=\tfrac{D}{2d}f_r\left[1-\left(\tfrac{d}{D}\cos\phi\right)^2\right]=2.357f_r\quad(\text{ball fault ticks at }2\,\text{BSF}=4.714f_r)$$

These match the CWRU table (3.5848, 5.4152, 4.7135). Example: at 1772 rpm, BPFO = 105.9 Hz,
so an outer-race crack ticks every **9.4 ms**, about **18 ticks per window**.

**Envelope analysis** (what the baseline uses): analytic signal $x_a(t)=x(t)+j\,\mathcal{H}\{x\}(t)$,
envelope $e(t)=|x_a(t)|$; peaks in the spectrum of $e(t)$ sit at the defect frequency.

**Per-window normalisation:** $\tilde x[n]=(x[n]-\mu)/\sigma$.

**1D convolution** (filter $c$, input channels $c'$, kernel length $K$, stride $s$, padding $p$):
$$y_c[t]=b_c+\sum_{c'}\sum_{k=0}^{K-1}w_{c,c',k}\;x_{c'}[s\,t+k-p],\qquad
L_\text{out}=\left\lfloor\tfrac{L_\text{in}+2p-K}{s}\right\rfloor+1$$
Conv 1: $K=64$ (5.3 ms), $s=8$, $p=28$ → $L_\text{out}=(2048+56-64)/8+1=256$.

**Batch norm, ReLU, max-pool:** $\hat y=\gamma\frac{y-\mu_B}{\sqrt{\sigma_B^2+\epsilon}}+\beta$,
$\;\text{ReLU}(z)=\max(0,z)$, $\;p[t]=\max(y[2t],y[2t+1])$.

**Receptive field** (how much signal one cell "sees"): 64 → 72 → 104 → 120 → 184 → 216 →
344 → **408 samples = 34 ms after Pool 4 ≈ 3–4 outer-race tick periods**. That is the
mathematical reason why deeper layers can detect *rhythm*, not just single ticks.

**Global average pooling → linear → softmax:**
$g_c=\frac1L\sum_t p_c[t]$, $\;z_k=\sum_c W_{kc}g_c+b_k$, $\;P(k)=\frac{e^{z_k}}{\sum_j e^{z_j}}$.

**Loss and optimiser:** class-weighted cross-entropy
$\mathcal L=-\frac1B\sum_i w_{y_i}\log P(y_i)$ with $w_k=\frac{N}{K\,N_k}$; Adam, lr $10^{-3}$,
batch 64, early stop on validation macro-F1.

**Parameter count (22,170 for 10 classes):** conv1 1,040 · conv2 1,568 · conv3 6,208 ·
conv4 12,352 · batch-norm 352 · linear 650.

**Metric:** per-class $F_1=\frac{2PR}{P+R}$; macro-F1 = mean over classes (fair to the small
Normal class).

### 4.5 Q&A prep (likely questions)
- Why is LOLO so easy? One bearing per class, so "new load" is still a known bearing.
- Why z-score each window? Removes amplitude, so the CNN must use shape. Why the features keep amplitude.
- Why a 64-sample first kernel? About one resonance burst. Compare the WDCNN design in the literature.
- How do you know there's no leakage? File-level asserts on the saved arrays.
- Why 5 kHz low-pass? Show the band-cue numbers (Normal was 10–20 dB higher at 5.5–6 kHz before filtering).
- How sure are the numbers? Seed spread (T1), min–max across folds.
- Would it work on a real machine? Not proven: LOSO says it doesn't transfer well to new bearings.

---

## 5. Report plan (10–15 pages + appendices)

| § | Section | What goes in | Figures / tables | Have it? |
|---|---|---|---|---|
| 1 | Problem & motivation | engineering question; why data-driven is reasonable | rig photo/diagram | write |
| 2 | Background | bearing physics, envelope analysis, CWRU benchmark issues, CNNs on raw vibration | defect-frequency table | refs to verify |
| 3 | Chain of reasoning | options considered; dead ends (below); checks; AI use | – | write |
| 4 | Method & implementation | data, preprocessing, features, CNN equations, training, splits, software versions | architecture table, split diagram | ✅ content |
| 5 | Results | LOLO, LOSO, leaky; confusion; **data-size, model-size, timing** | compare_models, confusions, learning curve, size curve, timing table | T1–T5 |
| 6 | Lessons learned | surprises, what to do differently, where it broke and why | – | write |
| 7 | Future plans | other datasets (Paderborn, etc.), domain adaptation, physics-informed inputs | – | write |
| 8 | References | all sources incl. dataset, software, web pages | – | verify |
| A | Code appendix | src/ listing + how to run | – | ✅ |
| B | AI-use log + prompts | tool, what you asked, what you kept / rejected, how verified | – | T9 |

**Chain-of-reasoning material we already have (dead ends, checks):**
1. **Sample rate unknown in files.** The harmonic-peak test was *inconclusive* (a 4× rate change
   maps harmonics onto harmonics). We switched to a resonance-shape test plus recording length,
   which confirmed 48 kHz.
2. **Recorder artefact.** Spectra showed the 12 kHz recorder's roll-off only in fault files, a
   shortcut a CNN could exploit. Fixed with a 5 kHz low-pass; verified 10–20 dB gap → ~130 dB down.
3. **99.mat contains a copy of 98.mat**, plus a stray variable. Detected by bit-comparison.
4. **"Too good" baseline (0.99 on LOLO = leaky).** Investigated rather than celebrated → found
   one-bearing-per-class confound → designed the LOSO test → scores dropped to ~0.6.
5. **Environment:** Windows path-length limit broke pip inside the project (practical lesson).
6. Checks: leakage asserts on saved arrays, band-cue check, envelope peaks at theoretical
   defect frequencies (T6), param-count and output-length checks against hand calculation.

**Software (for the methods table):** Python 3.15.2, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.1,
scikit-learn 1.9.1, PyTorch 2.15.0 (CPU), Matplotlib 3.11.2, three.js r147.

---

## 6. Candidate references. Open each one before citing (brief §1.7)

These are AI-suggested. **None may go in the report until you have opened it and checked the
details.**

- [ ] Case Western Reserve University Bearing Data Center (website + data files), accessed 28 Nov 2026.
- [ ] Smith & Randall (2015), "Rolling element bearing diagnostics using the Case Western Reserve University data: A benchmark study", *Mech. Syst. Signal Process.*
- [ ] Randall & Antoni (2011), "Rolling element bearing diagnostics – A tutorial", *Mech. Syst. Signal Process.*
- [ ] Hendriks, Dumond & Knox (2022), "Towards better benchmarking using the CWRU bearing fault dataset", *Mech. Syst. Signal Process.* (directly relevant to our LOSO finding)
- [ ] Zhang et al. (2017), "A new deep learning model for fault diagnosis with good anti-noise and domain adaptation ability on raw vibration signals" (WDCNN), *Sensors*.
- [ ] Zhao et al. (2020), "Deep learning algorithms for rotating machinery intelligent diagnosis: An open source benchmark study", *ISA Transactions*.
- [ ] Lei et al. (2020), "Applications of machine learning to machine fault diagnosis: A review and roadmap", *Mech. Syst. Signal Process.*
- [ ] Kingma & Ba (2015), Adam. · Ioffe & Szegedy (2015), Batch Normalization. · Lin et al. (2014), Network in Network (global average pooling).
- [ ] Paszke et al. (2019), PyTorch. · Pedregosa et al. (2011), scikit-learn.
- [ ] Your course notes (chapters on CNNs / neural networks).

---

## 7. AI-use requirements (brief §1.7)
- Keep a log: tool (Claude, in the Claude desktop app), what was asked, what was accepted or
  rejected, and how it was verified. I can draft it from this session's history; you edit and own it.
- **Check that this tool counts as "university-approved"** for course work.
- Prompts used go in an appendix and are referenced in the text.
- Things already verified independently: file IDs vs the CWRU tables, defect frequencies vs the
  CWRU bearing page, layer shapes printed from the code, leakage asserts.

---

## 8. Open questions for you
1. Individual (10 min) or 2-person team (15 min)?
2. Was the 18 Nov one-pager submitted, and what baseline / success measure did it promise?
3. Slide format: HTML deck (recommended, interactive) or PowerPoint with the demo launched separately?
4. Will you present from your own laptop? (This affects the offline demo and audio.)
5. Is Claude an approved AI tool at your university?

## 9. Suggested schedule
| Date | Work |
|---|---|
| 30 Nov – 1 Dec | T1 (you), T2–T5 |
| 2 Dec | T6–T8 figures; decide slide format |
| 3–5 Dec | Build deck + interactive pieces; dry run 1 |
| 6 Dec | Rehearse ×2 with timer; fix |
| **7 Dec** | **Upload presentation (+ PDF)** |
| 8–10 Dec | Present |
| 11–16 Dec | Write report (reuse slides' figures), AI log, references |
| 17 Dec | Proofread, check every figure has a caption, axis labels and units |
| **18 Dec, noon** | **Submit report** |
