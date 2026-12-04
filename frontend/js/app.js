/**
 * SULCUS CLINICAL AI — FRONTEND APPLICATION CONTROLLER
 * High-performance interactive Neuro-Vision lens, survival simulator,
 * multi-tab clinical workstation, and AWS API integration.
 */

// --------------------------------------------------------------------------
// 1. Pre-cached Cohort Datasets
// --------------------------------------------------------------------------
const COHORTS = {
  glioma: {
    caseId: 'PT-8812 (Glioblastoma, IDH-WT)',
    imgSrc: 'samples/glioma_sample.png',
    primaryClass: 'Glioblastoma',
    confidence: '94.2%',
    barWidth: '94.2%',
    colorClass: 'glioma',
    volume: '34.82 cm³',
    major: '41.2 mm',
    minor: '28.6 mm',
    rano: '41.2 × 28.6 mm',
    conformal: '{Glioma} (100% singleton)',
    energy: '-12.84 (In-Distribution)',
    idh: 'Wild-type (8.2%)',
    codeletion: 'Intact (1.1%)',
    cx: 0.58, cy: 0.44, rx: 0.16, ry: 0.13, angle: 0.2,
    eloquent: {
      resectabilityIndex: 74.2,
      safeMaxEor: 92,
      nearestTract: 'Primary Motor Cortex / CST (Left)',
      clearanceMm: 9.4,
      coords3d: [0.85, 0.35, 0.30]
    }
  },
  meningioma: {
    caseId: 'PT-4109 (Convexity Meningioma)',
    imgSrc: 'samples/meningioma_sample.png',
    primaryClass: 'Meningioma',
    confidence: '98.1%',
    barWidth: '98.1%',
    colorClass: 'meningioma',
    volume: '18.45 cm³',
    major: '29.4 mm',
    minor: '24.1 mm',
    rano: '29.4 × 24.1 mm',
    conformal: '{Meningioma} (100% singleton)',
    energy: '-14.22 (In-Distribution)',
    idh: 'Non-applicable',
    codeletion: 'Intact (0.4%)',
    cx: 0.68, cy: 0.36, rx: 0.12, ry: 0.11, angle: -0.1,
    eloquent: {
      resectabilityIndex: 94.8,
      safeMaxEor: 99,
      nearestTract: 'Broca\'s Expressive Speech Area (IFG)',
      clearanceMm: 19.6,
      coords3d: [1.35, 0.90, 0.70]
    }
  },
  pituitary: {
    caseId: 'PT-2291 (Pituitary Macroadenoma)',
    imgSrc: 'samples/pituitary_sample.png',
    primaryClass: 'Pituitary Adenoma',
    confidence: '96.7%',
    barWidth: '96.7%',
    colorClass: 'pituitary',
    volume: '11.20 cm³',
    major: '22.8 mm',
    minor: '19.5 mm',
    rano: '22.8 × 19.5 mm',
    conformal: '{Pituitary} (100% singleton)',
    energy: '-15.01 (In-Distribution)',
    idh: 'Non-applicable',
    codeletion: 'Intact (0.2%)',
    cx: 0.50, cy: 0.56, rx: 0.09, ry: 0.09, angle: 0.0,
    eloquent: {
      resectabilityIndex: 66.5,
      safeMaxEor: 84,
      nearestTract: 'Optic Radiations / Chiasm',
      clearanceMm: 3.8,
      coords3d: [0.0, -0.85, 0.35]
    }
  }
};

let currentCohortKey = 'glioma';
let currentLensMode = 'raw';
let activeImage = null;
const imageCache = {};

// --------------------------------------------------------------------------
// 2. Interactive Neuro-Vision Lens (Landing Page)
// --------------------------------------------------------------------------
function getCanvasContexts() {
  const baseCanvas = document.getElementById('lensBaseCanvas');
  const overlayCanvas = document.getElementById('lensOverlayCanvas');
  const stage = document.getElementById('lensStage');
  return {
    baseCanvas,
    baseCtx: baseCanvas ? baseCanvas.getContext('2d') : null,
    overlayCanvas,
    overlayCtx: overlayCanvas ? overlayCanvas.getContext('2d') : null,
    stage
  };
}

function syncCanvasSizes() {
  const { baseCanvas, overlayCanvas, stage } = getCanvasContexts();
  if (!stage || !baseCanvas) return;

  const w = stage.clientWidth || 500;
  const h = stage.clientHeight || 500;

  if (baseCanvas.width !== w || baseCanvas.height !== h) {
    baseCanvas.width = w;
    baseCanvas.height = h;
  }

  if (overlayCanvas) {
    overlayCanvas.width = w;
    overlayCanvas.height = h;
    overlayCanvas.style.width = `${w}px`;
  }
}

function drawLayer(ctx, img, mode, cohort) {
  if (!ctx || !img) return;
  const w = ctx.canvas.width;
  const h = ctx.canvas.height;

  ctx.clearRect(0, 0, w, h);

  const imgW = img.width || 512;
  const imgH = img.height || 512;
  const ratio = Math.min(w / imgW, h / imgH);
  const drawW = imgW * ratio;
  const drawH = imgH * ratio;
  const drawX = (w - drawW) / 2;
  const drawY = (h - drawH) / 2;

  ctx.drawImage(img, drawX, drawY, drawW, drawH);

  const cx = drawX + cohort.cx * drawW;
  const cy = drawY + cohort.cy * drawH;
  const rx = cohort.rx * drawW;
  const ry = cohort.ry * drawH;

  if (mode === 'seg' || mode === 'split_overlay') {
    ctx.save();
    ctx.beginPath();
    ctx.ellipse(cx, cy, rx, ry, cohort.angle || 0, 0, Math.PI * 2);

    // Glowing bio-cyan fill & boundary
    ctx.fillStyle = 'rgba(22, 171, 169, 0.32)';
    ctx.fill();

    ctx.strokeStyle = '#16aba9';
    ctx.lineWidth = 2.5;
    ctx.shadowColor = '#16aba9';
    ctx.shadowBlur = 10;
    ctx.stroke();

    // Necrotic core
    ctx.beginPath();
    ctx.ellipse(cx, cy, rx * 0.5, ry * 0.5, cohort.angle || 0, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(245, 93, 93, 0.38)';
    ctx.fill();
    ctx.strokeStyle = '#f55d5d';
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // RANO measurement callipers
    ctx.shadowBlur = 0;
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.7)';
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(cx - rx, cy); ctx.lineTo(cx + rx, cy);
    ctx.moveTo(cx, cy - ry); ctx.lineTo(cx, cy + ry);
    ctx.stroke();

    ctx.restore();
  } else if (mode === 'cam') {
    ctx.save();
    const grad = ctx.createRadialGradient(cx, cy, 0, cx, cy, rx * 1.6);
    grad.addColorStop(0.0, 'rgba(245, 93, 93, 0.75)');
    grad.addColorStop(0.35, 'rgba(230, 149, 0, 0.6)');
    grad.addColorStop(0.7, 'rgba(22, 171, 169, 0.4)');
    grad.addColorStop(1.0, 'rgba(22, 171, 169, 0.0)');

    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.ellipse(cx, cy, rx * 1.5, ry * 1.5, cohort.angle || 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }
}

function renderLens() {
  syncCanvasSizes();
  const { baseCtx, overlayCtx } = getCanvasContexts();
  const cohort = COHORTS[currentCohortKey];
  const img = activeImage;
  if (!img) return;

  const clip = document.getElementById('lensWipeClip');

  if (currentLensMode === 'split') {
    if (clip) clip.style.display = 'block';
    drawLayer(baseCtx, img, 'raw', cohort);
    drawLayer(overlayCtx, img, 'split_overlay', cohort);
  } else {
    if (clip) clip.style.display = 'none';
    drawLayer(baseCtx, img, currentLensMode, cohort);
  }
}

function setLensMode(mode) {
  currentLensMode = mode;
  document.querySelectorAll('.lens-btn').forEach(btn => {
    btn.classList.toggle('is-active', btn.getAttribute('data-mode') === mode);
  });
  renderLens();
}

function loadLensCohort(key) {
  if (!COHORTS[key]) return;
  currentCohortKey = key;
  const cohort = COHORTS[key];

  document.getElementById('lensCaseId').textContent = cohort.caseId;
  const classEl = document.getElementById('telemetryClass');
  if (classEl) {
    classEl.textContent = cohort.primaryClass;
    classEl.className = `telemetry-class ${cohort.colorClass}`;
  }
  document.getElementById('telemetryConfidence').textContent = cohort.confidence;
  document.getElementById('telemetryBar').style.width = cohort.barWidth;
  document.getElementById('telemetryVolume').textContent = cohort.volume;
  document.getElementById('telemetryRano').textContent = cohort.rano;
  document.getElementById('telemetryConformal').textContent = cohort.conformal;
  document.getElementById('telemetryEnergy').textContent = cohort.energy;

  if (imageCache[cohort.imgSrc]) {
    activeImage = imageCache[cohort.imgSrc];
    renderLens();
  } else {
    const img = new Image();
    img.src = cohort.imgSrc;
    img.onload = () => {
      imageCache[cohort.imgSrc] = img;
      activeImage = img;
      renderLens();
    };
  }
}

function initWipeSlider() {
  const stage = document.getElementById('lensStage');
  const clip = document.getElementById('lensWipeClip');
  if (!stage || !clip) return;

  let isDragging = false;

  function updateWipe(clientX) {
    const rect = stage.getBoundingClientRect();
    const x = Math.max(0, Math.min(clientX - rect.left, rect.width));
    const pct = (x / rect.width) * 100;
    clip.style.width = `${pct}%`;
  }

  stage.addEventListener('mousedown', (e) => {
    if (currentLensMode !== 'split') return;
    isDragging = true;
    updateWipe(e.clientX);
  });

  window.addEventListener('mousemove', (e) => {
    if (!isDragging) return;
    updateWipe(e.clientX);
  });

  window.addEventListener('mouseup', () => { isDragging = false; });

  stage.addEventListener('touchstart', (e) => {
    if (currentLensMode !== 'split') return;
    isDragging = true;
    updateWipe(e.touches[0].clientX);
  }, { passive: true });

  window.addEventListener('touchmove', (e) => {
    if (!isDragging) return;
    updateWipe(e.touches[0].clientX);
  }, { passive: true });

  window.addEventListener('touchend', () => { isDragging = false; });
}

// --------------------------------------------------------------------------
// 3. Virtual Biopsy & DeepSurv Dynamic Simulator
// --------------------------------------------------------------------------
// --------------------------------------------------------------------------
// 3. WHO CNS5 Prognostic & Counterfactual Surgical Resection Simulator
// --------------------------------------------------------------------------
let simState = {
  age: 54,
  sex: 'MALE',
  eor: 98,
  initialVol: 34.8,
  idh: 'WT',
  stupp: true,
  ttfields: false,
  lomustine: false
};

let wsSimState = {
  eor: 98,
  initialVol: 34.82,
  idh: 'WT',
  stupp: true,
  ttfields: false,
  lomustine: false,
  safeMaxEor: 92,
  nearestTract: 'Primary Motor Cortex / CST (Left)',
  clearanceMm: 9.4
};

function setSimSex(sex) {
  simState.sex = sex;
  document.getElementById('btnSexMale')?.classList.toggle('is-active', sex === 'MALE');
  document.getElementById('btnSexFemale')?.classList.toggle('is-active', sex === 'FEMALE');
  updateSurvivalSimulator();
}

function setSimIdh(status) {
  simState.idh = status;
  document.getElementById('btnIdhWT')?.classList.toggle('is-active', status === 'WT');
  document.getElementById('btnIdhMUT')?.classList.toggle('is-active', status === 'MUT');
  updateSurvivalSimulator();
}

function toggleSimAdjuvant(regimen) {
  simState[regimen] = !simState[regimen];
  const chipMap = {
    stupp: 'chipStupp',
    ttfields: 'chipTtfields',
    lomustine: 'chipLomustine'
  };
  const el = document.getElementById(chipMap[regimen]);
  if (el) el.classList.toggle('is-active', simState[regimen]);
  updateSurvivalSimulator();
}

function toggleWorkstationAdjuvant(regimen) {
  wsSimState[regimen] = !wsSimState[regimen];
  const chipMap = {
    stupp: 'wsChipStupp',
    ttfields: 'wsChipTtfields',
    lomustine: 'wsChipLomustine'
  };
  const el = document.getElementById(chipMap[regimen]);
  if (el) el.classList.toggle('is-active', wsSimState[regimen]);
  updateWorkstationSimulator();
}

function calculateCounterfactualOS(state) {
  // 1. Natural Course / Biopsy-Only Baseline
  let baseOS = (state.idh === 'MUT') ? 28.5 : 11.2;
  baseOS -= (state.age - 50) * 0.18;
  if (state.sex === 'FEMALE') baseOS += 1.2;
  baseOS = Math.max(4.5, baseOS);

  // 2. Extent of Resection (EOR) Lacroix & Sanai Non-linear Gain Function
  const eor = state.eor;
  let eorGain = 0;
  if (eor < 78) {
    eorGain = (eor - 40) * 0.06;
  } else if (eor < 95) {
    eorGain = 2.2 + (eor - 78) * 0.28;
  } else if (eor < 100) {
    eorGain = 7.0 + (eor - 95) * 0.75;
  } else {
    eorGain = 11.8; // Supratotal resection of FLAIR margin
  }

  // 3. Adjuvant Oncology Regimen Contributions
  let adjGain = 0;
  if (state.stupp) adjGain += 3.8; // RT 60Gy + Temozolomide
  if (state.ttfields) adjGain += 4.9; // EF-14 Trial Optune benchmark
  if (state.lomustine) adjGain += 6.5; // CeTeG Trial Lomustine/CCNU

  const simulatedOS = Math.max(baseOS + 1.0, Math.min(65.0, baseOS + eorGain + adjGain));
  const gain = simulatedOS - baseOS;
  const pctGain = Math.round((gain / baseOS) * 100);
  const residualVol = Math.max(0.0, state.initialVol * (1.0 - (eor / 100.0)));

  return {
    baseOS,
    simulatedOS,
    gain,
    pctGain,
    residualVol
  };
}

function updateSurvivalSimulator() {
  const ageRange = document.getElementById('simAgeRange');
  const ageLabel = document.getElementById('simAgeLabel');
  if (ageRange && ageLabel) {
    simState.age = parseInt(ageRange.value, 10);
    ageLabel.textContent = `${simState.age} yrs`;
  }

  const eorRange = document.getElementById('simEorRange');
  const eorLabel = document.getElementById('simEorLabel');
  if (eorRange && eorLabel) {
    simState.eor = parseInt(eorRange.value, 10);
    let tag = 'Subtotal';
    if (simState.eor >= 100) tag = 'Supratotal Resection';
    else if (simState.eor >= 98) tag = 'GTR Benchmark';
    else if (simState.eor >= 95) tag = 'Near-Total';
    else if (simState.eor >= 78) tag = 'Lacroix Threshold';
    eorLabel.textContent = `${simState.eor}% (${tag})`;
  }

  const res = calculateCounterfactualOS(simState);

  // Update Telemetry Elements
  const baseEl = document.getElementById('simBaseSurvival');
  const simEl = document.getElementById('simMedianSurvival');
  const gainEl = document.getElementById('simGainBadge');
  const residEl = document.getElementById('simResidualVol');
  const verdictEl = document.getElementById('simVerdictText');

  if (baseEl) baseEl.textContent = `${res.baseOS.toFixed(1)} mo`;
  if (simEl) simEl.textContent = `${res.simulatedOS.toFixed(1)} mo`;
  if (gainEl) {
    gainEl.innerHTML = `<i class="fa-solid fa-arrow-trend-up"></i> +${res.gain.toFixed(1)} mo (+${res.pctGain}%)`;
  }
  if (residEl) residEl.textContent = `${res.residualVol.toFixed(2)} cm³`;

  // Verdict Evaluation
  if (verdictEl) {
    if (simState.eor >= 100) {
      verdictEl.innerHTML = `<strong>Surgical Oncological Evaluation:</strong> Supratotal Resection achieved. Complete cytoreduction of contrast-enhancing core plus extended FLAIR margin maximizes progression-free horizon.`;
    } else if (simState.eor >= 98) {
      verdictEl.innerHTML = `<strong>Surgical Oncological Evaluation:</strong> 98% GTR achieves the gold-standard Lacroix &amp; Sanai benchmark. Substantially down-regulates hypoxic clonal burden and optimizes adjuvant therapy sensitivity.`;
    } else if (simState.eor >= 78) {
      verdictEl.innerHTML = `<strong>Surgical Oncological Evaluation:</strong> Meets the 78% Lacroix threshold for statistically significant survival benefit, but leaves residual margin (${res.residualVol.toFixed(1)} cm³) with elevated risk of early recurrence.`;
    } else {
      verdictEl.innerHTML = `<strong>Surgical Oncological Evaluation:</strong> Subtotal debulking (<78%) does not cross the threshold for significant survival extension; urgent early initiation of adjuvant radiation and alkylating therapy required.`;
    }
  }

  // Draw Dual SVG Curves (Baseline vs Counterfactual) and Life Gain Polygon
  drawDualSurvivalCurves(res.baseOS, res.simulatedOS);
}

function drawDualSurvivalCurves(baseOS, simOS) {
  const basePath = document.getElementById('simBaseCurvePath');
  const simPath = document.getElementById('simSurvivalPath');
  const gainPoly = document.getElementById('simGainPolygon');
  if (!simPath || !basePath) return;

  const startX = 40;
  const endX = 380;
  const startY = 20;
  const zeroY = 155;
  const height = zeroY - startY;

  const basePoints = [];
  const simPoints = [];

  const lambdaBase = 0.693 / baseOS;
  const lambdaSim = 0.693 / simOS;

  for (let m = 0; m <= 60; m += 2) {
    const x = startX + (m / 60) * (endX - startX);
    
    const probBase = Math.exp(-lambdaBase * m);
    const yBase = zeroY - (probBase * height);
    basePoints.push({ x, y: yBase });

    const probSim = Math.exp(-lambdaSim * m);
    const ySim = zeroY - (probSim * height);
    simPoints.push({ x, y: ySim });
  }

  // SVG Paths
  basePath.setAttribute('d', `M ${basePoints.map(p => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' L ')}`);
  simPath.setAttribute('d', `M ${simPoints.map(p => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' L ')}`);

  // Closed Polygon Area Between Curves
  if (gainPoly) {
    const forwardSim = simPoints.map(p => `${p.x.toFixed(1)},${p.y.toFixed(1)}`);
    const backwardBase = [...basePoints].reverse().map(p => `${p.x.toFixed(1)},${p.y.toFixed(1)}`);
    gainPoly.setAttribute('d', `M ${forwardSim.join(' L ')} L ${backwardBase.join(' L ')} Z`);
  }
}

function updateWorkstationSimulator() {
  const eorRange = document.getElementById('wsSimEorRange');
  const eorLabel = document.getElementById('wsSimEorVal');
  if (eorRange && eorLabel) {
    wsSimState.eor = parseInt(eorRange.value, 10);
    let tag = 'Subtotal';
    if (wsSimState.eor >= 100) tag = 'Supratotal Resection';
    else if (wsSimState.eor >= 98) tag = 'GTR Benchmark';
    else if (wsSimState.eor >= 95) tag = 'Near-Total';
    else if (wsSimState.eor >= 78) tag = 'Lacroix Threshold';
    eorLabel.textContent = `${wsSimState.eor}% (${tag})`;
  }

  const res = calculateCounterfactualOS({
    age: 54,
    sex: 'MALE',
    eor: wsSimState.eor,
    initialVol: wsSimState.initialVol,
    idh: wsSimState.idh,
    stupp: wsSimState.stupp,
    ttfields: wsSimState.ttfields,
    lomustine: wsSimState.lomustine
  });

  const baseEl = document.getElementById('wsSimBaseVal');
  const simEl = document.getElementById('wsSimMedianVal');
  const gainEl = document.getElementById('wsSimGainBadge');
  const residEl = document.getElementById('wsSimResidualVol');
  const pfsEl = document.getElementById('wsSimPfs');
  const os24El = document.getElementById('wsSim24m');
  const verdictEl = document.getElementById('wsSimVerdict');

  if (baseEl) baseEl.textContent = `${res.baseOS.toFixed(1)} mo`;
  if (simEl) simEl.textContent = `${res.simulatedOS.toFixed(1)} mo`;
  if (gainEl) {
    gainEl.innerHTML = `<i class="fa-solid fa-arrow-trend-up"></i> +${res.gain.toFixed(1)} mo (+${res.pctGain}%)`;
  }
  if (residEl) residEl.textContent = `${res.residualVol.toFixed(2)} cm³`;

  // 12-month PFS and 24-month OS estimates
  const lambdaSim = 0.693 / res.simulatedOS;
  const pfs12 = Math.min(95, Math.max(10, Math.round(Math.exp(-lambdaSim * 12 * 1.3) * 100)));
  const os24 = Math.min(92, Math.max(8, Math.round(Math.exp(-lambdaSim * 24) * 100)));

  if (pfsEl) pfsEl.textContent = `${pfs12}%`;
  if (os24El) os24El.textContent = `${os24}%`;

  if (verdictEl) {
    if (wsSimState.eor >= 98) {
      verdictEl.innerHTML = `<strong>Oncological Benefit:</strong> GTR (&ge;98%) cytoreduction minimizes hypoxic clonal niche and significantly delays secondary malignant transformation.`;
    } else if (wsSimState.eor >= 78) {
      verdictEl.innerHTML = `<strong>Oncological Benefit:</strong> Moderate cytoreduction achieves partial decompression. Consider intraoperative awake mapping if motor risk allows extending margin.`;
    } else {
      verdictEl.innerHTML = `<strong>Oncological Benefit:</strong> Subtotal debulking leaves high residual tumor volume (${res.residualVol.toFixed(2)} cm³); early salvage radiation planning recommended.`;
    }
  }

  // Onco-Functional Morbidity Trade-off Calculation
  const clearance = wsSimState.clearanceMm || 9.4;
  const safeMax = wsSimState.safeMaxEor || 92;
  const overshoot = Math.max(0, wsSimState.eor - safeMax);
  const proximityBase = clearance <= 5 ? 16.0 : clearance <= 15 ? 7.5 : 2.2;
  const deficitRisk = Math.min(68.0, proximityBase + Math.pow(overshoot, 1.45) * (clearance <= 5 ? 2.1 : 1.15));

  const sweetSpotEl = document.getElementById('wsOncoSweetSpot');
  const riskPctEl = document.getElementById('wsDeficitRiskPct');
  const riskBarEl = document.getElementById('wsDeficitRiskBar');

  if (sweetSpotEl) {
    sweetSpotEl.textContent = safeMax >= 99
      ? `Optimal Margin: 98–100% GTR Safe`
      : `Optimal Margin: ${safeMax}% (Awake / 5-ALA Mapping)`;
  }
  if (riskPctEl && riskBarEl) {
    let tier = 'Low';
    let color = '#10b981';
    if (deficitRisk >= 25.0) { tier = 'High Deficit Risk'; color = '#ef4444'; }
    else if (deficitRisk >= 10.0) { tier = 'Moderate'; color = '#f59e0b'; }
    riskPctEl.textContent = `${deficitRisk.toFixed(1)}% (${tier})`;
    riskPctEl.style.color = color;
    riskBarEl.style.width = `${Math.min(100, deficitRisk).toFixed(1)}%`;
    riskBarEl.style.background = color;
  }
}

// --------------------------------------------------------------------------
// 4. Authentication Modal & Cinematic Workstation Transitions
// --------------------------------------------------------------------------
function openAuthModal() {
  const modal = document.getElementById('authModalBackdrop');
  if (modal) modal.classList.add('is-open');
}

function closeAuthModal() {
  const modal = document.getElementById('authModalBackdrop');
  if (modal) modal.classList.remove('is-open');
}

function closeAuthModalOnBackdrop(e) {
  if (e.target.id === 'authModalBackdrop') closeAuthModal();
}

let currentClinicianProfile = {
  name: 'Dr. Sarah Chen, MD',
  shortName: 'Dr. Chen',
  initials: 'SC',
  npi: 'NPI-1492048201',
  role: 'Neuroradiology'
};

function syncClinicianProfile(isGuest) {
  if (isGuest) {
    currentClinicianProfile = {
      name: 'Guest Attending Physician',
      shortName: 'Guest MD',
      initials: 'GA',
      npi: 'GUEST-EVALUATION',
      role: 'Evaluation Access'
    };
  } else {
    const rawName = (document.getElementById('authNameInput')?.value || 'Dr. Sarah Chen, MD').trim();
    const rawNpi = (document.getElementById('authNpiInput')?.value || 'NPI-1492048201').trim();
    const cleanParts = rawName.replace(/^Dr\.\s*/i, '').replace(/,\s*MD$/i, '').trim().split(/\s+/);
    const initials = cleanParts.length >= 2
      ? (cleanParts[0][0] + cleanParts[cleanParts.length - 1][0]).toUpperCase()
      : rawName.slice(0, 2).toUpperCase();
    const shortName = rawName.startsWith('Dr.') && cleanParts.length > 0
      ? `Dr. ${cleanParts[cleanParts.length - 1]}`
      : (cleanParts[0] || rawName);
    currentClinicianProfile = {
      name: rawName,
      shortName,
      initials,
      npi: rawNpi,
      role: 'Neuroradiology'
    };
  }

  const av = document.getElementById('profileAvatarInitials');
  const sn = document.getElementById('profileShortName');
  const fn = document.getElementById('profileFullName');
  const nb = document.getElementById('profileNpiBadge');
  if (av) av.textContent = currentClinicianProfile.initials;
  if (sn) sn.textContent = currentClinicianProfile.shortName;
  if (fn) fn.textContent = currentClinicianProfile.name;
  if (nb) nb.textContent = `${currentClinicianProfile.npi} · ${currentClinicianProfile.role}`;
}

function showToast(title, message = '', type = 'info') {
  const stack = document.getElementById('toastStack');
  if (!stack) return;
  const iconMap = {
    success: 'fa-circle-check',
    error: 'fa-circle-exclamation',
    warning: 'fa-triangle-exclamation',
    info: 'fa-circle-info'
  };
  const toast = document.createElement('div');
  toast.className = `toast-item is-${type}`;
  toast.innerHTML = `
    <i class="fa-solid ${iconMap[type] || iconMap.info}" style="margin-top: 2px;"></i>
    <div style="flex: 1;">
      <div style="font-weight: 700;">${title}</div>
      ${message ? `<div style="font-size: 0.78rem; opacity: 0.8; margin-top: 2px;">${message}</div>` : ''}
    </div>
    <button onclick="this.parentElement.remove()" style="background: none; border: none; color: inherit; cursor: pointer; opacity: 0.6;"><i class="fa-solid fa-xmark"></i></button>
  `;
  stack.appendChild(toast);
  setTimeout(() => {
    if (toast.parentElement) toast.remove();
  }, 4200);
}

function enterWorkstation(isGuest = false) {
  syncClinicianProfile(Boolean(isGuest));
  sessionStorage.setItem('sulcus_clinician', JSON.stringify(currentClinicianProfile));
  closeAuthModal();

  // Issue HMAC clinical session token asynchronously without blocking UI entry
  fetch('/api/v1/auth/session', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      name: currentClinicianProfile?.fullName || 'Guest Attending',
      npi: currentClinicianProfile?.npi || 'NPI-GUEST',
      is_guest: Boolean(isGuest)
    })
  }).then(r => r.ok ? r.json() : null).then(d => {
    if (d && d.session_token) {
      sessionStorage.setItem('sulcus_session_token', d.session_token);
      sessionStorage.setItem('sulcus_role', d.role || 'viewer');
      const signoff = document.getElementById('wsAttendingSignoff');
      if (signoff) {
        signoff.disabled = (d.role === 'viewer');
        if (d.role === 'viewer') signoff.checked = false;
      }
    }
  }).catch(() => {});

  setTimeout(() => {
    const landing = document.getElementById('stage-landing');
    const workstation = document.getElementById('stage-workstation');

    if (landing) landing.style.display = 'none';
    if (workstation) {
      workstation.classList.add('is-active');
      const cascadeEls = workstation.querySelectorAll('.cascade-in');
      cascadeEls.forEach(el => {
        el.style.animation = 'none';
        void el.offsetHeight;
        el.style.animation = '';
      });
    }

    window.location.hash = '#/workstation/viewport';
    window.scrollTo({ top: 0, behavior: 'instant' });
    loadWorkstationScan('glioma');
    requestAnimationFrame(() => updateTabSlider('viewport'));
  }, 20);
}

function enterWorkstationImmediate(targetTab = 'viewport') {
  closeAuthModal();
  const landing = document.getElementById('stage-landing');
  const workstation = document.getElementById('stage-workstation');
  if (landing) landing.style.display = 'none';
  if (workstation && !workstation.classList.contains('is-active')) {
    workstation.classList.add('is-active');
    loadWorkstationScan(workstationCohort || 'glioma');
  }
  switchWorkstationTab(targetTab);
}

function exitWorkstation() {
  const landing = document.getElementById('stage-landing');
  const workstation = document.getElementById('stage-workstation');

  if (workstation) workstation.classList.remove('is-active');
  if (landing) landing.style.display = 'block';
  if (window.location.hash.startsWith('#/workstation')) {
    history.replaceState(null, '', '#/');
  }
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

// --------------------------------------------------------------------------
// 5. The Tabbed Clinical Workstation (Screen 3)
// --------------------------------------------------------------------------
function updateTabSlider(tabName) {
  const pill = document.getElementById('cockpitTabSlider');
  const activeBtn = document.getElementById(`tabBtn${tabName.charAt(0).toUpperCase() + tabName.slice(1)}`);
  if (!pill || !activeBtn) return;
  pill.style.width = `${activeBtn.offsetWidth}px`;
  pill.style.transform = `translateX(${activeBtn.offsetLeft - 4}px)`;
}

window.addEventListener('resize', () => {
  const activeBtn = document.querySelector('.cockpit-tab-btn.is-active');
  if (activeBtn && activeBtn.id) {
    const t = activeBtn.id.replace('tabBtn', '').toLowerCase();
    updateTabSlider(t);
  }
});

function switchWorkstationTab(tabName) {
  const tabs = ['viewport', 'biopsy', 'registry', 'audit'];
  if (!tabs.includes(tabName)) tabName = 'viewport';
  if (document.getElementById('stage-workstation')?.classList.contains('is-active')) {
    window.location.hash = `#/workstation/${tabName}`;
  }
  tabs.forEach(t => {
    const btn = document.getElementById(`tabBtn${t.charAt(0).toUpperCase() + t.slice(1)}`);
    const content = document.getElementById(`tabContent-${t}`);
    if (btn) btn.classList.toggle('is-active', t === tabName);
    if (content) {
      const isActive = (t === tabName);
      content.style.display = isActive ? (t === 'viewport' ? 'grid' : 'block') : 'none';
      if (isActive) {
        content.classList.remove('tab-pane-animated');
        void content.offsetWidth; // force reflow for smooth re-animation
        content.classList.add('tab-pane-animated');
      }
    }
  });
  requestAnimationFrame(() => updateTabSlider(tabName));

  if (tabName === 'viewport') {
    setTimeout(renderWorkstationCanvas, 50);
  } else if (tabName === 'biopsy') {
    setTimeout(updateWorkstationSimulator, 50);
  } else if (tabName === 'registry') {
    fetchLiveRegistry();
  } else if (tabName === 'audit') {
    fetchLiveAuditEvents();
  }
  window.scrollTo({ top: 0, behavior: 'instant' });
}

let workstationCohort = 'glioma';
let workstationImg = null;
let customMaskImg = null;
let customCamImg = null;
let customStackSlices = [];
let activeCustomFile = null;
let customRano = null;
let activeEloquentAtlas = null;

const wsPacsState = {
  layer: 'seg',       // 'raw' | 'seg' | 'cam'
  showRano: true,
  windowPreset: 'brain', // 'brain' | 'subdural' | 'contrast'
  zoom: 1.0,
  rulerMode: false,
  wwMode: false,
  wwContrast: 1.0,
  wwBrightness: 1.0,
  rulers: [],         // [{x1, y1, x2, y2}] normalized [0..1] image coords
  activeDrag: null,
  lastLayout: null
};

function toggleWsRuler() {
  wsPacsState.rulerMode = !wsPacsState.rulerMode;
  if (wsPacsState.rulerMode) wsPacsState.wwMode = false;
  document.getElementById('btnWsRuler')?.classList.toggle('is-active', wsPacsState.rulerMode);
  document.getElementById('btnWsWW')?.classList.toggle('is-active', wsPacsState.wwMode);
  const c = document.getElementById('workstationCanvas');
  if (c) c.style.cursor = wsPacsState.rulerMode ? 'crosshair' : 'default';
}

function clearWsRulers() {
  wsPacsState.rulers = [];
  wsPacsState.activeDrag = null;
  const clr = document.getElementById('btnWsClearRulers');
  if (clr) clr.style.display = 'none';
  renderWorkstationCanvas();
}

function toggleWsWWMode() {
  wsPacsState.wwMode = !wsPacsState.wwMode;
  if (wsPacsState.wwMode) wsPacsState.rulerMode = false;
  document.getElementById('btnWsWW')?.classList.toggle('is-active', wsPacsState.wwMode);
  document.getElementById('btnWsRuler')?.classList.toggle('is-active', wsPacsState.rulerMode);
  const c = document.getElementById('workstationCanvas');
  if (c) c.style.cursor = wsPacsState.wwMode ? 'ns-resize' : 'default';
}

function setWsLayer(layer) {
  wsPacsState.layer = layer;
  ['Raw', 'Seg', 'Cam'].forEach(k => {
    const btn = document.getElementById(`btnWsLayer${k}`);
    if (btn) btn.classList.toggle('is-active', k.toLowerCase() === layer);
  });
  renderWorkstationCanvas();
}

function toggleWsRano() {
  wsPacsState.showRano = !wsPacsState.showRano;
  const btn = document.getElementById('btnWsRano');
  if (btn) btn.classList.toggle('is-active', wsPacsState.showRano);
  renderWorkstationCanvas();
}

function setWsWindow(preset) {
  wsPacsState.windowPreset = preset;
  renderWorkstationCanvas();
}

function adjustWsZoom(delta) {
  wsPacsState.zoom = Math.max(0.6, Math.min(2.2, +(wsPacsState.zoom + delta).toFixed(2)));
  const lbl = document.getElementById('wsZoomLabel');
  if (lbl) lbl.textContent = `${Math.round(wsPacsState.zoom * 100)}%`;
  renderWorkstationCanvas();
}

function resetWsZoom() {
  wsPacsState.zoom = 1.0;
  wsPacsState.wwContrast = 1.0;
  wsPacsState.wwBrightness = 1.0;
  const lbl = document.getElementById('wsZoomLabel');
  if (lbl) lbl.textContent = '100%';
  renderWorkstationCanvas();
}

function renderEloquentUI(atlas) {
  const resEl = document.getElementById('wsResectability');
  const tractEl = document.getElementById('wsNearestTract');
  const hudEl = document.getElementById('threeEloquentSummary');
  const bioList = document.getElementById('biopsyEloquentList');

  if (!atlas) return;
  const idx = atlas.resectability_index ?? atlas.resectabilityIndex ?? 85.0;
  const safeMax = atlas.safe_max_eor_pct ?? atlas.safeMaxEor ?? 92;
  const dominant = atlas.dominant_tract_at_risk || (atlas.nearestTract ? `${atlas.nearestTract} (${atlas.clearanceMm} mm)` : 'Safe Corridor');

  wsSimState.safeMaxEor = safeMax;
  wsSimState.clearanceMm = atlas.hubs?.[0]?.clearance_mm ?? atlas.clearanceMm ?? 9.4;
  wsSimState.nearestTract = atlas.hubs?.[0]?.name || atlas.nearestTract || 'Cortical Tract';

  if (resEl) {
    resEl.textContent = `${Number(idx).toFixed(1)} / 100`;
    resEl.style.color = idx >= 85 ? 'var(--pol-deep-green)' : idx >= 70 ? '#d97706' : 'var(--pol-coral)';
  }
  if (tractEl) {
    tractEl.textContent = dominant;
    tractEl.style.color = wsSimState.clearanceMm <= 5 ? 'var(--pol-coral)' : wsSimState.clearanceMm <= 15 ? '#d97706' : 'var(--pol-deep-green)';
  }
  if (hudEl) {
    const clrColor = wsSimState.clearanceMm <= 5 ? '#ef4444' : wsSimState.clearanceMm <= 15 ? '#fbbf24' : '#34d399';
    hudEl.innerHTML = `Nearest Tract: <strong>${wsSimState.nearestTract}</strong><br/>Margin: <span class="mono" style="color: ${clrColor};">${Number(wsSimState.clearanceMm).toFixed(1)} mm</span> · Max Safe EOR: <strong>${safeMax}%</strong>`;
  }
  if (bioList) {
    if (atlas.hubs && atlas.hubs.length > 0) {
      bioList.innerHTML = atlas.hubs.slice(0, 3).map(h => {
        const cls = h.risk_level === 'INFILTRATING' ? 'is-high' : h.risk_level === 'CLOSE_PROXIMITY' ? 'is-mod' : 'is-safe';
        return `<span class="eloquent-pill ${cls}"><i class="fa-solid fa-route"></i> ${h.name}: ${h.clearance_mm.toFixed(1)} mm</span>`;
      }).join('') + `<span class="eloquent-pill is-safe"><i class="fa-solid fa-brain"></i> Resectability: ${Number(idx).toFixed(1)}/100</span>`;
    } else {
      const cls = wsSimState.clearanceMm <= 5 ? 'is-high' : wsSimState.clearanceMm <= 15 ? 'is-mod' : 'is-safe';
      bioList.innerHTML = `<span class="eloquent-pill ${cls}"><i class="fa-solid fa-route"></i> ${wsSimState.nearestTract}: ${wsSimState.clearanceMm.toFixed(1)} mm</span><span class="eloquent-pill is-safe"><i class="fa-solid fa-brain"></i> Resectability: ${Number(idx).toFixed(1)}/100</span>`;
    }
  }
}

function loadWorkstationScan(key) {
  if (!COHORTS[key]) return;
  workstationCohort = key;
  customMaskImg = null;
  customCamImg = null;
  activeCustomFile = null;
  customRano = null;
  const c = COHORTS[key];
  activeEloquentAtlas = c.eloquent || null;

  document.getElementById('wsClass').textContent = c.primaryClass;
  document.getElementById('wsClass').className = 'telemetry-class ' + (c.colorClass || 'glioma');
  document.getElementById('wsConfidence').textContent = c.confidence;
  document.getElementById('wsBar').style.width = c.barWidth;
  document.getElementById('wsMajor').textContent = c.major;
  document.getElementById('wsMinor').textContent = c.minor;
  document.getElementById('wsVolume').textContent = c.volume;
  document.getElementById('wsIdh').textContent = c.idh;
  document.getElementById('wsCodeletion').textContent = c.codeletion;

  const confEl = document.getElementById('wsConformal');
  const triEl = document.getElementById('wsTriageBadge');
  if (confEl) confEl.textContent = c.conformal;
  if (triEl) {
    triEl.textContent = 'AUTOMATED SIGN-OFF';
    triEl.style.color = 'var(--pol-deep-green)';
  }

  // Sync Workstation Counterfactual Simulator State with selected scan
  const parsedVol = parseFloat(c.volume) || 30.0;
  wsSimState.initialVol = parsedVol;
  wsSimState.idh = (c.idh && c.idh.includes('Mutant')) ? 'MUT' : 'WT';
  const initVolEl = document.getElementById('wsSimInitialVol');
  if (initVolEl) initVolEl.textContent = `${parsedVol.toFixed(2)} cm³`;

  const biopsyIdh = document.getElementById('biopsyIdh');
  const biopsyCodel = document.getElementById('biopsyCodel');
  const biopsyWho = document.getElementById('biopsyWhoSubtype');
  if (biopsyIdh) biopsyIdh.textContent = c.idh;
  if (biopsyCodel) biopsyCodel.textContent = c.codeletion;
  if (biopsyWho) biopsyWho.textContent = c.caseId;

  renderEloquentUI(activeEloquentAtlas);
  updateWorkstationSimulator();

  const maskImg = new Image();
  maskImg.onload = () => {
    if (workstationCohort === key && !activeCustomFile) {
      customMaskImg = maskImg;
      if (currentViewportMode === '2d') renderWorkstationCanvas();
    }
  };
  maskImg.src = `samples/${key}_mask.png`;

  const camImg = new Image();
  camImg.onload = () => {
    if (workstationCohort === key && !activeCustomFile) {
      customCamImg = camImg;
      if (currentViewportMode === '2d') renderWorkstationCanvas();
    }
  };
  camImg.src = `samples/${key}_cam.png`;

  const img = new Image();
  img.src = c.imgSrc;
  img.onload = () => {
    workstationImg = img;
    if (currentViewportMode === '2d') {
      renderWorkstationCanvas();
    } else if (currentViewportMode === '3d') {
      update3DTumor(key);
    } else if (currentViewportMode === 'stack') {
      renderStackSlice(currentStackSlice);
    }
  };
}

function renderWorkstationCanvas() {
  const canvas = document.getElementById('workstationCanvas');
  if (!canvas || !workstationImg) return;

  const w = canvas.clientWidth || 600;
  const h = canvas.clientHeight || 500;
  canvas.width = w;
  canvas.height = h;

  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, w, h);

  // Preserve 1:1 scan aspect ratio scaled by user zoom
  const imgW = workstationImg.naturalWidth || workstationImg.width || 512;
  const imgH = workstationImg.naturalHeight || workstationImg.height || 512;
  const ratio = Math.min(w / imgW, h / imgH) * (wsPacsState.zoom || 1.0);
  const drawW = imgW * ratio;
  const drawH = imgH * ratio;
  const dx = (w - drawW) / 2;
  const dy = (h - drawH) / 2;
  wsPacsState.lastLayout = { dx, dy, drawW, drawH, imgW, imgH };

  const alphaInput = document.getElementById('wsOverlayAlpha');
  const alpha = alphaInput ? (parseFloat(alphaInput.value) / 100.0) : 0.45;

  // Apply Window/Level contrast presets + dynamic WW/WC drag multiplier
  ctx.save();
  let baseC = 1.0, baseB = 1.0;
  if (wsPacsState.windowPreset === 'subdural') {
    baseC = 1.35; baseB = 1.08;
  } else if (wsPacsState.windowPreset === 'contrast') {
    baseC = 1.75; baseB = 0.95;
  }
  const effC = (baseC * wsPacsState.wwContrast).toFixed(2);
  const effB = (baseB * wsPacsState.wwBrightness).toFixed(2);
  ctx.filter = (effC === '1.00' && effB === '1.00') ? 'none' : `contrast(${effC}) brightness(${effB})`;
  ctx.drawImage(workstationImg, dx, dy, drawW, drawH);
  ctx.restore();

  // Render Active AI Layer (Mask or Grad-CAM)
  if (wsPacsState.layer === 'cam') {
    if (customCamImg) {
      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.drawImage(customCamImg, dx, dy, drawW, drawH);
      ctx.restore();
    } else if (COHORTS[workstationCohort]) {
      const c = COHORTS[workstationCohort];
      const cx = dx + c.cx * drawW;
      const cy = dy + c.cy * drawH;
      const rad = Math.max(c.rx * drawW, c.ry * drawH) * 1.65;
      const grad = ctx.createRadialGradient(cx, cy, rad * 0.1, cx, cy, rad);
      grad.addColorStop(0.0, `rgba(255, 30, 0, ${(alpha * 1.1).toFixed(2)})`);
      grad.addColorStop(0.45, `rgba(255, 210, 0, ${(alpha * 0.85).toFixed(2)})`);
      grad.addColorStop(0.75, `rgba(0, 220, 255, ${(alpha * 0.45).toFixed(2)})`);
      grad.addColorStop(1.0, 'rgba(0, 0, 0, 0)');
      ctx.fillStyle = grad;
      ctx.fillRect(dx, dy, drawW, drawH);
    }
  } else if (wsPacsState.layer === 'seg') {
    if (customMaskImg) {
      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.drawImage(customMaskImg, dx, dy, drawW, drawH);
      ctx.restore();
    } else if (COHORTS[workstationCohort]) {
      const c = COHORTS[workstationCohort];
      const cx = dx + c.cx * drawW;
      const cy = dy + c.cy * drawH;
      const rx = c.rx * drawW;
      const ry = c.ry * drawH;
      ctx.save();
      ctx.beginPath();
      ctx.ellipse(cx, cy, rx, ry, c.angle || 0, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(22, 171, 169, ${(alpha * 0.8).toFixed(2)})`;
      ctx.fill();
      ctx.strokeStyle = '#16aba9';
      ctx.lineWidth = 2.5;
      ctx.shadowColor = '#16aba9';
      ctx.shadowBlur = 10;
      ctx.stroke();
      ctx.restore();
    }
  }

  // Draw RANO Bidirectional Orthogonal Callipers
  if (wsPacsState.showRano) {
    ctx.save();
    if (activeCustomFile && customRano) {
      if (customRano.majorLine && customRano.majorLine.length === 2 && customRano.minorLine && customRano.minorLine.length === 2) {
        const sx = drawW / 128.0;
        const sy = drawH / 128.0;
        const p1x = dx + customRano.majorLine[0][0] * sx;
        const p1y = dy + customRano.majorLine[0][1] * sy;
        const p2x = dx + customRano.majorLine[1][0] * sx;
        const p2y = dy + customRano.majorLine[1][1] * sy;
        const q1x = dx + customRano.minorLine[0][0] * sx;
        const q1y = dy + customRano.minorLine[0][1] * sy;
        const q2x = dx + customRano.minorLine[1][0] * sx;
        const q2y = dy + customRano.minorLine[1][1] * sy;

        ctx.strokeStyle = '#06b6d4';
        ctx.lineWidth = 2.5;
        ctx.beginPath(); ctx.moveTo(p1x, p1y); ctx.lineTo(p2x, p2y); ctx.stroke();

        ctx.strokeStyle = '#f59e0b';
        ctx.lineWidth = 2;
        ctx.setLineDash([4, 3]);
        ctx.beginPath(); ctx.moveTo(q1x, q1y); ctx.lineTo(q2x, q2y); ctx.stroke();

        const mx = (p1x + p2x) / 2;
        const my = Math.min(p1y, p2y, q1y, q2y) - 18;
        ctx.setLineDash([]);
        ctx.fillStyle = 'rgba(0, 84, 83, 0.9)';
        ctx.fillRect(mx - 62, my - 12, 124, 22);
        ctx.fillStyle = '#ffffff';
        ctx.font = 'bold 11px JetBrains Mono';
        ctx.textAlign = 'center';
        ctx.fillText(`${customRano.major.toFixed(1)} × ${customRano.minor.toFixed(1)} mm`, mx, my + 3);
      } else {
        const cx = dx + drawW * 0.5;
        const cy = dy + drawH * 0.48;
        const majorPx = Math.max(18, (customRano.major / 50.0) * (drawW * 0.22));
        const minorPx = Math.max(14, (customRano.minor / 50.0) * (drawH * 0.18));
        ctx.strokeStyle = '#06b6d4';
        ctx.lineWidth = 2;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(cx - majorPx, cy); ctx.lineTo(cx + majorPx, cy);
        ctx.moveTo(cx, cy - minorPx); ctx.lineTo(cx, cy + minorPx);
        ctx.stroke();
      }
    } else if (COHORTS[workstationCohort]) {
      const c = COHORTS[workstationCohort];
      const cx = dx + c.cx * drawW;
      const cy = dy + c.cy * drawH;
      const rx = c.rx * drawW;
      const ry = c.ry * drawH;

      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.6;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(cx - rx, cy); ctx.lineTo(cx + rx, cy);
      ctx.moveTo(cx, cy - ry); ctx.lineTo(cx, cy + ry);
      ctx.stroke();

      ctx.setLineDash([]);
      ctx.fillStyle = '#005453';
      ctx.fillRect(cx - 52, cy - ry - 26, 104, 21);
      ctx.fillStyle = '#ffffff';
      ctx.font = 'bold 11px JetBrains Mono';
      ctx.textAlign = 'center';
      ctx.fillText(`${c.major} × ${c.minor}`, cx, cy - ry - 11);
    }
    ctx.restore();
  }

  // Render Manual mm Caliper Rulers
  const allRulers = wsPacsState.activeDrag ? [...wsPacsState.rulers, wsPacsState.activeDrag] : wsPacsState.rulers;
  if (allRulers.length > 0) {
    const pxSpacing = parseFloat(document.getElementById('wsPixelSpacing')?.value || '0.8') || 0.8;
    const normSpacing = pxSpacing * (128.0 / Math.max(imgW, 1));
    ctx.save();
    allRulers.forEach(r => {
      const x1 = dx + r.x1 * drawW;
      const y1 = dy + r.y1 * drawH;
      const x2 = dx + r.x2 * drawW;
      const y2 = dy + r.y2 * drawH;
      const distMm = Math.hypot((r.x2 - r.x1) * imgW, (r.y2 - r.y1) * imgH) * normSpacing;

      ctx.strokeStyle = '#f59e0b';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();

      [[x1, y1], [x2, y2]].forEach(([px, py]) => {
        ctx.fillStyle = '#f59e0b';
        ctx.beginPath();
        ctx.arc(px, py, 3.5, 0, Math.PI * 2);
        ctx.fill();
      });

      const mx = (x1 + x2) / 2;
      const my = (y1 + y2) / 2 - 12;
      ctx.fillStyle = 'rgba(10, 20, 16, 0.85)';
      ctx.fillRect(mx - 32, my - 10, 64, 18);
      ctx.fillStyle = '#fbbf24';
      ctx.font = 'bold 11px "JetBrains Mono", monospace';
      ctx.textAlign = 'center';
      ctx.fillText(`${distMm.toFixed(1)} mm`, mx, my + 3);
    });
    ctx.restore();
  }
}

(function initCanvasPacsInteractions() {
  const attach = () => {
    const canvas = document.getElementById('workstationCanvas');
    if (!canvas || canvas.dataset.pacsBound) return;
    canvas.dataset.pacsBound = '1';
    let dragMode = null; // 'ruler' | 'ww'
    let startX = 0, startY = 0, startC = 1.0, startB = 1.0;

    const toNorm = (evt) => {
      const rect = canvas.getBoundingClientRect();
      const L = wsPacsState.lastLayout || { dx: 0, dy: 0, drawW: rect.width, drawH: rect.height };
      const cx = (evt.clientX - rect.left) * (canvas.width / Math.max(rect.width, 1));
      const cy = (evt.clientY - rect.top) * (canvas.height / Math.max(rect.height, 1));
      return {
        nx: Math.max(0, Math.min(1, (cx - L.dx) / Math.max(L.drawW, 1))),
        ny: Math.max(0, Math.min(1, (cy - L.dy) / Math.max(L.drawH, 1)))
      };
    };

    canvas.addEventListener('contextmenu', e => e.preventDefault());
    canvas.addEventListener('mousedown', e => {
      if (e.button === 2 || wsPacsState.wwMode) {
        dragMode = 'ww';
        startX = e.clientX; startY = e.clientY;
        startC = wsPacsState.wwContrast; startB = wsPacsState.wwBrightness;
      } else if (e.button === 0 && wsPacsState.rulerMode) {
        dragMode = 'ruler';
        const { nx, ny } = toNorm(e);
        wsPacsState.activeDrag = { x1: nx, y1: ny, x2: nx, y2: ny };
      }
    });
    window.addEventListener('mousemove', e => {
      if (!dragMode) return;
      if (dragMode === 'ww') {
        wsPacsState.wwContrast = Math.max(0.4, Math.min(3.0, +(startC + (e.clientX - startX) / 140).toFixed(2)));
        wsPacsState.wwBrightness = Math.max(0.4, Math.min(2.2, +(startB - (e.clientY - startY) / 180).toFixed(2)));
        renderWorkstationCanvas();
      } else if (dragMode === 'ruler' && wsPacsState.activeDrag) {
        const { nx, ny } = toNorm(e);
        wsPacsState.activeDrag.x2 = nx;
        wsPacsState.activeDrag.y2 = ny;
        renderWorkstationCanvas();
      }
    });
    window.addEventListener('mouseup', () => {
      if (dragMode === 'ruler' && wsPacsState.activeDrag) {
        const r = wsPacsState.activeDrag;
        if (Math.hypot(r.x2 - r.x1, r.y2 - r.y1) > 0.01) {
          wsPacsState.rulers.push(r);
          const clr = document.getElementById('btnWsClearRulers');
          if (clr) clr.style.display = 'inline-flex';
        }
        wsPacsState.activeDrag = null;
        renderWorkstationCanvas();
      }
      dragMode = null;
    });
  };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', attach);
  else attach();
})();

// --------------------------------------------------------------------------
// 5B. Multi-Modal Viewport Engine (2D Orthogonal, 3D Mesh, Multi-Slice Stack)
// --------------------------------------------------------------------------
let currentViewportMode = '2d';
let threeScene = null, threeCamera = null, threeRenderer = null, threeControls = null;
let brainGroup = null, tumorMesh = null, tumorGlowMesh = null, cortexMeshes = [];
let calliperLines3D = null;
let is3dAutoRotate = true;
let threeAnimId = null;

let stackCinePlaying = false, stackCineTimer = null;
let currentStackSlice = 16;
const TOTAL_STACK_SLICES = 32;

function setViewportMode(mode) {
  currentViewportMode = mode;
  ['2d', '3d', 'stack'].forEach(m => {
    const btn = document.getElementById('btnMode' + (m === '2d' ? '2D' : m === '3d' ? '3D' : 'Stack'));
    if (btn) btn.classList.toggle('is-active', m === mode);
  });

  const v2d = document.getElementById('view2DContainer');
  const v3d = document.getElementById('view3DContainer');
  const vst = document.getElementById('viewStackContainer');

  if (v2d) v2d.style.display = (mode === '2d') ? 'flex' : 'none';
  if (v3d) v3d.style.display = (mode === '3d') ? 'flex' : 'none';
  if (vst) vst.style.display = (mode === 'stack') ? 'flex' : 'none';

  if (mode === '2d') {
    renderWorkstationCanvas();
  } else if (mode === '3d') {
    if (!threeScene) {
      initThreeDViewer();
    }
    update3DTumor(workstationCohort);
    setTimeout(onThreeResize, 50);
  } else if (mode === 'stack') {
    renderStackSlice(currentStackSlice);
  }
}

function initThreeDViewer() {
  const container = document.getElementById('threeCanvasMount');
  if (!container || typeof THREE === 'undefined') return;

  if (threeAnimId) {
    cancelAnimationFrame(threeAnimId);
    threeAnimId = null;
  }

  const w = container.clientWidth || 600;
  const h = container.clientHeight || 500;

  threeScene = new THREE.Scene();
  threeScene.background = new THREE.Color(0x020a0a);
  threeScene.fog = new THREE.FogExp2(0x020a0a, 0.04);

  threeCamera = new THREE.PerspectiveCamera(45, w / h, 0.1, 100);
  threeCamera.position.set(0, 1.8, 7.2);

  threeRenderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  threeRenderer.setSize(w, h);
  threeRenderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  container.innerHTML = '';
  container.appendChild(threeRenderer.domElement);

  // Lighting
  const ambientLight = new THREE.AmbientLight(0xffffff, 0.6);
  threeScene.add(ambientLight);

  const dirLight1 = new THREE.DirectionalLight(0x16aba9, 1.4);
  dirLight1.position.set(5, 8, 5);
  threeScene.add(dirLight1);

  const dirLight2 = new THREE.DirectionalLight(0x005453, 0.9);
  dirLight2.position.set(-5, -4, -4);
  threeScene.add(dirLight2);

  // Brain Group
  brainGroup = new THREE.Group();
  threeScene.add(brainGroup);

  // Procedural Dual-Hemisphere Cerebral Cortex
  cortexMeshes = [];
  const cortexMat = new THREE.MeshPhysicalMaterial({
    color: 0x16aba9,
    transparent: true,
    opacity: 0.30,
    roughness: 0.2,
    metalness: 0.1,
    transmission: 0.65,
    ior: 1.4,
    side: THREE.DoubleSide
  });

  const wireMat = new THREE.MeshBasicMaterial({
    color: 0x005453,
    wireframe: true,
    transparent: true,
    opacity: 0.12
  });

  [-0.78, 0.78].forEach((hemiX) => {
    const geo = new THREE.SphereGeometry(2.3, 40, 40);
    geo.scale(0.74, 0.92, 1.22);

    // Procedural Gyri & Sulci Displacement
    const pos = geo.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      const vx = pos.getX(i);
      const vy = pos.getY(i);
      const vz = pos.getZ(i);
      const noise = (Math.sin(vx * 5.5) * Math.cos(vy * 5.5) * Math.sin(vz * 4.5)) * 0.13;
      pos.setXYZ(i, vx + vx * noise, vy + vy * noise, vz + vz * noise);
    }
    geo.computeVertexNormals();

    const mesh = new THREE.Mesh(geo, cortexMat);
    mesh.position.x = hemiX;
    brainGroup.add(mesh);
    cortexMeshes.push(mesh);

    const wireMesh = new THREE.Mesh(geo, wireMat);
    wireMesh.position.x = hemiX;
    brainGroup.add(wireMesh);
  });

  // Base Radial Pedestal Grid
  const gridHelper = new THREE.PolarGridHelper(4.0, 16, 8, 32, 0x16aba9, 0x003333);
  gridHelper.position.y = -2.8;
  threeScene.add(gridHelper);

  // OrbitControls
  if (typeof THREE.OrbitControls !== 'undefined') {
    threeControls = new THREE.OrbitControls(threeCamera, threeRenderer.domElement);
    threeControls.enableDamping = true;
    threeControls.dampingFactor = 0.05;
    threeControls.maxDistance = 14;
    threeControls.minDistance = 3;
  }

  // Animation Loop
  function animate3D() {
    threeAnimId = requestAnimationFrame(animate3D);
    if (is3dAutoRotate && brainGroup) {
      brainGroup.rotation.y += 0.005;
    }
    if (threeControls) threeControls.update();
    threeRenderer.render(threeScene, threeCamera);
  }
  animate3D();
  window.addEventListener('resize', onThreeResize);
}

let eloquentHubsGroup = null;
let eloquentTetherLine = null;

function update3DTumor(cohortKey, customVol, customSubtype) {
  if (!threeScene || !brainGroup) return;

  // Remove existing tumor & eloquent meshes
  if (tumorMesh) brainGroup.remove(tumorMesh);
  if (tumorGlowMesh) brainGroup.remove(tumorGlowMesh);
  if (calliperLines3D) brainGroup.remove(calliperLines3D);
  if (eloquentHubsGroup) brainGroup.remove(eloquentHubsGroup);
  if (eloquentTetherLine) brainGroup.remove(eloquentTetherLine);

  let color = 0xef4444; // Glioblastoma red
  let emissive = 0xff4d4f;
  let pos = new THREE.Vector3(0.85, 0.35, 0.30);
  let baseRadius = 0.82;

  if (cohortKey === 'meningioma' || (customSubtype && customSubtype.includes('Menin'))) {
    color = 0x10b981;
    emissive = 0x34d399;
    pos = new THREE.Vector3(1.35, 0.90, 0.70);
    baseRadius = 0.65;
  } else if (cohortKey === 'pituitary' || (customSubtype && customSubtype.includes('Pitui'))) {
    color = 0xf59e0b;
    emissive = 0xfbbf24;
    pos = new THREE.Vector3(0.0, -0.85, 0.35);
    baseRadius = 0.52;
  }

  // Override with true segmented stereotactic centroid if present
  if (activeEloquentAtlas && Array.isArray(activeEloquentAtlas.coords_3d) && activeEloquentAtlas.coords_3d.length === 3) {
    pos = new THREE.Vector3(
      activeEloquentAtlas.coords_3d[0],
      activeEloquentAtlas.coords_3d[1],
      activeEloquentAtlas.coords_3d[2]
    );
  } else if (activeEloquentAtlas && Array.isArray(activeEloquentAtlas.coords3d)) {
    pos = new THREE.Vector3(
      activeEloquentAtlas.coords3d[0],
      activeEloquentAtlas.coords3d[1],
      activeEloquentAtlas.coords3d[2]
    );
  }

  if (customVol) {
    baseRadius = Math.max(0.35, Math.min(1.2, Math.cbrt(customVol / 34.0) * 0.8));
  }

  // Render Eloquent Functional Cortical Atlas Nodes
  eloquentHubsGroup = new THREE.Group();
  const atlasNodes = (activeEloquentAtlas && activeEloquentAtlas.hubs && activeEloquentAtlas.hubs.length > 0)
    ? activeEloquentAtlas.hubs
    : [
        { name: 'Primary Motor Cortex (Left)', coords_3d: [0.95, 1.05, 0.25], risk_level: 'CLOSE_PROXIMITY', clearance_mm: 9.4 },
        { name: 'Primary Motor Cortex (Right)', coords_3d: [-0.95, 1.05, 0.25], risk_level: 'SAFE_MARGIN', clearance_mm: 36.0 },
        { name: 'Broca Speech (IFG)', coords_3d: [1.45, 0.15, 1.15], risk_level: 'SAFE_MARGIN', clearance_mm: 18.2 },
        { name: 'Wernicke Language (STG)', coords_3d: [1.55, 0.20, -0.55], risk_level: 'SAFE_MARGIN', clearance_mm: 24.5 },
        { name: 'Optic Radiations', coords_3d: [0.0, -0.25, -1.65], risk_level: 'SAFE_MARGIN', clearance_mm: 28.0 },
        { name: 'Thalamus / Brainstem', coords_3d: [0.0, -0.45, -0.10], risk_level: 'SAFE_MARGIN', clearance_mm: 19.0 }
      ];

  let nearestNodeVec = null;
  atlasNodes.forEach((node, idx) => {
    const isDanger = node.risk_level === 'INFILTRATING';
    const isWarn = node.risk_level === 'CLOSE_PROXIMITY';
    const nodeColor = isDanger ? 0xf43f5e : isWarn ? 0xf59e0b : 0x38bdf8;
    const nodeGeo = new THREE.SphereGeometry(idx === 0 ? 0.22 : 0.17, 16, 16);
    const nodeMat = new THREE.MeshBasicMaterial({
      color: nodeColor,
      transparent: true,
      opacity: isDanger || isWarn ? 0.85 : 0.45,
      wireframe: !(isDanger || isWarn)
    });
    const nodeMesh = new THREE.Mesh(nodeGeo, nodeMat);
    const c3 = node.coords_3d || [0, 0, 0];
    nodeMesh.position.set(c3[0], c3[1], c3[2]);
    eloquentHubsGroup.add(nodeMesh);
    if (idx === 0) {
      nearestNodeVec = new THREE.Vector3(c3[0], c3[1], c3[2]);
    }
  });
  brainGroup.add(eloquentHubsGroup);

  // Proximity Tether Vector from Tumor Centroid to Nearest Critical Tract
  if (nearestNodeVec) {
    const tetherGeo = new THREE.BufferGeometry().setFromPoints([pos, nearestNodeVec]);
    const tetherMat = new THREE.LineDashedMaterial({
      color: 0xfbbf24,
      dashSize: 0.12,
      gapSize: 0.08
    });
    eloquentTetherLine = new THREE.LineSegments(tetherGeo, tetherMat);
    eloquentTetherLine.computeLineDistances();
    brainGroup.add(eloquentTetherLine);
  }

  const tumorGeo = new THREE.DodecahedronGeometry(baseRadius, 3);
  // Organic lobulation
  const tPos = tumorGeo.attributes.position;
  for (let i = 0; i < tPos.count; i++) {
    const x = tPos.getX(i), y = tPos.getY(i), z = tPos.getZ(i);
    const n = (Math.sin(x * 8) + Math.cos(y * 8) + Math.sin(z * 8)) * 0.08;
    tPos.setXYZ(i, x + n, y + n, z + n);
  }
  tumorGeo.computeVertexNormals();

  const tumorMat = new THREE.MeshStandardMaterial({
    color: color,
    emissive: emissive,
    emissiveIntensity: 0.6,
    roughness: 0.3,
    metalness: 0.1
  });
  tumorMesh = new THREE.Mesh(tumorGeo, tumorMat);
  tumorMesh.position.copy(pos);
  brainGroup.add(tumorMesh);

  // Outer Volumetric Halo Glow
  const glowGeo = tumorGeo.clone();
  glowGeo.scale(1.15, 1.15, 1.15);
  const glowMat = new THREE.MeshBasicMaterial({
    color: emissive,
    transparent: true,
    opacity: 0.25,
    wireframe: true
  });
  tumorGlowMesh = new THREE.Mesh(glowGeo, glowMat);
  tumorGlowMesh.position.copy(pos);
  brainGroup.add(tumorGlowMesh);

  // 3D Orthogonal Callipers
  const lineMat = new THREE.LineDashedMaterial({
    color: 0xffffff,
    dashSize: 0.15,
    gapSize: 0.1,
    linewidth: 1.5
  });
  const pts = [
    new THREE.Vector3(pos.x - baseRadius * 1.3, pos.y, pos.z),
    new THREE.Vector3(pos.x + baseRadius * 1.3, pos.y, pos.z),
    new THREE.Vector3(pos.x, pos.y - baseRadius * 1.3, pos.z),
    new THREE.Vector3(pos.x, pos.y + baseRadius * 1.3, pos.z)
  ];
  const lineGeo = new THREE.BufferGeometry().setFromPoints(pts);
  calliperLines3D = new THREE.LineSegments(lineGeo, lineMat);
  calliperLines3D.computeLineDistances();
  brainGroup.add(calliperLines3D);
}

function toggle3DAutoRotate() {
  is3dAutoRotate = !is3dAutoRotate;
  const btn = document.getElementById('btn3dAutoRotate');
  if (btn) btn.classList.toggle('is-active', is3dAutoRotate);
}

function update3DCortexOpacity(val) {
  const op = parseFloat(val) / 100.0;
  cortexMeshes.forEach(m => {
    if (m && m.material) m.material.opacity = op;
  });
}

function reset3DCamera() {
  if (threeCamera && threeControls && brainGroup) {
    threeCamera.position.set(0, 1.8, 7.2);
    threeControls.target.set(0, 0, 0);
    brainGroup.rotation.set(0, 0, 0);
  }
}

function onThreeResize() {
  const container = document.getElementById('threeCanvasMount');
  if (!container || !threeRenderer || !threeCamera) return;
  const w = container.clientWidth;
  const h = container.clientHeight;
  if (w && h) {
    threeCamera.aspect = w / h;
    threeCamera.updateProjectionMatrix();
    threeRenderer.setSize(w, h);
  }
}

// --------------------------------------------------------------------------
// 5C. Multi-Slice PACS Axial Stack Scrubber
// --------------------------------------------------------------------------
function onStackSliderChange(val) {
  currentStackSlice = parseInt(val, 10);
  const totalSlices = customStackSlices.length > 1 ? customStackSlices.length : TOTAL_STACK_SLICES;
  const label = document.getElementById('stackSliceLabel');
  const depth = document.getElementById('stackDepthLabel');
  if (label) label.textContent = customStackSlices.length > 1 ? `Slice ${currentStackSlice} / ${totalSlices} (3D Vol)` : `Slice ${currentStackSlice} / ${totalSlices}`;
  const zMm = (-24.0 + (currentStackSlice / totalSlices) * 52.0).toFixed(1);
  if (depth) depth.textContent = `Z: ${zMm >= 0 ? '+' : ''}${zMm} mm`;
  renderStackSlice(currentStackSlice);
}

function toggleStackCine() {
  stackCinePlaying = !stackCinePlaying;
  const btn = document.getElementById('btnStackCine');
  if (btn) {
    btn.innerHTML = stackCinePlaying ? '<i class="fa-solid fa-pause"></i> Pause' : '<i class="fa-solid fa-play"></i> Cine Play';
    btn.classList.toggle('is-active', stackCinePlaying);
  }

  if (stackCinePlaying) {
    stackCineTimer = setInterval(() => {
      const totalSlices = customStackSlices.length > 1 ? customStackSlices.length : TOTAL_STACK_SLICES;
      currentStackSlice = (currentStackSlice % totalSlices) + 1;
      const slider = document.getElementById('stackSlider');
      if (slider) slider.value = currentStackSlice;
      onStackSliderChange(currentStackSlice);
    }, 90);
  } else {
    if (stackCineTimer) clearInterval(stackCineTimer);
  }
}

function renderStackSlice(sliceIdx) {
  const canvas = document.getElementById('stackCanvas');
  const baseImg = (customStackSlices.length > 1)
    ? customStackSlices[Math.max(0, Math.min(sliceIdx - 1, customStackSlices.length - 1))]
    : workstationImg;
  if (!canvas || !baseImg) return;

  const w = canvas.clientWidth || 600;
  const h = canvas.clientHeight || 480;
  canvas.width = w;
  canvas.height = h;

  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, w, h);

  const imgW = baseImg.naturalWidth || 512;
  const imgH = baseImg.naturalHeight || 512;
  const ratio = Math.min(w / imgW, h / imgH);
  const drawW = imgW * ratio;
  const drawH = imgH * ratio;
  const dx = (w - drawW) / 2;
  const dy = (h - drawH) / 2;

  // Render MRI base (genuine 3D volume slice if available, else cohort reference)
  ctx.drawImage(baseImg, dx, dy, drawW, drawH);

  // Depth modulation: calculate slice distance from lesion centroid (assumed slice 16)
  const distFromCenter = Math.abs(sliceIdx - 16);
  const maxSpread = 10;

  if (distFromCenter < maxSpread) {
    const scaleFactor = Math.sqrt(1.0 - Math.pow(distFromCenter / maxSpread, 2));
    const c = COHORTS[workstationCohort] || COHORTS.glioma;
    const cx = dx + c.cx * drawW;
    const cy = dy + c.cy * drawH;
    const rx = c.rx * drawW * scaleFactor;
    const ry = c.ry * drawH * scaleFactor;

    ctx.save();
    ctx.beginPath();
    ctx.ellipse(cx, cy, rx, ry, c.angle || 0, 0, Math.PI * 2);
    ctx.fillStyle = `rgba(22, 171, 169, ${(0.45 * scaleFactor).toFixed(2)})`;
    ctx.fill();
    ctx.strokeStyle = '#16aba9';
    ctx.lineWidth = 2.5;
    ctx.stroke();

    // Calliper Tag
    if (distFromCenter <= 4) {
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = '#ffffff';
      ctx.beginPath();
      ctx.moveTo(cx - rx, cy); ctx.lineTo(cx + rx, cy);
      ctx.moveTo(cx, cy - ry); ctx.lineTo(cx, cy + ry);
      ctx.stroke();
    }
    ctx.restore();
  }

  // Crosshair HUD
  ctx.save();
  ctx.strokeStyle = 'rgba(22, 171, 169, 0.25)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(w / 2, 0); ctx.lineTo(w / 2, h);
  ctx.moveTo(0, h / 2); ctx.lineTo(w, h / 2);
  ctx.stroke();
  ctx.restore();
}

function renderShapWaterfall(attributions) {
  const container = document.getElementById('biopsyShapList');
  if (!container || !Array.isArray(attributions) || attributions.length === 0) return;
  const maxAbs = Math.max(...attributions.map(a => Math.abs(a.shap_value || 0.1)), 0.05);
  container.innerHTML = attributions.slice(0, 6).map(a => {
    const val = Number(a.shap_value || 0);
    const pct = Math.min(100, Math.max(8, (Math.abs(val) / maxAbs) * 100));
    const isRisk = (a.effect === 'risk_increasing') || val > 0;
    const color = isRisk ? '#ef4444' : '#10b981';
    const sign = val >= 0 ? '+' : '';
    return `
      <div class="shap-bar-row">
        <span class="mono" style="color: var(--pol-charcoal); overflow: hidden; text-overflow: ellipsis; white-space: nowrap;" title="${a.feature_name}">${a.feature_name}</span>
        <div class="shap-track"><div class="shap-fill" style="width: ${pct.toFixed(0)}%; background: ${color};"></div></div>
        <span class="mono" style="color: ${color}; text-align: right;">${sign}${val.toFixed(3)}</span>
      </div>
    `;
  }).join('');
}

async function handleWorkstationUpload(e) {
  const file = e.target.files[0];
  if (!file) return;
  await processUploadedScanFile(file);
}

async function runLiveSampleInference() {
  try {
    showToast('Loading Sample MRI', 'Executing live neural & radiogenomic pipeline...', 'info');
    const res = await fetch('/samples/glioma_sample.png');
    if (!res.ok) throw new Error('Sample scan unavailable');
    const blob = await res.blob();
    const sampleFile = new File([blob], 'glioma_sample_live.png', { type: 'image/png' });
    await processUploadedScanFile(sampleFile);
  } catch (err) {
    showToast('Live Demo Error', err.message || 'Unable to run sample inference', 'error');
  }
}

async function processUploadedScanFile(file) {
  if (!file) return;
  if (file.size === 0) {
    showToast('Invalid Scan File', 'Selected file is 0 bytes. Please choose a valid MRI or DICOM.', 'error');
    return;
  }
  if (file.size > 35 * 1024 * 1024) {
    showToast('File Too Large', 'Maximum scan size is 35 MB.', 'error');
    return;
  }

  activeCustomFile = file;
  customStackSlices = [];

  // Read calibration & clinical covariates
  const ageVal = parseFloat(document.getElementById('wsPatientAge')?.value || '54');
  const sexVal = document.getElementById('wsPatientSex')?.value || 'MALE';
  const thickVal = parseFloat(document.getElementById('wsSliceThickness')?.value || '3.0');
  const spaceVal = parseFloat(document.getElementById('wsPixelSpacing')?.value || '0.8');
  const ptIdInput = (document.getElementById('wsPatientIdInput')?.value || '').trim();

  // Immediate preview in canvas
  const reader = new FileReader();
  reader.onload = (loadEvt) => {
    const tempImg = new Image();
    tempImg.onload = () => {
      workstationImg = tempImg;
      customMaskImg = null;
      customCamImg = null;
      renderWorkstationCanvas();
    };
    tempImg.src = loadEvt.target.result;
  };
  reader.readAsDataURL(file);

  // Activate Holographic HUD Clinical Scanner Overlay
  const hud = document.getElementById('scanHudOverlay');
  const ticker = document.getElementById('hudTickerText');
  const progBar = document.getElementById('hudScanProgressBar');
  if (hud) hud.classList.add('is-scanning');

  let tickerTimer = null;
  if (ticker && progBar) {
    const steps = [
      { text: "Decompressing DICOM header & normalizing 512×512 tensor...", pct: 28 },
      { text: "Executing DenseNet-121 dual-head neural forward pass...", pct: 58 },
      { text: "Computing Eloquent Cortex clearance & 48 IBSI radiomics...", pct: 82 },
      { text: "Generating WHO CNS5 Bayesian posteriors & RANO axes...", pct: 98 }
    ];
    let stepIdx = 0;
    ticker.textContent = steps[0].text;
    progBar.style.width = `${steps[0].pct}%`;
    tickerTimer = setInterval(() => {
      stepIdx = (stepIdx + 1) % steps.length;
      ticker.textContent = steps[stepIdx].text;
      progBar.style.width = `${steps[stepIdx].pct}%`;
    }, 450);
  }

  // Update telemetry to loading state
  const classEl = document.getElementById('wsClass');
  const confEl = document.getElementById('wsConfidence');
  const barEl = document.getElementById('wsBar');
  if (classEl) classEl.textContent = 'Analyzing...';
  if (confEl) confEl.textContent = 'Computing Tensors...';
  if (barEl) barEl.style.width = '60%';

  const diagForm = new FormData();
  diagForm.append('file', file);
  const diagQuery = new URLSearchParams({
    slice_thickness_mm: String(thickVal),
    pixel_spacing_mm: String(spaceVal)
  });
  if (ptIdInput) diagQuery.set('patient_id', ptIdInput);

  try {
    // 1. Trigger Diagnostic Pipeline (async job queue for heavy 3D/DICOM/MAT volumes)
    const isHeavyVolume = file.size > 512 * 1024 || /\.(nii|gz|dcm|mat)$/i.test(file.name);
    let diagRes;
    let diagData = null;

    if (isHeavyVolume) {
      const jobRes = await fetch(`/api/v1/jobs/diagnose?${diagQuery.toString()}`, {
        method: 'POST',
        body: diagForm
      });
      if (jobRes.ok) {
        const jobInfo = await jobRes.json();
        const jobId = jobInfo.job_id;
        for (let attempt = 0; attempt < 90; attempt++) {
          await new Promise(r => setTimeout(r, 350));
          const poll = await fetch(`/api/v1/jobs/${encodeURIComponent(jobId)}`);
          if (!poll.ok) break;
          const st = await poll.json();
          if (progBar && st.progress) progBar.style.width = `${st.progress}%`;
          if (ticker && st.status === 'processing') ticker.textContent = `Worker executing 3D inference (${st.progress}%)...`;
          if (st.status === 'completed' && st.result) {
            diagRes = { ok: true };
            diagData = st.result;
            break;
          }
          if (st.status === 'failed') {
            throw new Error(st.error || 'Background inference failed');
          }
        }
      }
    } else {
      diagRes = await fetch(`/api/v1/diagnose?${diagQuery.toString()}`, {
        method: 'POST',
        body: diagForm
      });
      if (diagRes.ok) diagData = await diagRes.json();
    }

    if (diagRes && diagRes.ok && diagData) {
      const sub = diagData.diagnostic?.predicted_tumor_type || 'Inferred Subtype';
      const conf = (diagData.diagnostic?.confidence || 0.95) * 100;

      if (tickerTimer) clearInterval(tickerTimer);
      if (hud) hud.classList.remove('is-scanning');

      if (classEl) {
        classEl.textContent = sub;
        classEl.className = 'telemetry-class ' + (sub.toLowerCase().includes('glio') ? 'glioma' : sub.toLowerCase().includes('menin') ? 'meningioma' : 'pituitary');
      }
      animateNumberCounter('wsConfidence', 0, conf, 600);
      if (barEl) barEl.style.width = `${conf.toFixed(1)}%`;

      // Bind Conformal Prediction Set & Selective Triage Gate
      const cSet = diagData.diagnostic?.conformal_prediction_set || [sub];
      const confSetEl = document.getElementById('wsConformal');
      if (confSetEl) confSetEl.textContent = `{${cSet.join(', ')}} (${cSet.length === 1 ? 'Singleton' : 'Set'})`;
      const triEl = document.getElementById('wsTriageBadge');
      if (triEl && diagData.selective_triage) {
        const isAuto = diagData.selective_triage.is_selective_approved;
        triEl.textContent = isAuto ? 'AUTOMATED SIGN-OFF' : (diagData.selective_triage.triage_priority || 'NEUROPATHOLOGIST TRIAGE');
        triEl.style.color = isAuto ? 'var(--pol-deep-green)' : 'var(--pol-coral)';
      }

      // Bind Exact Backend RANO Callipers & Eloquent Atlas
      const q = diagData.quantification || {};
      const rc = q.rano_callipers || {};
      const maj = Number(rc.major_axis_mm || 0);
      const min = Number(rc.minor_axis_mm || 0);
      const vol = Number(q.estimated_volume_cm3 || 0);

      customRano = {
        major: maj,
        minor: min,
        volume: vol,
        majorLine: rc.major_line || [],
        minorLine: rc.minor_line || []
      };

      activeEloquentAtlas = q.eloquent_atlas || null;
      if (activeEloquentAtlas) {
        renderEloquentUI(activeEloquentAtlas);
      }

      // Display DICOM acquisition metadata strip when available
      const metaBar = document.getElementById('wsDicomMetaBar');
      if (metaBar) {
        const dm = diagData.dicom_metadata || {};
        const parts = [];
        if (dm.modality) parts.push(`MOD: ${dm.modality}`);
        if (dm.manufacturer) parts.push(dm.manufacturer);
        if (dm.magnetic_field_strength) parts.push(`${dm.magnetic_field_strength}T`);
        if (dm.slice_thickness_mm) parts.push(`${Number(dm.slice_thickness_mm).toFixed(1)}mm`);
        if (parts.length > 0) {
          metaBar.textContent = `DICOM · ${parts.join(' · ')}`;
          metaBar.style.display = 'block';
        } else {
          metaBar.style.display = 'none';
        }
      }

      // Bind multi-slice 3D NIfTI/DICOM stack when returned by backend
      if (Array.isArray(diagData.slice_stack_base64) && diagData.slice_stack_base64.length > 1) {
        customStackSlices = diagData.slice_stack_base64.map(b64 => {
          const im = new Image();
          im.src = `data:image/png;base64,${b64}`;
          return im;
        });
        const stackSlider = document.getElementById('stackSlider');
        if (stackSlider) {
          stackSlider.max = String(customStackSlices.length);
          currentStackSlice = Math.ceil(customStackSlices.length / 2);
          stackSlider.value = String(currentStackSlice);
          onStackSliderChange(currentStackSlice);
        }
      }

      // Sync Workstation Counterfactual Resection Simulator for uploaded scan
      wsSimState.initialVol = vol;
      const initVolEl = document.getElementById('wsSimInitialVol');
      if (initVolEl) initVolEl.textContent = `${vol.toFixed(2)} cm³`;
      updateWorkstationSimulator();

      // Update Follow-up inputs in RANO Serial Comparator automatically
      const rFollowMaj = document.getElementById('ranoFollowMaj');
      const rFollowMin = document.getElementById('ranoFollowMin');
      if (rFollowMaj && maj > 0) rFollowMaj.value = maj.toFixed(1);
      if (rFollowMin && min > 0) rFollowMin.value = min.toFixed(1);

      if (currentViewportMode === '3d') {
        update3DTumor('custom', vol, sub);
      } else if (currentViewportMode === 'stack') {
        renderStackSlice(currentStackSlice);
      }

      const majEl = document.getElementById('wsMajor');
      const minEl = document.getElementById('wsMinor');
      const volEl = document.getElementById('wsVolume');
      if (majEl) majEl.textContent = `${maj.toFixed(1)} mm`;
      if (minEl) minEl.textContent = `${min.toFixed(1)} mm`;
      if (volEl) volEl.textContent = `${vol.toFixed(2)} cm³`;

      // Load both neural segmentation mask and Grad-CAM attention overlay
      if (diagData.mask_base64) {
        const maskImg = new Image();
        maskImg.onload = () => {
          customMaskImg = maskImg;
          renderWorkstationCanvas();
        };
        maskImg.src = 'data:image/jpeg;base64,' + diagData.mask_base64;
      }
      if (diagData.gradcam_base64) {
        const camImg = new Image();
        camImg.onload = () => {
          customCamImg = camImg;
          renderWorkstationCanvas();
        };
        camImg.src = 'data:image/jpeg;base64,' + diagData.gradcam_base64;
      }

      // Append immediate record row into Registry view
      const pId = ptIdInput || diagData.dicom_metadata?.patient_id || `PT-${Math.floor(10000 + Math.random() * 90000)}`;
      registryRecordsMap[pId] = {
        patient_id: pId,
        filename: file.name,
        predicted_tumor_type: sub,
        confidence: diagData.diagnostic?.confidence || 0.95,
        estimated_volume_cm3: vol,
        rano_callipers: rc,
        resectability_index: activeEloquentAtlas?.resectability_index,
        dominant_tract_at_risk: activeEloquentAtlas?.dominant_tract_at_risk
      };
      loadActiveCaseNotes(pId);
      showToast('Inference Complete', `${sub} (${conf.toFixed(1)}%) · Volume ${vol.toFixed(2)} cm³`, 'success');

      const tbody = document.getElementById('registryTableBody');
      if (tbody) {
        const newRow = document.createElement('tr');
        newRow.style.borderBottom = '1px solid var(--pol-border-subtle)';
        newRow.style.background = 'rgba(22, 171, 169, 0.08)';
        newRow.innerHTML = `
          <td style="padding: 12px 14px;" class="mono">${pId}</td>
          <td style="padding: 12px 14px;">${file.name}</td>
          <td style="padding: 12px 14px; font-weight: 700; color: var(--pol-deep-green);">${sub}</td>
          <td style="padding: 12px 14px;" class="mono">${conf.toFixed(1)}%</td>
          <td style="padding: 12px 14px;" class="mono">${maj.toFixed(1)} × ${min.toFixed(1)} mm</td>
          <td style="padding: 12px 14px;"><span class="brand-badge"><span class="pulse-dot"></span> Verified</span></td>
          <td style="padding: 12px 14px; text-align: right;">
            <button class="btn btn-secondary" style="padding: 4px 10px; font-size: 0.76rem;" onclick="loadRegistryCase('${pId}')">
              <i class="fa-solid fa-eye"></i> View
            </button>
          </td>
        `;
        tbody.insertBefore(newRow, tbody.firstChild);
      }

      // 2. Trigger WHO CNS5 Radiogenomic Profiler using calibrated covariates
      const radForm = new FormData();
      radForm.append('file', file);
      const radQuery = new URLSearchParams({
        patient_age: String(ageVal),
        patient_sex: sexVal,
        is_gbm: String(sub.toLowerCase().includes('glio'))
      });
      const radRes = await fetch(`/api/v1/radiogenomics?${radQuery.toString()}`, {
        method: 'POST',
        body: radForm
      });

      if (radRes.ok) {
        const radData = await radRes.json();
        const idhStr = `${radData.idh_status} (${((radData.idh_mutation_probability || 0) * 100).toFixed(1)}%)`;
        const codStr = `${radData.codeletion_1p19q_status} (${((radData.codeletion_1p19q_probability || 0) * 100).toFixed(1)}%)`;

        const idhEl = document.getElementById('wsIdh');
        const codEl = document.getElementById('wsCodeletion');
        const bIdh = document.getElementById('biopsyIdh');
        const bCodel = document.getElementById('biopsyCodel');
        const bWho = document.getElementById('biopsyWhoSubtype');
        const bRisk = document.getElementById('biopsyRiskTier');
        const bBaseOs = document.getElementById('biopsyBaseOs');

        if (idhEl) idhEl.textContent = idhStr;
        if (codEl) codEl.textContent = codStr;
        if (bIdh) bIdh.textContent = idhStr;
        if (bCodel) bCodel.textContent = codStr;
        if (bWho && radData.who_2021_subtype) bWho.textContent = radData.who_2021_subtype;
        if (bRisk && radData.risk_tier) bRisk.textContent = `${radData.risk_tier} (g=${Number(radData.deepsurv_hazard_score || 0).toFixed(2)})`;
        if (bBaseOs && radData.median_overall_survival_months) bBaseOs.textContent = `${Number(radData.median_overall_survival_months).toFixed(1)} Months`;

        wsSimState.idh = (radData.idh_status || '').includes('Mut') ? 'MUT' : 'WT';
        renderShapWaterfall(radData.shap_attributions);
        updateWorkstationSimulator();
      }
    }
  } catch (err) {
    if (tickerTimer) clearInterval(tickerTimer);
    if (hud) hud.classList.remove('is-scanning');
    console.warn('Live API inference error:', err);
  }
}

function animateNumberCounter(elemId, start, end, duration) {
  const el = document.getElementById(elemId);
  if (!el) return;
  const startTime = performance.now();
  function step(now) {
    const progress = Math.min((now - startTime) / duration, 1);
    const ease = 1 - Math.pow(1 - progress, 3); // cubic ease-out
    const current = start + ease * (end - start);
    el.textContent = `${current.toFixed(1)}%`;
    if (progress < 1) requestAnimationFrame(step);
  }
  requestAnimationFrame(step);
}

function copyModelHash(btn) {
  const hash = "728e97161aabc3b49d9a571d85cf5b47e17a157557e25b67f5a0ad40b29e94bd";
  if (navigator.clipboard) {
    navigator.clipboard.writeText(hash).then(() => {
      const orig = btn.innerHTML;
      btn.innerHTML = '<i class="fa-solid fa-check" style="color: #10b981;"></i> Copied!';
      btn.style.borderColor = '#10b981';
      setTimeout(() => {
        btn.innerHTML = orig;
        btn.style.borderColor = '';
      }, 2000);
    });
  }
}

let registryRecordsMap = {};

function toggleWsFullscreen() {
  const grid = document.getElementById('tabContent-viewport');
  const btn = document.getElementById('btnWsFullscreen');
  if (!grid) return;
  const isFull = grid.classList.toggle('is-fullscreen');
  if (btn) btn.innerHTML = isFull ? '<i class="fa-solid fa-compress"></i>' : '<i class="fa-solid fa-expand"></i>';
  setTimeout(() => {
    if (currentViewportMode === '2d') renderWorkstationCanvas();
    else if (currentViewportMode === '3d') onThreeResize();
    else if (currentViewportMode === 'stack') renderStackSlice(currentStackSlice);
  }, 60);
}

function getActiveCaseId() {
  if (activeCustomFile) return activeCustomFile.name;
  return COHORTS[workstationCohort]?.caseId?.split(' ')[0] || 'PT-8812';
}

function getAuthHeaders() {
  const tok = sessionStorage.getItem('sulcus_session_token');
  return tok ? { Authorization: `Bearer ${tok}` } : {};
}

let _notesSaveTimer = null;

function saveActiveCaseNotes() {
  const inp = document.getElementById('wsCaseNotesInput');
  const status = document.getElementById('wsNotesStatus');
  if (!inp) return;
  const caseId = getActiveCaseId();
  try {
    const notes = JSON.parse(localStorage.getItem('sulcus_case_notes') || '{}');
    notes[caseId] = inp.value;
    localStorage.setItem('sulcus_case_notes', JSON.stringify(notes));
    if (status) status.textContent = 'Saving...';
  } catch (_) {}

  if (_notesSaveTimer) clearTimeout(_notesSaveTimer);
  _notesSaveTimer = setTimeout(async () => {
    try {
      const res = await fetch('/api/v1/patient-notes', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
        body: JSON.stringify({
          patient_id: caseId,
          note: inp.value,
          actor_id: currentClinicianProfile?.shortName || 'attending_physician'
        })
      });
      if (res.status === 403) {
        if (status) status.textContent = 'Local only (Viewer)';
      } else {
        if (status) status.textContent = res.ok ? 'Synced' : 'Saved locally';
      }
    } catch (_) {
      if (status) status.textContent = 'Saved locally';
    }
  }, 550);
}

function loadActiveCaseNotes(caseKey, serverNote = null) {
  const inp = document.getElementById('wsCaseNotesInput');
  const status = document.getElementById('wsNotesStatus');
  if (!inp) return;
  try {
    const notes = JSON.parse(localStorage.getItem('sulcus_case_notes') || '{}');
    if (typeof serverNote === 'string' && serverNote.trim().length > 0) {
      inp.value = serverNote;
      notes[caseKey] = serverNote;
      localStorage.setItem('sulcus_case_notes', JSON.stringify(notes));
      if (status) status.textContent = 'Synced';
    } else {
      inp.value = notes[caseKey] || '';
      if (status) status.textContent = inp.value ? 'Saved' : 'Auto-saved';
    }
  } catch (_) {}
}

function loadRegistryCase(patientId) {
  const rec = registryRecordsMap[patientId];
  if (!rec) {
    switchWorkstationTab('viewport');
    return;
  }
  const sub = rec.predicted_tumor_type || 'Glioma';
  const baseKey = sub.toLowerCase().includes('menin') ? 'meningioma' : sub.toLowerCase().includes('pitui') ? 'pituitary' : 'glioma';
  loadWorkstationScan(baseKey);

  // Fetch the patient's actual stored imaging artifact if archived
  if (rec.scan_image_url) {
    const patientImg = new Image();
    patientImg.crossOrigin = 'anonymous';
    patientImg.onload = () => {
      workstationImg = patientImg;
      customMaskImg = null;
      customCamImg = null;
      renderWorkstationCanvas();
    };
    patientImg.src = rec.scan_image_url;
  }

  // Override with actual stored telemetry for that patient
  const conf = rec.confidence ? (Number(rec.confidence) * 100) : 94.2;
  const rc = rec.rano_callipers || {};
  const maj = Number(rc.major_axis_mm || 36.0);
  const min = Number(rc.minor_axis_mm || 24.0);
  const vol = Number(rec.estimated_volume_cm3 || 24.0);

  document.getElementById('wsClass').textContent = sub;
  document.getElementById('wsConfidence').textContent = `${conf.toFixed(1)}%`;
  document.getElementById('wsBar').style.width = `${conf.toFixed(1)}%`;
  document.getElementById('wsMajor').textContent = `${maj.toFixed(1)} mm`;
  document.getElementById('wsMinor').textContent = `${min.toFixed(1)} mm`;
  document.getElementById('wsVolume').textContent = `${vol.toFixed(2)} cm³`;
  if (rec.resectability_index !== undefined && rec.resectability_index !== null) {
    document.getElementById('wsResectability').textContent = `${Number(rec.resectability_index).toFixed(1)} / 100`;
  }
  if (rec.dominant_tract_at_risk) {
    document.getElementById('wsNearestTract').textContent = rec.dominant_tract_at_risk;
  }
  wsSimState.initialVol = vol;
  const initVolEl = document.getElementById('wsSimInitialVol');
  if (initVolEl) initVolEl.textContent = `${vol.toFixed(2)} cm³`;
  updateWorkstationSimulator();
  loadActiveCaseNotes(patientId, rec.attending_notes);

  switchWorkstationTab('viewport');
  showToast(`Loaded Case ${patientId}`, `${sub} (${conf.toFixed(1)}% confidence · ${vol.toFixed(1)} cm³)`, 'success');
}

function updateRegistryEmptyState() {
  const tbody = document.getElementById('registryTableBody');
  if (!tbody) return;
  const existingEmpty = document.getElementById('registryEmptyRow');
  if (existingEmpty) existingEmpty.remove();
  const visible = Array.from(tbody.querySelectorAll('tr')).filter(r => r.style.display !== 'none');
  if (visible.length === 0) {
    const tr = document.createElement('tr');
    tr.id = 'registryEmptyRow';
    tr.innerHTML = `<td colspan="7" style="padding: 28px; text-align: center; color: var(--pol-ink-muted);">No matching patient studies found. <button class="btn-copy-hash" onclick="document.getElementById('pacsSearchInput').value=''; filterRegistryCohort('all');">Clear Filters</button></td>`;
    tbody.appendChild(tr);
  }
}

function filterRegistryTable() {
  const input = document.getElementById('pacsSearchInput');
  if (!input) return;
  const query = input.value.toLowerCase().trim();
  const rows = document.querySelectorAll('#registryTableBody tr:not(#registryEmptyRow)');
  rows.forEach(row => {
    const text = row.textContent.toLowerCase();
    row.style.display = text.includes(query) ? '' : 'none';
  });
  updateRegistryEmptyState();
}

function filterRegistryCohort(type) {
  const chips = ['all', 'Glioma', 'Meningioma', 'Pituitary'];
  chips.forEach(c => {
    const chipEl = document.getElementById('filter' + (c === 'all' ? 'All' : c));
    if (chipEl) chipEl.classList.toggle('is-active', (type === 'all' && c === 'all') || (type === c));
  });
  const rows = document.querySelectorAll('#registryTableBody tr:not(#registryEmptyRow)');
  rows.forEach(row => {
    if (type === 'all') {
      row.style.display = '';
    } else {
      const text = row.textContent;
      row.style.display = text.includes(type) ? '' : 'none';
    }
  });
  updateRegistryEmptyState();
}

async function fetchLiveRegistry() {
  const statusEl = document.getElementById('registrySyncStatus');
  const tbody = document.getElementById('registryTableBody');
  if (statusEl) statusEl.innerHTML = '<span class="pulse-dot"></span> Syncing Archive...';
  try {
    const res = await fetch('/api/v1/registry?limit=25');
    if (!res.ok) return;
    const data = await res.json();
    if (tbody && Array.isArray(data.records) && data.records.length > 0) {
      const baselineIds = new Set(['PT-8812', 'PT-4109', 'PT-2291']);
      tbody.querySelectorAll('tr[data-dynamo="true"]').forEach(el => el.remove());

      data.records.slice().reverse().forEach(rec => {
        if (!rec.patient_id || baselineIds.has(rec.patient_id)) return;
        registryRecordsMap[rec.patient_id] = rec;
        const sub = rec.predicted_tumor_type || 'Unknown';
        const conf = rec.confidence ? `${(Number(rec.confidence) * 100).toFixed(1)}%` : '—';
        const rc = rec.rano_callipers || {};
        const ranoStr = (rc.major_axis_mm && rc.minor_axis_mm) ? `${Number(rc.major_axis_mm).toFixed(1)} × ${Number(rc.minor_axis_mm).toFixed(1)} mm` : '—';
        const tr = document.createElement('tr');
        tr.setAttribute('data-dynamo', 'true');
        tr.style.borderBottom = '1px solid var(--pol-border-subtle)';
        tr.innerHTML = `
          <td style="padding: 12px 14px;" class="mono">${rec.patient_id}</td>
          <td style="padding: 12px 14px;">${rec.filename || 'mri_scan.dcm'}</td>
          <td style="padding: 12px 14px; font-weight: 700; color: var(--pol-deep-green);">${sub}</td>
          <td style="padding: 12px 14px;" class="mono">${conf}</td>
          <td style="padding: 12px 14px;" class="mono">${ranoStr}</td>
          <td style="padding: 12px 14px;"><span class="brand-badge"><span class="pulse-dot"></span> Synced</span></td>
          <td style="padding: 12px 14px; text-align: right; white-space: nowrap;">
            <button class="btn btn-secondary" style="padding: 4px 10px; font-size: 0.76rem; margin-right: 4px;" onclick="loadRegistryCase('${rec.patient_id}')">
              <i class="fa-solid fa-eye"></i> View
            </button>
            <button class="btn btn-secondary" style="padding: 4px 8px; font-size: 0.76rem; color: var(--pol-coral);" title="Remove case" onclick="deleteRegistryCase('${rec.patient_id}')">
              <i class="fa-solid fa-trash-can"></i>
            </button>
          </td>
        `;
        tbody.insertBefore(tr, tbody.firstChild);
      });
      populateRanoCaseSelectors(data.records);
    }
    if (statusEl) statusEl.innerHTML = `<span class="pulse-dot"></span> Encrypted Archive (${data.total_records || 0} Cases)`;
  } catch (err) {
    if (statusEl) statusEl.innerHTML = '<span class="pulse-dot"></span> Reference Cohort';
  }
}

async function deleteRegistryCase(patientId) {
  if (!patientId) return;
  try {
    const actor = encodeURIComponent(currentClinicianProfile?.shortName || 'attending_physician');
    const res = await fetch(`/api/v1/registry/${encodeURIComponent(patientId)}?actor_id=${actor}`, {
      method: 'DELETE',
      headers: { ...getAuthHeaders() }
    });
    if (res.status === 403) {
      showToast('Attending NPI Required', 'Sign in with an Attending NPI (not Guest Viewer) to delete records.', 'error');
      return;
    }
    if (res.ok) {
      delete registryRecordsMap[patientId];
      showToast('Case Removed', `${patientId} removed from active registry.`, 'success');
      fetchLiveRegistry();
    } else {
      showToast('Delete Failed', `Could not remove ${patientId}.`, 'error');
    }
  } catch (err) {
    showToast('Network Error', 'Unable to contact clinical registry.', 'error');
  }
}

let cachedAuditEvents = [];

function formatAuditDetails(ev) {
  const d = ev.details || {};
  const parts = [];
  if (d.patient_id) parts.push(`Case ${d.patient_id}`);
  if (d.predicted_subtype) parts.push(`Subtype: ${d.predicted_subtype}`);
  if (d.resectability_index !== undefined && d.resectability_index !== null) {
    parts.push(`Resectability: ${Number(d.resectability_index).toFixed(1)}/100`);
  }
  if (d.note_length !== undefined) parts.push(`Impressions updated (${d.note_length} chars)`);
  if (d.size_bytes) parts.push(`Dossier PDF (${(Number(d.size_bytes) / 1024).toFixed(0)} KB)`);
  return parts.length > 0 ? parts.join(' · ') : 'Clinical session verified';
}

function formatAuditActor(actorId) {
  if (!actorId || actorId === 'attending_physician') return currentClinicianProfile.shortName || 'Attending MD';
  return actorId;
}

function formatAuditEventLabel(eventType) {
  const map = {
    DIAGNOSTIC_INFERENCE: 'Diagnostic Inference',
    PDF_DOSSIER_GENERATED: 'Tumor Board PDF Export',
    CLINICAL_NOTE_SAVED: 'Attending Note Saved',
    CASE_NOTE_SAVED: 'Attending Note Saved',
    CASE_ARCHIVED_OR_DELETED: 'Registry Case Removed',
    REGISTRY_CASE_DELETED: 'Registry Case Removed'
  };
  return map[eventType] || eventType || 'Clinical Event';
}

function filterAuditEvents() {
  const tbody = document.getElementById('auditEventsBody');
  if (!tbody) return;
  const typeFilter = (document.getElementById('auditFilterSelect')?.value || 'all').toUpperCase();
  const query = (document.getElementById('auditSearchInput')?.value || '').toLowerCase().trim();

  const filtered = cachedAuditEvents.filter(ev => {
    const et = (ev.event_type || '').toUpperCase();
    if (typeFilter !== 'ALL' && !et.includes(typeFilter)) return false;
    if (query) {
      const hay = `${ev.timestamp || ''} ${formatAuditEventLabel(ev.event_type)} ${formatAuditActor(ev.actor_id)} ${formatAuditDetails(ev)}`.toLowerCase();
      if (!hay.includes(query)) return false;
    }
    return true;
  });

  if (filtered.length === 0) {
    tbody.innerHTML = '<tr><td colspan="4" style="padding: 14px; color: var(--pol-ink-muted); text-align: center;">No matching compliance events found.</td></tr>';
    return;
  }

  tbody.innerHTML = filtered.map(ev => {
    const ts = (ev.timestamp || '').replace('T', ' ').slice(0, 19);
    const summary = formatAuditDetails(ev);
    const actor = formatAuditActor(ev.actor_id);
    const label = formatAuditEventLabel(ev.event_type);
    return `
      <tr style="border-bottom: 1px solid var(--pol-border-subtle);">
        <td style="padding: 10px 14px; white-space: nowrap;" class="mono">${ts}</td>
        <td style="padding: 10px 14px; font-weight: 700; color: var(--pol-deep-green); white-space: nowrap;">${label}</td>
        <td style="padding: 10px 14px; white-space: nowrap;">${actor}</td>
        <td style="padding: 10px 14px; font-size: 0.82rem; color: var(--pol-ink-body);">${summary}</td>
      </tr>
    `;
  }).join('');
}

async function fetchLiveAuditEvents() {
  const tbody = document.getElementById('auditEventsBody');
  if (!tbody) return;
  try {
    const res = await fetch('/api/v1/audit-events?limit=30');
    if (!res.ok) return;
    const data = await res.json();
    cachedAuditEvents = Array.isArray(data.events) ? data.events : [];
    if (cachedAuditEvents.length === 0) {
      tbody.innerHTML = '<tr><td colspan="4" style="padding: 14px; color: var(--pol-ink-muted); text-align: center;">No compliance events logged yet. Upload an MRI or export a dossier PDF to record an event.</td></tr>';
      return;
    }
    filterAuditEvents();
  } catch (err) {
    tbody.innerHTML = '<tr><td colspan="4" style="padding: 14px; color: var(--pol-ink-muted); text-align: center;">Compliance log ready.</td></tr>';
  }
}

let ranoBaseImg = null;
let ranoFollowImg = null;

function populateRanoCaseSelectors(records) {
  const baseSel = document.getElementById('ranoBaseCaseSelect');
  const followSel = document.getElementById('ranoFollowCaseSelect');
  if (!baseSel || !followSel) return;
  const baselineOpts = `
    <option value="glioma">PT-8812 · Glioblastoma (38.5 × 26.2 mm)</option>
    <option value="meningioma">PT-4109 · Meningioma (28.4 × 24.1 mm)</option>
    <option value="pituitary">PT-2291 · Pituitary (16.2 × 13.8 mm)</option>
  `;
  const dynamicOpts = (records || []).filter(r => r.patient_id && !['PT-8812', 'PT-4109', 'PT-2291'].includes(r.patient_id)).map(r => {
    const rc = r.rano_callipers || {};
    const maj = Number(rc.major_axis_mm || 30).toFixed(1);
    const min = Number(rc.minor_axis_mm || 20).toFixed(1);
    return `<option value="${r.patient_id}">${r.patient_id} · ${r.predicted_tumor_type || 'Case'} (${maj} × ${min} mm)</option>`;
  }).join('');
  baseSel.innerHTML = baselineOpts + dynamicOpts;
  followSel.innerHTML = baselineOpts + dynamicOpts;
}

function applyRanoCaseSelection(which) {
  const sel = document.getElementById(which === 'base' ? 'ranoBaseCaseSelect' : 'ranoFollowCaseSelect');
  if (!sel) return;
  const val = sel.value;
  const cohortMap = {
    glioma: { maj: 38.5, min: 26.2, img: '/samples/glioma_sample.png' },
    meningioma: { maj: 28.4, min: 24.1, img: '/samples/meningioma_sample.png' },
    pituitary: { maj: 16.2, min: 13.8, img: '/samples/pituitary_sample.png' }
  };
  let maj = 32.0, min = 22.0, imgSrc = '/samples/glioma_sample.png';
  if (cohortMap[val]) {
    maj = cohortMap[val].maj; min = cohortMap[val].min; imgSrc = cohortMap[val].img;
  } else if (registryRecordsMap[val]) {
    const rec = registryRecordsMap[val];
    const rc = rec.rano_callipers || {};
    maj = Number(rc.major_axis_mm || 32.0);
    min = Number(rc.minor_axis_mm || 22.0);
    imgSrc = rec.scan_image_url || '/samples/glioma_sample.png';
  }
  const majInput = document.getElementById(which === 'base' ? 'ranoBaseMaj' : 'ranoFollowMaj');
  const minInput = document.getElementById(which === 'base' ? 'ranoBaseMin' : 'ranoFollowMin');
  if (majInput) majInput.value = maj.toFixed(1);
  if (minInput) minInput.value = min.toFixed(1);

  const img = new Image();
  img.crossOrigin = 'anonymous';
  img.onload = () => {
    if (which === 'base') ranoBaseImg = img;
    else ranoFollowImg = img;
    evaluateRanoSerial();
  };
  img.src = imgSrc;
}

function drawRanoCompareCanvas(canvasId, majMm, minMm, accentColor, label) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  // Render real MRI scan underneath when loaded, else subtle cranial contour
  const bgImg = canvasId === 'ranoBaseCanvas' ? ranoBaseImg : ranoFollowImg;
  ctx.fillStyle = '#09110e';
  ctx.fillRect(0, 0, w, h);
  if (bgImg && bgImg.complete && bgImg.naturalWidth > 0) {
    const ratio = Math.min(w / bgImg.naturalWidth, h / bgImg.naturalHeight);
    const dw = bgImg.naturalWidth * ratio;
    const dh = bgImg.naturalHeight * ratio;
    ctx.drawImage(bgImg, (w - dw) / 2, (h - dh) / 2, dw, dh);
  } else {
    ctx.strokeStyle = 'rgba(138, 214, 181, 0.16)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.ellipse(w / 2, h / 2, w * 0.34, h * 0.42, 0, 0, Math.PI * 2);
    ctx.stroke();
  }

  // Scale lesion relative to 65mm max viewport reference
  const rx = Math.max(8, Math.min(w * 0.28, (majMm / 65) * (w * 0.28)));
  const ry = Math.max(6, Math.min(h * 0.30, (minMm / 65) * (h * 0.30)));
  const cx = w * 0.56;
  const cy = h * 0.46;

  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(-0.22);
  ctx.fillStyle = accentColor === '#8ad6b5' ? 'rgba(138, 214, 181, 0.22)' : 'rgba(246, 185, 120, 0.24)';
  ctx.strokeStyle = accentColor;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.ellipse(0, 0, rx, ry, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();

  // Orthogonal RANO axes
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(-rx, 0);
  ctx.lineTo(rx, 0);
  ctx.moveTo(0, -ry);
  ctx.lineTo(0, ry);
  ctx.stroke();
  ctx.restore();

  ctx.fillStyle = '#cde6da';
  ctx.font = '11px "JetBrains Mono", monospace';
  ctx.fillText(`${label}: ${majMm.toFixed(1)}×${minMm.toFixed(1)} mm`, 10, h - 10);
}

async function evaluateRanoSerial() {
  const baseMaj = parseFloat(document.getElementById('ranoBaseMaj')?.value || '32.0');
  const baseMin = parseFloat(document.getElementById('ranoBaseMin')?.value || '22.0');
  const folMaj = parseFloat(document.getElementById('ranoFollowMaj')?.value || '38.5');
  const folMin = parseFloat(document.getElementById('ranoFollowMin')?.value || '26.0');
  const weeks = parseFloat(document.getElementById('ranoWeeks')?.value || '10');
  const postRt = Boolean(document.getElementById('ranoPostRt')?.checked);

  drawRanoCompareCanvas('ranoBaseCanvas', baseMaj, baseMin, '#8ad6b5', 'T₀');
  drawRanoCompareCanvas('ranoFollowCanvas', folMaj, folMin, '#f6b978', 'T₁');

  const payload = {
    baseline_major_mm: baseMaj,
    baseline_minor_mm: baseMin,
    baseline_volume_cm3: +((baseMaj * baseMin * 0.45) / 100.0).toFixed(2),
    followup_major_mm: folMaj,
    followup_minor_mm: folMin,
    followup_volume_cm3: +((folMaj * folMin * 0.48) / 100.0).toFixed(2),
    interval_weeks: weeks,
    post_radiation: postRt,
    idh_mutant: wsSimState.idh === 'MUT'
  };

  try {
    const res = await fetch('/api/v1/rano-serial', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    if (!res.ok) return;
    const d = await res.json();
    const badge = document.getElementById('ranoStatusBadge');
    const rat = document.getElementById('ranoRationaleText');
    const del = document.getElementById('ranoDeltaMetric');
    const vel = document.getElementById('ranoVelocityMetric');

    if (badge) {
      badge.className = 'eloquent-pill ' + (d.pseudoprogression_watch ? 'is-mod' : d.rano_status === 'PD' ? 'is-high' : 'is-safe');
      badge.textContent = d.pseudoprogression_watch ? `${d.rano_status} + PSEUDOPROGRESSION WATCH` : `${d.rano_status} · ${d.rano_label.toUpperCase()}`;
    }
    if (rat) rat.textContent = d.clinical_rationale;
    if (del) del.textContent = `${d.product_delta_pct >= 0 ? '+' : ''}${d.product_delta_pct.toFixed(1)}% Product`;
    if (vel) vel.textContent = `${d.volume_velocity_cm3_per_month >= 0 ? '+' : ''}${d.volume_velocity_cm3_per_month.toFixed(2)} cm³/mo`;
  } catch (err) {
    console.warn('RANO serial check failed:', err);
  }
}

// Command Palette (⌘K / Ctrl+K)
function openCommandPalette() {
  const bd = document.getElementById('cmdkBackdrop');
  if (!bd) return;
  bd.classList.add('is-open');
  const inp = document.getElementById('cmdkInput');
  if (inp) {
    inp.value = '';
    filterCommandPalette();
    setTimeout(() => inp.focus(), 40);
  }
}

function closeCommandPalette() {
  const bd = document.getElementById('cmdkBackdrop');
  if (bd) bd.classList.remove('is-open');
}

function closeCommandPaletteOnBackdrop(e) {
  if (e.target.id === 'cmdkBackdrop') closeCommandPalette();
}

function filterCommandPalette() {
  const q = (document.getElementById('cmdkInput')?.value || '').toLowerCase().trim();
  document.querySelectorAll('#cmdkList .cmdk-item').forEach(btn => {
    btn.style.display = btn.textContent.toLowerCase().includes(q) ? 'flex' : 'none';
  });
}

function execCmd(fn) {
  closeCommandPalette();
  if (typeof fn === 'function') fn();
}

let _lastPdfBlobUrl = null;

async function fetchTumorBoardDossierBlob() {
  const formData = new FormData();
  if (activeCustomFile) {
    formData.append('file', activeCustomFile, activeCustomFile.name);
  } else {
    const sampleRes = await fetch('/samples/glioma_sample.png');
    const sampleBlob = await sampleRes.blob();
    formData.append('file', sampleBlob, 'glioma_sample.png');
  }

  const adjList = [];
  if (wsSimState.stupp) adjList.push('Stupp (RT+TMZ)');
  if (wsSimState.ttfields) adjList.push('TTFields');
  if (wsSimState.lomustine) adjList.push('Lomustine');
  const adjStr = adjList.length > 0 ? adjList.join(' + ') : 'Observation / Salvage';
  const attendingNotes = (document.getElementById('wsCaseNotesInput')?.value || '').trim();

  const params = new URLSearchParams({
    patient_age: String(document.getElementById('wsPatientAge')?.value || '54'),
    patient_sex: document.getElementById('wsPatientSex')?.value || 'MALE',
    slice_thickness_mm: String(document.getElementById('wsSliceThickness')?.value || '3.0'),
    pixel_spacing_mm: String(document.getElementById('wsPixelSpacing')?.value || '0.8'),
    target_eor_pct: String(wsSimState.eor || 98),
    adjuvant_regimen: adjStr
  });
  if (attendingNotes) params.set('attending_notes', attendingNotes);

  const pdfRes = await fetch(`/api/v1/export-report?${params.toString()}`, {
    method: 'POST',
    body: formData
  });
  if (!pdfRes.ok) throw new Error('Unable to generate Tumor Board PDF');
  return await pdfRes.blob();
}

function exportFhirReport() {
  const caseId = getActiveCaseId();
  const signed = Boolean(document.getElementById('wsAttendingSignoff')?.checked);
  const bundle = {
    resourceType: 'DiagnosticReport',
    id: `sulcus-${caseId}-${Date.now()}`,
    status: signed ? 'final' : 'preliminary',
    category: [{ coding: [{ system: 'http://terminology.hl7.org/CodeSystem/v2-0074', code: 'RAD', display: 'Radiology' }] }],
    code: { text: 'Brain MRI Neuro-Oncology Radiogenomic & Volumetric Assessment (WHO CNS5)' },
    subject: { reference: `Patient/${caseId}` },
    effectiveDateTime: new Date().toISOString(),
    performer: [{ display: currentClinicianProfile?.fullName || 'Attending Neuro-Oncologist' }],
    conclusion: [
      `Classification: ${document.getElementById('wsClass')?.textContent || 'N/A'} (${document.getElementById('wsConfidence')?.textContent || 'N/A'})`,
      `RANO Axes: ${document.getElementById('wsMajor')?.textContent || '—'} × ${document.getElementById('wsMinor')?.textContent || '—'}`,
      `Volume: ${document.getElementById('wsVolume')?.textContent || '—'}`,
      `Resectability Index: ${document.getElementById('wsResectability')?.textContent || '—'}`,
      `Nearest Eloquent Tract: ${document.getElementById('wsNearestTract')?.textContent || '—'}`,
      `IDH1: ${document.getElementById('wsIdh')?.textContent || '—'} | 1p/19q: ${document.getElementById('wsCodeletion')?.textContent || '—'}`,
      `Attending Notes: ${(document.getElementById('wsCaseNotesInput')?.value || '').trim() || 'None'}`
    ].join(' | '),
    extension: [
      { url: 'https://sulcus.ai/fhir/attending-signoff', valueBoolean: signed },
      { url: 'https://sulcus.ai/fhir/hipaa-phi-redacted', valueBoolean: true }
    ]
  };
  const blob = new Blob([JSON.stringify(bundle, null, 2)], { type: 'application/fhir+json' });
  const url = window.URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `FHIR_DiagnosticReport_${caseId}.json`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.URL.revokeObjectURL(url);
  showToast('FHIR Exported', `HL7 FHIR R4 DiagnosticReport (${bundle.status}) downloaded.`, 'success');
}

function closePdfPreviewModal() {
  const bd = document.getElementById('pdfPreviewModalBackdrop');
  const frame = document.getElementById('pdfPreviewFrame');
  if (frame) {
    frame.src = 'about:blank';
    frame.style.display = 'none';
  }
  if (bd) bd.classList.remove('is-open');
}

async function previewTumorBoardDossier() {
  const btn = event?.currentTarget;
  const origText = btn ? btn.innerHTML : '';
  if (btn) btn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Rendering...';
  try {
    const pdfBlob = await fetchTumorBoardDossierBlob();
    if (_lastPdfBlobUrl) window.URL.revokeObjectURL(_lastPdfBlobUrl);
    _lastPdfBlobUrl = window.URL.createObjectURL(pdfBlob);
    const frame = document.getElementById('pdfPreviewFrame');
    const bd = document.getElementById('pdfPreviewModalBackdrop');
    if (frame) {
      frame.style.display = 'block';
      frame.src = _lastPdfBlobUrl;
    }
    if (bd) bd.classList.add('is-open');
  } catch (err) {
    showToast('Preview Failed', 'Unable to render Tumor Board PDF preview.', 'error');
  } finally {
    if (btn) btn.innerHTML = origText;
  }
}

async function downloadTumorBoardDossier() {
  const btn = event?.currentTarget || document.querySelector('button[onclick*="downloadTumorBoardDossier"]');
  const origText = btn ? btn.innerHTML : '';
  if (btn) btn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Generating Dossier...';

  try {
    const pdfBlob = await fetchTumorBoardDossierBlob();
    const url = window.URL.createObjectURL(pdfBlob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `Tumor_Board_Dossier_${Date.now()}.pdf`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    window.URL.revokeObjectURL(url);
    showToast('Dossier Exported', 'Signed Multidisciplinary Tumor Board PDF downloaded.', 'success');
  } catch (err) {
    console.error('PDF export error:', err);
    showToast('Export Error', 'Network interruption while exporting Tumor Board PDF.', 'error');
  } finally {
    if (btn) btn.innerHTML = origText;
  }
}

// --------------------------------------------------------------------------
// 6. Initialization & Polpharma Biologics Smooth Inertial Engine
// --------------------------------------------------------------------------
let lenis = null;

function initLenis() {
  if (typeof Lenis !== 'undefined') {
    lenis = new Lenis({
      duration: 1.2,
      easing: (t) => Math.min(1, 1.001 - Math.pow(2, -10 * t)),
      smoothWheel: true
    });

    function raf(time) {
      lenis.raf(time);
      requestAnimationFrame(raf);
    }
    requestAnimationFrame(raf);
  }
}

function initBottleParallax() {
  window.addEventListener('scroll', () => {
    const scrollY = window.scrollY || window.pageYOffset;
    const ambientBottle = document.getElementById('ambientBottle');
    const heroBottle = document.getElementById('heroBottle');
    const footerBottle = document.getElementById('footerRevealBottle');

    if (ambientBottle) {
      const rot = -8 + (scrollY * 0.035);
      const translateY = scrollY * 0.16;
      ambientBottle.style.transform = `translate3d(0, ${translateY}px, 0) rotate(${rot}deg)`;
    }

    if (heroBottle) {
      const heroRot = 4 - (scrollY * 0.025);
      heroBottle.style.transform = `translate3d(0, ${scrollY * 0.08}px, 0) rotate(${heroRot}deg)`;
    }

    if (footerBottle) {
      const footerRot = -4 + (scrollY * 0.015);
      footerBottle.style.transform = `rotate(${footerRot}deg)`;
    }
  }, { passive: true });
}

// Theme, Profile Dropdown, Settings & Elite Scroll Choreography
function applyTheme(theme) {
  document.documentElement.setAttribute('data-theme', theme);
  localStorage.setItem('sulcus_theme', theme);
  const iconCls = theme === 'dark' ? 'fa-solid fa-sun' : 'fa-solid fa-moon';
  ['btnThemeLanding', 'btnThemeWorkstation'].forEach(id => {
    const btn = document.getElementById(id);
    if (btn) btn.innerHTML = `<i class="${iconCls}"></i>`;
  });
}

function toggleTheme() {
  const cur = document.documentElement.getAttribute('data-theme') || 'light';
  applyTheme(cur === 'dark' ? 'light' : 'dark');
}

function toggleProfileDropdown(e) {
  if (e) e.stopPropagation();
  const dd = document.getElementById('profileDropdown');
  if (dd) dd.classList.toggle('is-open');
}

function closeProfileDropdown() {
  const dd = document.getElementById('profileDropdown');
  if (dd) dd.classList.remove('is-open');
}

function openSettingsModal() {
  const bd = document.getElementById('settingsModalBackdrop');
  if (bd) bd.classList.add('is-open');
}

function closeSettingsModal() {
  const bd = document.getElementById('settingsModalBackdrop');
  if (bd) bd.classList.remove('is-open');
}

function saveClinicalSettings() {
  const thick = document.getElementById('prefSliceThickness')?.value || '3.0';
  const autoRano = document.getElementById('prefAutoRano')?.checked ?? true;
  const reduced = document.getElementById('prefReducedMotion')?.checked ?? false;

  localStorage.setItem('sulcus_prefs', JSON.stringify({ thick, autoRano, reduced }));

  const wsThick = document.getElementById('wsSliceThickness');
  if (wsThick) wsThick.value = thick;

  wsPacsState.showRano = autoRano;
  const ranoBtn = document.getElementById('btnWsRano');
  if (ranoBtn) ranoBtn.classList.toggle('is-active', autoRano);

  document.body.classList.toggle('reduced-motion', reduced);
  renderWorkstationCanvas();
}

function loadClinicalSettings() {
  const savedTheme = localStorage.getItem('sulcus_theme') || 'light';
  applyTheme(savedTheme);
  try {
    const raw = localStorage.getItem('sulcus_prefs');
    if (!raw) return;
    const prefs = JSON.parse(raw);
    if (prefs.thick) {
      const pThick = document.getElementById('prefSliceThickness');
      const wsThick = document.getElementById('wsSliceThickness');
      if (pThick) pThick.value = prefs.thick;
      if (wsThick) wsThick.value = prefs.thick;
    }
    if (typeof prefs.autoRano === 'boolean') {
      const pRano = document.getElementById('prefAutoRano');
      if (pRano) pRano.checked = prefs.autoRano;
      wsPacsState.showRano = prefs.autoRano;
    }
    if (typeof prefs.reduced === 'boolean') {
      const pRed = document.getElementById('prefReducedMotion');
      if (pRed) pRed.checked = prefs.reduced;
      document.body.classList.toggle('reduced-motion', prefs.reduced);
    }
  } catch (_) {}
}

function initScrollReveal() {
  const targets = document.querySelectorAll('.proof-strip, .lens-showcase, .bento-card, .biopsy-card, .footer-bottle-reveal');
  if (!('IntersectionObserver' in window) || document.body.classList.contains('reduced-motion')) return;
  targets.forEach((el, idx) => {
    if (!el.closest('#stage-workstation')) {
      el.classList.add('reveal-up');
      el.style.transitionDelay = `${Math.min((idx % 4) * 70, 210)}ms`;
    }
  });
  const obs = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
      if (entry.isIntersecting) {
        entry.target.classList.add('is-visible');
        obs.unobserve(entry.target);
      }
    });
  }, { threshold: 0.08, rootMargin: '0px 0px -30px 0px' });
  targets.forEach(el => {
    if (el.classList.contains('reveal-up')) obs.observe(el);
  });
}

function initDragAndDropUpload() {
  const targets = [document.getElementById('workstationDropzone'), document.getElementById('workstationCenter')];
  const overlay = document.getElementById('wsDropOverlay');
  targets.forEach(el => {
    if (!el) return;
    el.addEventListener('dragover', (e) => {
      e.preventDefault();
      if (overlay) overlay.classList.add('is-dragging');
    });
    el.addEventListener('dragleave', (e) => {
      if (e.relatedTarget && el.contains(e.relatedTarget)) return;
      if (overlay) overlay.classList.remove('is-dragging');
    });
    el.addEventListener('drop', (e) => {
      e.preventDefault();
      if (overlay) overlay.classList.remove('is-dragging');
      const file = e.dataTransfer?.files?.[0];
      if (file) processUploadedScanFile(file);
    });
  });
}

function initAppleMotion() {
  if (document.body.classList.contains('reduced-motion')) return;
  document.querySelectorAll('.bento-card').forEach(card => {
    card.addEventListener('mousemove', (e) => {
      const rect = card.getBoundingClientRect();
      card.style.setProperty('--mx', `${e.clientX - rect.left}px`);
      card.style.setProperty('--my', `${e.clientY - rect.top}px`);
    });
  });

  const specimen = document.getElementById('heroSpecimenFrame');
  if (specimen) {
    specimen.addEventListener('mousemove', (e) => {
      const r = specimen.getBoundingClientRect();
      const rx = ((e.clientY - r.top) / r.height - 0.5) * -8;
      const ry = ((e.clientX - r.left) / r.width - 0.5) * 8;
      specimen.style.transform = `perspective(900px) rotateX(${rx.toFixed(2)}deg) rotateY(${ry.toFixed(2)}deg)`;
    });
    specimen.addEventListener('mouseleave', () => {
      specimen.style.transform = 'perspective(900px) rotateX(0deg) rotateY(0deg)';
    });
  }
}

function handleHashNavigation() {
  const hash = window.location.hash || '';
  if (hash.startsWith('#/workstation')) {
    const savedSession = sessionStorage.getItem('sulcus_clinician');
    if (savedSession) {
      try {
        currentClinicianProfile = JSON.parse(savedSession);
        const av = document.getElementById('profileAvatarInitials');
        const sn = document.getElementById('profileShortName');
        const fn = document.getElementById('profileFullName');
        const nb = document.getElementById('profileNpiBadge');
        if (av) av.textContent = currentClinicianProfile.initials;
        if (sn) sn.textContent = currentClinicianProfile.shortName;
        if (fn) fn.textContent = currentClinicianProfile.name;
        if (nb) nb.textContent = `${currentClinicianProfile.npi} · ${currentClinicianProfile.role}`;
      } catch (_) {}
    }
    const tab = hash.split('/')[2] || 'viewport';
    enterWorkstationImmediate(tab);
  }
}

window.addEventListener('DOMContentLoaded', () => {
  loadClinicalSettings();
  initLenis();
  initBottleParallax();
  initScrollReveal();
  initAppleMotion();
  initDragAndDropUpload();
  loadLensCohort('glioma');
  initWipeSlider();
  updateSurvivalSimulator();
  updateWorkstationSimulator();
  handleHashNavigation();

  window.addEventListener('hashchange', handleHashNavigation);

  document.addEventListener('click', (e) => {
    if (!e.target.closest('.profile-menu-wrap')) {
      closeProfileDropdown();
    }
  });

  // Smooth inertial navigation for anchor links
  document.querySelectorAll('a[href^="#"]').forEach(anchor => {
    anchor.addEventListener('click', function(e) {
      const targetId = this.getAttribute('href');
      if (targetId && targetId !== '#') {
        const targetEl = document.querySelector(targetId);
        if (targetEl) {
          e.preventDefault();
          if (lenis) {
            lenis.scrollTo(targetEl);
          } else {
            targetEl.scrollIntoView({ behavior: 'smooth' });
          }
        }
      }
    });
  });

  window.addEventListener('keydown', (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
      e.preventDefault();
      openCommandPalette();
    } else if (e.key === 'Escape') {
      closeCommandPalette();
    } else if (e.key.toLowerCase() === 'z' && !['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName)) {
      if (document.getElementById('stage-workstation')?.classList.contains('is-active')) {
        resetWsZoom();
      }
    } else if (e.key.toLowerCase() === 'f' && !['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName)) {
      if (document.getElementById('stage-workstation')?.classList.contains('is-active')) {
        toggleWsFullscreen();
      }
    }
  });

  window.addEventListener('resize', () => {
    syncCanvasSizes();
    renderLens();
    if (document.getElementById('stage-workstation')?.classList.contains('is-active')) {
      if (currentViewportMode === '2d') {
        renderWorkstationCanvas();
      } else if (currentViewportMode === '3d') {
        onThreeResize();
      } else if (currentViewportMode === 'stack') {
        renderStackSlice(currentStackSlice);
      }
    }
  });
});
