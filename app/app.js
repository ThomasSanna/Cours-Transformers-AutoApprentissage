/* ── Révision Transformers – App ───────────────────────────────────────── */

const STORAGE_KEY = 'tr-revision-progress';

/* ── State ────────────────────────────────────────────────────────────── */
let data = null;
let view = 'dashboard';
let courseId = null;
let qcmIdx = 0;
let qcmAnswers = {};

/* ── Load data ────────────────────────────────────────────────────────── */
async function init() {
  try {
    const res = await fetch('data.json');
    data = await res.json();
  } catch (e) {
    document.getElementById('app').innerHTML =
      `<div class="err">Erreur chargement data.json.<br>Lance le projet avec un serveur HTTP :<br><code>python -m http.server</code></div>`;
    return;
  }
  window.addEventListener('hashchange', route);
  route();
}

/* ── Router ───────────────────────────────────────────────────────────── */
function route() {
  const hash = location.hash.slice(1) || 'dashboard';
  const parts = hash.split('/');
  view = parts[0];
  courseId = parts[1] || null;
  render(parts);
}

/* ── Render dispatch ──────────────────────────────────────────────────── */
function render(parts) {
  const app = document.getElementById('app');
  if (!data) return;
  switch (view) {
    case 'dashboard': renderDashboard(app); break;
    case 'course':    renderCourse(app, courseId); break;
    case 'qcm':
      (parts && parts[2] === 'results') ? renderQcmResults(app, courseId) : renderQcm(app, courseId);
      break;
    default:          renderDashboard(app);
  }
}

/* ── Progress helpers ─────────────────────────────────────────────────── */
function getProgress() {
  try { return JSON.parse(localStorage.getItem(STORAGE_KEY)) || {}; }
  catch { return {}; }
}
function saveProgress(p) { localStorage.setItem(STORAGE_KEY, JSON.stringify(p)); }

function markQcmDone(cId) {
  const p = getProgress(); p.qcm = p.qcm || {}; p.qcm[cId] = true; saveProgress(p);
}
function toggleTpDone(cId) {
  const p = getProgress(); p.tp = p.tp || {}; p.tp[cId] = !p.tp[cId]; saveProgress(p);
}
function togglePdfDone(cId) {
  const p = getProgress(); p.pdf = p.pdf || {}; p.pdf[cId] = !p.pdf[cId]; saveProgress(p);
}
function isQcmDone(cId) { const p = getProgress(); return p.qcm && p.qcm[cId]; }
function isTpDone(cId)  { const p = getProgress(); return p.tp && p.tp[cId]; }
function isPdfDone(cId) { const p = getProgress(); return p.pdf && p.pdf[cId]; }

function getCourseProgress(c) {
  let total = 0, done = 0;
  if (c.hasPdf) { total++; if (isPdfDone(c.id)) done++; }
  if (c.hasTp)  { total++; if (isTpDone(c.id)) done++; }
  if (c.hasQcm) { total++; if (isQcmDone(c.id)) done++; }
  return { total, done, pct: total ? Math.round(done/total*100) : 0 };
}

function getGlobalProgress() {
  let total = 0, done = 0;
  for (const c of data.courses) { const p = getCourseProgress(c); total += p.total; done += p.done; }
  return { total, done, pct: total ? Math.round(done/total*100) : 0 };
}

/* ── Dashboard ────────────────────────────────────────────────────────── */
const DIFFICULTY_COLORS = { facile: '#22c55e', moyen: '#eab308', difficile: '#ef4444' };

function renderDashboard(app) {
  const gp = getGlobalProgress();
  app.innerHTML = `
    <header class="topbar">
      <a href="#dashboard" class="logo">🧠 Révision Transformers</a>
      <span class="badge">${data.totalCourses} séances · ${data.totalQcmQuestions} QCM</span>
    </header>
    <main class="main">
      <section class="global-progress">
        <div class="gp-card">
          <h2>Progression globale</h2>
          <div class="gp-bar-wrap"><div class="gp-bar" style="width:${gp.pct}%"></div></div>
          <span class="gp-text">${gp.done}/${gp.total} ressources complétées</span>
        </div>
      </section>
      ${data.blocks.map(b => renderBlock(b)).join('')}
    </main>`;
}

function renderBlock(block) {
  const courses = data.courses.filter(c =>
    c.session >= block.sessionStart && c.session <= block.sessionEnd
  );
  if (!courses.length) return '';
  return `
    <section class="block">
      <h2 class="block-title">${block.label}</h2>
      <div class="course-grid">${courses.map(c => renderCard(c)).join('')}</div>
    </section>`;
}

function renderCard(c) {
  const p = getCourseProgress(c);
  const color = p.pct === 100 ? '#22c55e' : p.pct > 0 ? '#eab308' : '#6b7280';
  return `
    <a href="#course/${c.id}" class="card">
      <div class="card-head">
        <span class="card-num">S${String(c.session).padStart(2,'0')}</span>
        <span class="card-check" style="color:${color}">${p.pct === 100 ? '✓' : p.pct > 0 ? '◷' : '○'}</span>
      </div>
      <h3 class="card-title">${c.title}</h3>
      <div class="card-meta">
        ${c.hasPdf ? '<span class="tag pdf">PDF</span>' : ''}
        ${c.hasTp ? '<span class="tag tp">TP</span>' : ''}
        ${c.hasQcm ? `<span class="tag qcm">QCM (${c.qcmCount})</span>` : ''}
        ${c.hasExos ? '<span class="tag exos">Exos</span>' : ''}
      </div>
      <div class="card-bar-wrap"><div class="card-bar" style="width:${p.pct}%;background:${color}"></div></div>
    </a>`;
}

/* ── Course detail ────────────────────────────────────────────────────── */
function renderCourse(app, cId) {
  const c = data.courses.find(x => x.id === cId);
  if (!c) { renderDashboard(app); return; }
  const p = getCourseProgress(c);
  app.innerHTML = `
    <header class="topbar">
      <a href="#dashboard" class="logo">🧠</a>
      <span class="top-title">Séance ${c.session} : ${c.title}</span>
    </header>
    <main class="main course-detail">
      <a href="#dashboard" class="back">← Retour au tableau de bord</a>
      <section class="detail-header">
        <h1>Séance ${c.session} : ${c.title}</h1>
        <div class="detail-progress">
          <div class="gp-bar-wrap"><div class="gp-bar" style="width:${p.pct}%"></div></div>
          <span>${p.done}/${p.total} complété</span>
        </div>
      </section>
      <div class="resources">
        ${c.hasPdf ? `
          <div class="res-card ${isPdfDone(c.id) ? 'done' : ''}">
            <div class="res-icon">📄</div>
            <div class="res-body">
              <h3>Support de cours</h3>
              <p>Cours au format PDF</p>
              <div class="res-actions">
                <a href="../${c.pdfPath}" target="_blank" class="btn btn-primary">📂 Ouvrir le PDF</a>
                <button onclick="togglePdf('${c.id}')" class="btn btn-sm">${isPdfDone(c.id) ? '✓ Fait' : 'Marquer fait'}</button>
              </div>
            </div>
          </div>` : ''}
        ${c.hasTp ? `
          <div class="res-card ${isTpDone(c.id) ? 'done' : ''}">
            <div class="res-icon">💻</div>
            <div class="res-body">
              <h3>Travaux pratiques</h3>
              <p>Notebook Jupyter</p>
              <div class="res-actions">
                <a href="../${c.tpPath}" target="_blank" class="btn btn-primary">📂 Ouvrir le TP</a>
                <button onclick="toggleTp('${c.id}')" class="btn btn-sm">${isTpDone(c.id) ? '✓ Fait' : 'Marquer fait'}</button>
              </div>
            </div>
          </div>` : ''}
        ${c.hasQcm ? `
          <div class="res-card ${isQcmDone(c.id) ? 'done' : ''}">
            <div class="res-icon">❓</div>
            <div class="res-body">
              <h3>QCM</h3>
              <p>${c.qcmCount} questions · ${c.qcmModule || ''}</p>
              <div class="res-actions">
                <a href="#" onclick="startQcm('${c.id}');return false" class="btn btn-accent">${isQcmDone(c.id) ? '🔁 Refaire le QCM' : '▶  Commencer le QCM'}</a>
              </div>
            </div>
          </div>` : ''}
        ${c.hasExos ? `
          <div class="res-card">
            <div class="res-icon">✏️</div>
            <div class="res-body">
              <h3>Exercices</h3>
              <p>${c.exosPath}</p>
              <div class="res-actions">
                <a href="../${c.exosPath}" target="_blank" class="btn btn-primary">📂 Voir les exercices</a>
              </div>
            </div>
          </div>` : ''}
      </div>
    </main>`;
}

/* ── QCM mode ─────────────────────────────────────────────────────────── */
function renderQcm(app, cId) {
  const c = data.courses.find(x => x.id === cId);
  if (!c || !c.hasQcm) { renderDashboard(app); return; }
  const qs = c.questions;
  const q = qs[qcmIdx];
  if (!q) { renderQcmResults(app, cId); return; }

  const selected = qcmAnswers[q.id] || '';
  app.innerHTML = `
    <header class="topbar">
      <a href="#course/${c.id}" class="logo">🧠</a>
      <span class="top-title">QCM · ${c.title}</span>
    </header>
    <main class="main qcm-view">
      <div class="qcm-header">
        <span class="qcm-counter">Question ${qcmIdx+1}/${qs.length}</span>
        <div class="gp-bar-wrap"><div class="gp-bar" style="width:${(qcmIdx+1)/qs.length*100}%"></div></div>
      </div>
      <div class="qcm-card">
        <div class="qcm-question">
          <span class="diff-badge" style="background:${DIFFICULTY_COLORS[q.difficulty] || '#6b7280'}">${q.difficulty}</span>
          <p>${q.q}</p>
        </div>
        <div class="qcm-options">
          ${q.options.map((opt, i) => {
            const letter = String.fromCharCode(97 + i);
            return `<button class="opt-btn ${selected === letter ? 'selected' : ''}" onclick="selectOpt('${letter}')">
              <span class="opt-letter">${letter}</span>
              <span class="opt-text">${opt.replace(/^[a-d]\)\s*/, '')}</span>
            </button>`;
          }).join('')}
        </div>
      </div>
      <div class="qcm-nav">
        <button class="btn" onclick="prevQ()" ${qcmIdx === 0 ? 'disabled' : ''}>← Précédente</button>
        <button class="btn btn-accent" onclick="nextQ()" ${!selected ? 'disabled' : ''}>
          ${qcmIdx === qs.length - 1 ? 'Voir les résultats →' : 'Suivante →'}
        </button>
      </div>
    </main>`;
}

/* ── QCM results ──────────────────────────────────────────────────────── */
function renderQcmResults(app, cId) {
  const c = data.courses.find(x => x.id === cId);
  if (!c || !c.hasQcm) { renderDashboard(app); return; }

  let correct = 0;
  const details = c.questions.map(q => {
    const ans = qcmAnswers[q.id] || '';
    const isRight = ans === q.answer;
    if (isRight) correct++;
    return { ...q, userAnswer: ans, isRight };
  });
  const pct = Math.round(correct / details.length * 100);
  const grade = pct >= 80 ? 'Excellent !' : pct >= 60 ? 'Bien !' : pct >= 40 ? 'Peut mieux faire' : 'À revoir';

  markQcmDone(cId);

  app.innerHTML = `
    <header class="topbar">
      <a href="#course/${c.id}" class="logo">🧠</a>
      <span class="top-title">Résultats · ${c.title}</span>
    </header>
    <main class="main results-view">
      <div class="results-summary">
        <div class="results-score ${pct >= 80 ? 'great' : pct >= 60 ? 'good' : 'meh'}">${pct}%</div>
        <h2>${grade}</h2>
        <p>${correct}/${details.length} bonnes réponses</p>
        <div class="results-actions">
          <a href="#" onclick="startQcm('${c.id}');return false" class="btn btn-accent">🔁 Refaire le QCM</a>
          <a href="#course/${c.id}" class="btn">← Revenir au cours</a>
        </div>
      </div>
      <div class="results-details">
        ${details.map((q, i) => `
          <div class="result-item ${q.isRight ? 'right' : 'wrong'}">
            <div class="ri-head"><span class="ri-num">${i+1}</span><span class="ri-verdict">${q.isRight ? '✓' : '✗'}</span></div>
            <div class="ri-body">
              <p class="ri-q">${q.q}</p>
              <p class="ri-ans">Ta réponse : <strong>${q.userAnswer || '—'}</strong></p>
              ${!q.isRight ? `<p class="ri-correct">Bonne réponse : <strong>${q.answer}</strong></p>` : ''}
              <p class="ri-explain">${q.explanation}</p>
            </div>
          </div>`).join('')}
      </div>
      <div class="results-actions bottom">
        <a href="#" onclick="startQcm('${c.id}');return false" class="btn btn-accent">🔁 Refaire le QCM</a>
        <a href="#course/${c.id}" class="btn">← Revenir au cours</a>
      </div>
    </main>`;
}

/* ── Global actions (referenced from HTML) ────────────────────────────── */
window.startQcm = function(cId) {
  qcmIdx = 0; qcmAnswers = {}; location.hash = '#qcm/' + cId;
};
window.selectOpt = function(letter) {
  const c = data.courses.find(x => x.id === courseId);
  if (!c) return;
  const q = c.questions[qcmIdx];
  if (!q) return;
  qcmAnswers[q.id] = letter;
  renderQcm(document.getElementById('app'), courseId);
};
window.nextQ = function() {
  const c = data.courses.find(x => x.id === courseId);
  if (!c) return;
  if (qcmIdx < c.questions.length - 1) {
    qcmIdx++; renderQcm(document.getElementById('app'), courseId);
  } else {
    const allAnswered = c.questions.every(q => qcmAnswers[q.id]);
    if (!allAnswered) return;
    location.hash = '#qcm/' + courseId + '/results';
  }
};
window.prevQ = function() {
  if (qcmIdx > 0) { qcmIdx--; renderQcm(document.getElementById('app'), courseId); }
};
window.togglePdf = function(cId) { togglePdfDone(cId); renderCourse(document.getElementById('app'), cId); };
window.toggleTp  = function(cId) { toggleTpDone(cId);  renderCourse(document.getElementById('app'), cId); };

/* ── Start ────────────────────────────────────────────────────────────── */
init();
