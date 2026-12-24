// Batch mode of the page: a folder of studies in, the chosen models run on each one after the
// other, results and one volumes table out. The worker finds the studies (lib/batchscan.js) and runs
// each through the same steps as a single study; this file holds the study table, the queue and the
// writing of results.
import { canPick, pickInput, pickOutput, listFiles, bindRefs, safeName, uniqueNames, csvText, parseCsv, DownloadOut, keepAwake, sha16, fmtLeft, MARKER } from './lib/batchio.js';
import { programReady } from './lib/files.js';
import { APP_VERSION } from './version.js';

const ROLES = ['T1', 'T1c', 'T2', 'FLAIR'];
const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const RESTART_EVERY = 10;          // studies per worker: gives the memory of long runs back
const STALL_MS = 30 * 60 * 1000;   // no progress for this long: the study is given up
const BRAIN_RANGE = [800, 2000];   // cm3; outside: the brain mask is worth a look

const NOT_THERE = 'The results need a folder of their own: not the folder of studies or one that contains it. A new folder inside it is fine.';

// host: what main.js provides (see its call of initBatch)
export function initBatch(host) {
  const B = { open: false, scanning: false, running: false, stop: false, sources: [], root: '', studies: [], out: null, stats: null, wait: null, cur: null };
  const box = $('#batch');

  // -------------------------------------------------------------------------------------
  // studies

  const needed = () => host.requiredRoles();
  const refOf = st => { const r = host.refSeq(), req = needed(); return st.assign[r] || !req.length ? r : req[0]; };
  // the sequences a study is run with: those the models need, and the reference
  const rolesOf = st => { const req = needed(), ref = refOf(st); return ROLES.filter(r => st.assign[r] && (req.includes(r) || r === ref)); };
  // { ok, missing, checks }: checks are guesses worth confirming, in words
  function judge(st) {
    const missing = needed().filter(r => !st.assign[r]), use = rolesOf(st), ids = use.map(r => st.assign[r]), checks = [];
    for (const r of use) {
      if (st.set.has(r) || st.confirmed) continue;
      if (st.inferred === r) checks.push(r + ' assigned by elimination');
      else if (st.ties[r]) checks.push(r + ': ' + st.ties[r] + ' series fit equally');
    }
    const twice = new Set(ids).size !== ids.length;
    return { ok: !missing.length && !twice && use.length > 0, missing, twice, checks };
  }
  const runnable = () => B.studies.filter(st => st.on && judge(st).ok);

  async function scan(sources, root) {
    if (!sources.length) { B.studies = []; B.stats = null; render(); note('No studies there: the folder is empty, or it is the results folder of an earlier batch.', true); return; }
    B.scanning = true; B.stop = false; B.sources = sources; B.root = root; B.studies = []; B.stats = null;
    render();
    host.resetCancel();
    host.post({ type: 'batchScan', sources });
  }
  function onStudies(m) {
    B.scanning = false; B.stats = m.stats;
    const label = p => p || B.root || 'study';
    B.studies = m.studies.map(s => ({ ...s, assign: { ...s.guess }, set: new Set(), confirmed: false, on: true, label: label(s.path), status: '', flags: [], error: '', row: null, ms: 0 }));
    nameStudies();
    render();
  }
  function nameStudies() {
    const names = uniqueNames(B.studies.map(s => safeName(s.label.split('/').join('_'))));
    B.studies.forEach((s, i) => { s.folder = names[i]; });
  }

  // -------------------------------------------------------------------------------------
  // choosing folders

  async function pickIn() {
    if (!canPick()) { $('#batchInput').click(); return; }
    B.stop = false;
    try {
      const r = await pickInput('Choose the folder of studies', 'btsw-studies', n => {
        if (!B.scanning) { Object.assign(B, { scanning: true, studies: [], stats: null, root: '' }); render(); }
        note('Listing files' + (n ? ': ' + n.toLocaleString('en-US') : ' ...'));
      }, () => B.stop);
      B.scanning = false;
      if (r) { B.inRef = r.ref; await scan(r.sources, r.root); }
    } catch (e) { B.scanning = false; render(); note(e.message === 'Cancelled' ? 'Stopped.' : 'The folder could not be read: ' + e.message + '. You can also drop it here.', e.message !== 'Cancelled'); }
  }
  async function pickOut() {
    let o;
    try { o = await pickOutput('Choose the folder for the results', 'btsw-results'); } catch (e) { host.toast('The results folder could not be opened: ' + e.message, true); return; }
    if (!o) return;
    if (B.inRef && await o.holds(B.inRef)) { host.toast(NOT_THERE, true); return; }
    B.out = o; render();
  }
  function takeFiles(files) { const { root, sources, ref } = listFiles(files); B.inRef = ref; scan(sources, root); }

  // -------------------------------------------------------------------------------------
  // running

  // what decides the result: the same settings and inputs give the same fingerprint (resume)
  const saveOpts = () => ({ brain: $('#batchBrain').checked, inputs: $('#batchInputs').checked, review: $('#batchReview').checked });
  function regFor(st, options) {
    if (!options.register) return false;
    if (!$('#batchSameGrid').checked || st.kind !== 'nifti') return true;
    const s = rolesOf(st).map(r => st.series.find(x => x.id === st.assign[r]));
    const same = s.length > 1 && s.every(x => x.dims.join() === s[0].dims.join() && x.affine.every((v, i) => Math.abs(v - s[0].affine[i]) < 1e-3));
    return !same;
  }

  async function start() {
    if (B.running || B.scanning) return;
    const models = host.selectedModels();
    if (!models.length) { host.toast('Check at least one segmentation model.', true); return; }
    const list = runnable();
    if (!list.length) { host.toast('No study can run with the checked models: see the Status column.', true); return; }
    if (!B.out) B.out = new DownloadOut(host.download);
    if (!host.leaveSingle()) return;
    B.running = true; B.stop = false; B.ended = false; render();
    if (B.inRef && await B.out.holds(B.inRef)) { host.toast(NOT_THERE, true); B.running = false; host.batchEnded(); render(); return; }
    if (!await B.out.ok().catch(() => false)) { host.toast('Permission to write to the results folder was not given.', true); B.running = false; host.batchEnded(); render(); return; }
    const awake = keepAwake();
    const options = host.options(), save = saveOpts(), numbered = $('#batchNames').value === 'number';
    let device = options.device;
    const settings = {
      program: 'Brain Tumor Segmentation Workbench', version: APP_VERSION, date: new Date().toISOString().slice(0, 10),
      models: models.map(m => ({ id: m.id, name: m.name, version: m.version || null, labels: m.labels.map(l => ({ value: l.value, name: l.name })), compartments: m.compartments.map(c => ({ column: m.id + '_' + c.key + '_cm3', name: c.name, labels: c.labels })) })),
      reference: options.reference, grid: options.isotropic ? 'resampled to 1 mm' : 'reference as acquired', brain_extraction: options.skullStrip, registration: options.register ? ($('#batchSameGrid').checked ? 'yes, except NIfTI files that share one grid' : 'yes') : 'no', test_time_augmentation: options.tta,
    };
    try {
      if (numbered) await numberStudies(); else nameStudies();
      for (const st of B.studies) { Object.assign(st, { status: '', flags: [], error: '', row: null, ms: 0, old: null }); }
      B.nDone = 0; B.nTotal = list.length; B.times = [];
      render();
      // what each study will be run with, and what an earlier batch left in its folder
      const resume = $('#batchResume').checked;
      const tag = JSON.stringify({ version: APP_VERSION, models: models.map(m => [m.id, m.version || '']), ref: options.reference, iso: options.isotropic, bet: options.skullStrip, tta: options.tta, save });
      const jobs = [];
      for (const st of list) {
        const use = rolesOf(st), assignment = Object.fromEntries(use.map(r => [r, st.assign[r]])), register = regFor(st, options);
        const chosen = [...new Set(Object.values(assignment))].map(id => st.series.find(s => s.id === id));
        // only a hash is kept: series identifiers never reach a file
        st.print = await sha16(JSON.stringify([tag, register, use, chosen.map(s => [s.id, s.refs.length, s.bytes])]));
        const old = await B.out.text(st.folder, 'result.json');
        try { st.old = old && JSON.parse(old); } catch (e) { st.old = { files: [] }; }
        st.skip = !!(resume && st.old && st.old.fingerprint === st.print);
        jobs.push({ st, use, assignment, register, chosen });
      }
      const redo = list.filter(st => st.old && !st.skip).length;
      if (redo && !window.confirm(redo + (redo === 1 ? ' study was' : ' studies were') + ' already run into this results folder' + (resume ? ' with other images, models, options or program version' : '') + '. Replace those results? To keep them, cancel and choose another results folder.')) return;
      const marker = JSON.stringify(settings, null, 2) + '\n';
      const put = async (folder, name, data) => { try { await B.out.write(folder, name, data); } catch (e) { const w = new Error(name + ' could not be written: ' + e.message); w.write = true; throw w; } };
      await B.out.write('', MARKER, marker);
      let since = 0, fresh = false;
      for (const { st, use, assignment, register, chosen } of jobs) {
        if (B.stop) break;
        const checks = judge(st).checks;
        if (st.skip) { st.status = 'done'; st.earlier = true; st.row = st.old.row; st.flags = st.old.flags || []; await loadPicture(st); B.nDone++; await table(); render(); continue; }
        st.earlier = false; st.status = 'running'; B.cur = st; render(); scrollTo(st);
        const t = performance.now();
        if (fresh || since >= RESTART_EVERY) { await host.restartWorker(models.map(m => m.id)); fresh = false; since = 0; }
        const refs = []; { const seen = new Set(); for (const s of chosen) for (const r of s.refs) { const k = r.src + '|' + r.inner; if (!seen.has(k)) { seen.add(k); refs.push(r); } } }
        host.beginSteps(models, options.skullStrip, use, refOf(st));
        try {
          const m = await runOne({ refs: bindRefs(refs, B.sources), assignment, options: { ...options, reference: refOf(st), register, device }, save, title: st.folder });
          since++;
          if (m.info.gpuFailed) { device = 'cpu'; host.gpuFailed(true); } else if (m.info.usedGpu) host.gpuFailed(false);
          st.ms = performance.now() - t;
          finish(st, m.info, checks);
          await B.out.remove(st.folder, 'result.json');
          for (const f of m.files) await put(st.folder, f.name, f.bytes || f.text);
          const names = m.files.map(f => f.name);
          for (const f of (st.old && st.old.files) || []) if (!names.includes(f)) await B.out.remove(st.folder, f); // of the replaced run
          const pic = m.files.find(f => f.name === 'review.png');
          if (pic) setPicture(st, new Blob([pic.bytes], { type: 'image/png' }));
          // written last: a study without it is not finished
          await put(st.folder, 'result.json', JSON.stringify({ format: 1, fingerprint: st.print, flags: st.flags, row: st.row, files: names }, null, 2) + '\n');
          if (B.out.flush) await B.out.flush(st.folder);
          st.status = 'done'; B.times.push(st.ms);
          host.endSteps(true);
        } catch (e) {
          host.endSteps(false);
          if (B.stop) { st.status = ''; break; }
          st.status = 'failed'; st.error = e.message; st.row = null; st.ms = performance.now() - t;
          fresh = true; // a failed run can leave the networks unusable: the next study gets a new worker
          // a full disk or a lost folder: stop, rather than compute results that cannot be kept
          if (e.write && !await B.out.write('', MARKER, marker).then(() => true, () => false)) { host.toast('The results folder can no longer be written to (' + e.message + '): batch stopped.', true); break; }
        }
        B.cur = null; B.nDone++;
        await table(); render();
      }
      await table(true);
      await B.out.done();
      B.ended = true;
    } catch (e) { host.toast('The batch stopped: ' + e.message, true); console.error(e); }
    finally {
      awake(); B.running = false; B.cur = null;
      if (B.stop) await host.restartWorker(models.map(m => m.id)).catch(() => {});
      host.batchEnded();
      if (B.out && B.out.kind === 'downloads') B.out = null;
      render();
    }
  }
  function runOne(msg) {
    return new Promise((res, rej) => {
      const beat = setInterval(() => { if (performance.now() - B.beat > STALL_MS) { end(); rej(new Error('No progress for ' + STALL_MS / 60000 + ' minutes: given up')); } }, 20000);
      const end = () => { clearInterval(beat); B.wait = null; };
      B.beat = performance.now();
      B.wait = { res: m => { end(); res(m); }, rej: e => { end(); rej(e); } };
      host.post({ type: 'batchRun', ...msg });
    });
  }

  // table row and flags of a finished study
  function finish(st, info, checks) {
    const f = [...checks.map(c => 'check sequence: ' + c)];
    for (const [r, q] of Object.entries(info.reg)) if (q.check) f.push('check registration: ' + r + ' turned ' + Math.max(...q.rDeg.map(Math.abs)).toFixed(0) + ' deg, moved ' + Math.hypot(...q.t).toFixed(0) + ' mm');
    if (info.bet && (info.brainCm3 < BRAIN_RANGE[0] || info.brainCm3 > BRAIN_RANGE[1])) f.push('check brain mask: ' + info.brainCm3.toFixed(0) + ' cm3');
    for (const md of info.models) if (md.comps.every(c => !c.voxels)) f.push('nothing found' + (info.models.length > 1 ? ' by ' + (md.short || md.name) : ''));
    st.flags = f;
    const row = { sequences: info.roles.join(' '), reference: info.refRole, voxel_mm: info.voxelSize.map(v => v.toFixed(2)).join(' x '), registered: Object.values(info.reg).some(q => !q.skipped) ? 'yes' : 'no' };
    if (info.brainUsed) row.brain_cm3 = info.brainCm3.toFixed(1);
    for (const md of info.models) for (const c of md.comps) row[md.id + '_' + c.key + '_cm3'] = c.cm3.toFixed(3);
    for (const p of info.compare.pairs) row['dice_' + p.a + '_' + p.b + '_' + p.region] = p.dice == null ? '' : p.dice.toFixed(4);
    row.compute = info.backend === 'webgpu' ? 'GPU' : 'CPU'; row.minutes = (st.ms / 60000).toFixed(1);
    st.row = row;
    st.text = info.models.map(md => (info.models.length > 1 ? (md.short || md.name) + ': ' : '') + md.comps.map(c => c.name.replace(/\s*\(.*\)$/, '') + ' ' + c.cm3.toFixed(1)).join(', ')).join('; ');
    row.summary = st.text;
  }

  // volumes.csv: every study of the list, rewritten after each one. If it is open in Excel (locked on
  // Windows), it is tried again after the next study, and at the end under another name.
  async function table(last) {
    const fixed = ['sequences', 'reference', 'voxel_mm', 'registered', 'brain_cm3'], tail = ['compute', 'minutes'], cols = [];
    for (const st of B.studies) for (const k of Object.keys(st.row || {})) if (![...fixed, ...tail, 'summary'].includes(k) && !cols.includes(k)) cols.push(k);
    const all = [...fixed, ...cols, ...tail];
    const rows = [['study', 'status', 'check', ...all, 'problem']];
    for (const st of B.studies) {
      const j = judge(st);
      const status = st.status === 'done' ? 'done' : st.status === 'failed' ? 'failed' : !st.on ? 'not selected' : j.ok ? 'not run' : 'cannot run';
      const why = st.status === 'failed' ? st.error : st.status === '' && st.on && !j.ok ? whyNot(j) : '';
      rows.push([st.folder, status, st.flags.join('; '), ...all.map(k => (st.row && st.row[k] != null ? st.row[k] : '')), why]);
    }
    const text = csvText(rows);
    if (B.out.kind === 'downloads' && !last) return;
    try { await B.out.write('', 'volumes.csv', text); B.csvLocked = false; } catch (e) {
      B.csvLocked = true;
      if (last) { try { await B.out.write('', 'volumes_new.csv', text); host.toast('volumes.csv could not be replaced (is it open in another program?): the full table is in volumes_new.csv.', true); } catch (x) { host.toast('The volumes table could not be written: ' + x.message, true); } }
    }
  }
  const whyNot = j => (j.missing.length ? 'no ' + j.missing.join(', no ') : j.twice ? 'one series is assigned twice' : 'no sequence');

  // names case_001, case_002, ...; the key file links them to the folders. Numbers already given in
  // this results folder are kept.
  async function numberStudies() {
    const known = new Map(); let max = 0;
    const old = await B.out.text('', 'case_key.csv');
    if (old) for (const [c, f] of parseCsv(old).slice(1)) { const m = /^case_(\d+)$/.exec(c || ''); if (m) { known.set(f, c); max = Math.max(max, +m[1]); } }
    for (const st of B.studies) { if (!known.has(st.label)) known.set(st.label, 'case_' + String(++max).padStart(3, '0')); }
    const count = new Map();
    for (const st of B.studies) { const n = (count.get(st.label) || 0) + 1; count.set(st.label, n); st.folder = known.get(st.label) + (n > 1 ? '_' + n : ''); }
    await B.out.write('', 'case_key.csv', csvText([['case', 'folder'], ...known.entries()].map(r => (r[0] === 'case' ? r : [r[1], r[0]]))));
  }

  // -------------------------------------------------------------------------------------
  // pictures

  function setPicture(st, blob) { if (st.pic) URL.revokeObjectURL(st.pic); st.pic = URL.createObjectURL(blob); }
  async function loadPicture(st) { const f = await B.out.file(st.folder, 'review.png'); if (f) setPicture(st, f.blob ? await f.blob('image/png') : f); }
  function showPicture(st) {
    const v = $('#batchPic'); v.hidden = false; B.picOf = st;
    v.querySelector('img').src = st.pic;
    v.querySelector('.cap').innerHTML = '<b>' + esc(st.folder) + '</b> ' + esc(st.row ? st.row.summary + ' cm3' : '') + (st.flags.length ? ' <span class="warn">' + esc(st.flags.join('; ')) + '</span>' : '');
  }
  function stepPicture(d) { const l = B.studies.filter(s => s.pic), i = l.indexOf(B.picOf); if (l.length) showPicture(l[(i + d + l.length) % l.length]); }
  $('#batchPic').onclick = e => { if (e.target.closest('[data-step]')) stepPicture(+e.target.closest('[data-step]').dataset.step); else $('#batchPic').hidden = true; };
  document.addEventListener('keydown', e => {
    if ($('#batchPic').hidden) return;
    if (e.key === 'Escape') $('#batchPic').hidden = true; else if (e.key === 'ArrowRight' || e.key === 'ArrowDown') stepPicture(1); else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') stepPicture(-1); else return;
    e.preventDefault();
  });

  // -------------------------------------------------------------------------------------
  // page

  const note = (t, err) => { const n = $('#batchNote'); n.textContent = t; n.classList.toggle('warn', !!err); };
  function scrollTo(st) { const tr = box.querySelector(`tr[data-key="${st.key}"]`); if (tr) tr.scrollIntoView({ block: 'nearest' }); }
  function statusHtml(st, j) {
    if (st.status === 'running') return '<b class="run">Running</b>';
    if (st.status === 'done') return '<span class="ok">Done</span>' + (st.earlier ? ' <span class="muted">earlier</span>' : '') + (st.flags.length ? '<div class="warn">' + esc(st.flags.join('; ')) + '</div>' : '');
    if (st.status === 'failed') return '<span class="bad">Failed</span><div class="muted">' + esc(st.error) + '</div>';
    if (!j.ok) return '<span class="muted">Cannot run: ' + esc(whyNot(j)) + '</span>';
    if (j.checks.length) return '<span class="warn">Check: ' + esc(j.checks.join('; ')) + '</span> <button class="mini" data-ok="' + st.key + '" title="The assignment is right">OK</button>';
    return 'Ready';
  }
  function render() {
    if (!B.open) return;
    const req = needed(), models = host.selectedModels();
    const js = B.studies.map(judge), nRun = B.studies.filter((st, i) => st.on && js[i].ok).length, nNot = B.studies.filter((st, i) => st.on && !js[i].ok).length, nChk = B.studies.filter((st, i) => st.on && js[i].ok && js[i].checks.length).length;
    $('#batchModels').textContent = models.length ? models.map(m => m.short || m.name).join(', ') + ' (needs ' + req.join(', ') + '); registered to ' + host.refSeq() + '. Models and processing options are those on the left.' : 'Check at least one segmentation model on the left.';
    if (!B.running && !B.scanning) {
      const s = B.stats;
      note(!s ? '' : B.studies.length + ' stud' + (B.studies.length === 1 ? 'y' : 'ies') + ' in ' + (B.root || 'the folder') + ': ' + nRun + ' ready' + (nChk ? ' (' + nChk + ' to check)' : '') + (nNot ? ', ' + nNot + ' cannot run' : '') + '. ' +
        [s.masks && s.masks + ' segmentation or mask files', s.duplicates && s.duplicates + ' duplicate images', s.noSeries && s.noSeries + ' DICOM studies without MR volumes', s.unreadable && s.unreadable + ' unreadable files'].filter(Boolean).join(', ').replace(/^(.+)$/, 'Left out: $1.'));
    }
    $('#batchPickIn').disabled = $('#batchPickOut').disabled = B.running || B.scanning;
    $('#batchPickOut').hidden = !canPick();
    $('#batchInName').textContent = B.root ? B.root : 'none chosen';
    $('#batchOutName').textContent = B.out ? B.out.name : canPick() ? 'none chosen: one .zip per study goes to Downloads' : 'one .zip per study goes to Downloads';
    $('#batchStart').disabled = B.running || B.scanning || !nRun; $('#batchStart').textContent = 'Run ' + (nRun || '') + (nRun === 1 ? ' study' : ' studies');
    $('#batchStop').hidden = !(B.running || B.scanning); $('#batchStop').disabled = B.stop;
    for (const id of ['#batchBrain', '#batchInputs', '#batchReview', '#batchNames', '#batchResume', '#batchSameGrid', '#batchAll']) $(id).disabled = B.running;
    $('#batchClose').disabled = B.running;
    const prog = $('#batchProg'); prog.hidden = !(B.running || B.ended && B.studies.some(s => s.status));
    if (!prog.hidden) {
      const failed = B.studies.filter(s => s.status === 'failed').length, chk = B.studies.filter(s => s.status === 'done' && s.flags.length).length, dn = B.studies.filter(s => s.status === 'done').length;
      const left = B.running && B.times && B.times.length ? B.times.reduce((a, b) => a + b, 0) / B.times.length * (B.nTotal - B.nDone) : 0;
      prog.innerHTML = `<div class="bar"><i style="width:${Math.round(100 * (B.nDone || 0) / (B.nTotal || 1))}%"></i></div><span>${dn} of ${B.nTotal} done${chk ? ', ' + chk + ' to check' : ''}${failed ? ', ' + failed + ' failed' : ''}${B.running ? (left ? '. About ' + fmtLeft(left) + ' left' : '') + '. Keep this window open.' : B.stop ? '. Stopped: run again to continue where it left off.' : '. Finished.'}${B.csvLocked ? ' volumes.csv is locked by another program.' : ''}</span>`;
    }
    const tb = $('#batchTable tbody');
    if (!B.studies.length) { tb.innerHTML = '<tr><td colspan="8" class="muted">' + (B.scanning ? 'Looking for studies ...' : 'Choose or drop a folder that holds the studies. Each DICOM study, or each folder of NIfTI files, becomes one line here.') + '</td></tr>'; return; }
    const keep = $('#batchScroll').scrollTop;
    tb.innerHTML = B.studies.map((st, i) => {
      const j = js[i], dis = B.running ? ' disabled' : '';
      const sel = r => {
        const cur = st.series.find(s => s.id === st.assign[r]), chk = !st.set.has(r) && !st.confirmed && (st.inferred === r || st.ties[r]) && (req.includes(r));
        return `<td class="${req.includes(r) ? '' : 'opt'}${chk ? ' chk' : ''}"><select data-role="${st.key}:${r}"${dis} title="${esc(cur ? cur.label + '  ' + (cur.dims || []).join(' x ') + '  ' + (cur.spacing || []).map(v => (+v).toFixed(2)).join(' x ') + ' mm' : r)}"><option value="">-</option>${st.series.map(s => `<option value="${esc(s.id)}"${s.id === st.assign[r] ? ' selected' : ''}>${esc(s.label)}</option>`).join('')}</select></td>`;
      };
      return `<tr data-key="${st.key}" class="${st.status}${st.on ? '' : ' off'}"><td><input type="checkbox" data-on="${st.key}"${st.on ? ' checked' : ''}${dis}></td><td class="nm" title="${esc(st.label)}">${esc(st.label)}</td>${ROLES.map(sel).join('')}<td class="st">${statusHtml(st, j)}</td><td class="vol"><div>${st.pic ? `<img data-pic="${st.key}" src="${st.pic}" alt="Review picture" title="Enlarge">` : ''}${st.row ? '<span>' + esc(st.row.summary) + '</span>' : ''}</div></td></tr>`;
    }).join('');
    $('#batchScroll').scrollTop = keep;
  }
  const byKey = k => B.studies.find(s => s.key === k);
  box.addEventListener('change', e => {
    const d = e.target.dataset;
    if (d.role) { const [k, r] = d.role.split(':'), st = byKey(k); st.assign[r] = e.target.value; st.set.add(r); render(); }
    else if (d.on) { byKey(d.on).on = e.target.checked; render(); }
    else if (e.target.id === 'batchAll') { for (const st of B.studies) st.on = e.target.checked; render(); }
    else if (e.target.closest('.batchopts')) host.remember();
  });
  box.addEventListener('click', e => {
    const d = e.target.dataset;
    if (d.ok) { byKey(d.ok).confirmed = true; render(); }
    if (d.pic) showPicture(byKey(d.pic));
  });
  $('#batchPickIn').onclick = pickIn;
  $('#batchPickOut').onclick = pickOut;
  $('#batchInput').onchange = e => { const fs = [...e.target.files]; e.target.value = ''; if (fs.length) takeFiles(fs); };
  $('#batchStart').onclick = start;
  $('#batchStop').onclick = () => { B.stop = true; $('#batchStop').disabled = true; host.cancel(); if (B.wait && !host.canCancel) { B.wait.rej(new Error('Cancelled')); } };
  $('#batchBtn').onclick = () => show(true);
  $('#batchClose').onclick = () => show(false);
  function show(on) { B.open = on; document.querySelector('.layout').classList.toggle('batchmode', on); box.hidden = !on; $('#batchBtn').hidden = on; host.modeChanged(on); render(); }
  programReady.then(render);
  window.addEventListener('beforeunload', e => { if (B.running) { e.preventDefault(); e.returnValue = ''; } });

  return {
    state: B, render, takeFiles, show,
    // worker messages of a batch; true when taken
    onMessage(m) {
      if (m.type === 'batchProgress') { note(`Reading headers: ${m.done.toLocaleString('en-US')} of ${m.total.toLocaleString('en-US')} files, ${m.found} stud${m.found === 1 ? 'y' : 'ies'} so far`); return true; }
      if (m.type === 'batchStudies') { onStudies(m); return true; }
      if (m.type === 'batchResult') { if (B.wait) B.wait.res(m); return true; }
      if (m.type === 'progress' && B.running) { B.beat = performance.now(); return false; }
      if (m.type === 'error' && m.stage === 'batchRun') { if (B.wait) B.wait.rej(new Error(m.message)); return true; }
      if (m.type === 'error' && m.stage === 'batchScan') { B.scanning = false; render(); note(m.message === 'Cancelled' ? 'Stopped.' : 'The folder could not be read: ' + m.message, true); return true; }
      return false;
    },
    // the worker itself failed (out of memory, for example)
    crashed(msg) { if (B.wait) { B.wait.rej(new Error('The processing stopped unexpectedly' + (msg ? ' (' + msg + ')' : ''))); return true; } return false; },
  };
}
