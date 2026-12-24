// Batch processing: finds the studies in a folder tree and guesses each study's T1, T1c, T2 and FLAIR.
// Shared by the Brain Tumor Segmentation Workbench and RANOmeter (keep the two copies identical).
//
// Runs in the worker. Only headers are read here: the start of each DICOM file (up to the pixel
// data) and of each NIfTI file. DICOM files are grouped by study (Study Instance UID, wherever the
// files lie); NIfTI files by folder, or by name when one folder holds several cases. Patient tags
// are not read. A study is named after its folder.
import * as DCM from './dicom.js';
import * as G from './geom.js';
import { readNiftiHeader, isGzip } from './nifti.js';
import { sourceFile } from './files.js';
import { unzipSync } from '../../vendor/fflate.mjs';

export const ROLES = ['T1', 'T1c', 'T2', 'FLAIR'];
const HEAD = 192 * 1024; // bytes read of each DICOM file first; the whole file when that is not enough
const OTHER_FILE = /^(dicomdir|\.ds_store|thumbs\.db)$|^\.|\.(txt|xml|json|jpe?g|png|pdf|html?|exe|ini|inf|ranometer|btsmodel|csv|tsv|xlsx?|docx?|mat|bval|bvec|mgz|md|py|log)$/i;
// segmentations and masks, and the files the Workbench writes: never input images
const MASK_FILE = /(^|[_\-. ])(seg|segm|segmentations?|masks?|labels?|roi|rois|aseg|gt|brainmask|prob|probs|dose|warp)(?=[_\-. \d]|$)|^agreement_|_input_(t1c?|t2|flair)$|^registered_(t1c?|t2|flair)$/i;
// CT, PET and radiotherapy dose files kept beside the MRI
const NOT_MR = /(^|[_\-. ])(ct|cta|pet|suv|rtp|rtdose|dose|rtstruct)(?=[_\-. ]|$)/i;
const MASK_FOLDER = /segmentations?$|(^|[_\- ])(seg|masks?|labels?)$/i;
// in a folder of segmentations, at any depth below a study (LUMIERE keeps skull-stripped copies there)
const inMaskFolder = p => { const d = parts(p).slice(0, -1); return d.some((x, i) => MASK_FOLDER.test(x) && (i > 0 || d.length === 1)); };
const stripExt = n => n.replace(/\.nii(\.gz)?$/i, '');
const parts = p => p.split('/').filter(Boolean);
const dirOf = p => parts(p).slice(0, -1).join('/');
const baseOf = p => parts(p).slice(-1)[0] || p;

async function bytesOf(file, n) { return new Uint8Array(await (n && n < file.size ? file.slice(0, n) : file).arrayBuffer()); }

// first n bytes of a gzip file, decompressed (its first 64 KB are more than enough for a header)
async function gunzipHead(file, n) {
  const rd = new Blob([await bytesOf(file, 65536)]).stream().pipeThrough(new DecompressionStream('gzip')).getReader();
  const out = new Uint8Array(n); let k = 0;
  while (k < n) {
    const { done, value } = await rd.read();
    if (done) break;
    const m = Math.min(value.length, n - k);
    out.set(value.subarray(0, m), k); k += m;
  }
  rd.cancel().catch(() => {});
  if (k < 348) throw new Error('Not a NIfTI file (too short)');
  return out;
}

function commonDir(paths) {
  let c = null;
  for (const p of paths) {
    const d = parts(p).slice(0, -1);
    if (!c) { c = d; continue; }
    let i = 0; while (i < c.length && i < d.length && c[i] === d[i]) i++;
    c = c.slice(0, i);
  }
  return (c || []).join('/');
}

// sources: [{ path (relative to the chosen folder), file | handle | url and size }]. Resolves to
// { studies, stats }; see makeStudy for a study. Each series lists refs, the files it needs:
// { path, src: index into sources, inner: name inside a .zip or null }.
export async function scanStudies(sources, { onProgress = () => {}, stop = () => false } = {}) {
  const stats = { files: sources.length, dicom: 0, nifti: 0, masks: 0, other: 0, duplicates: 0, unreadable: 0, noSeries: 0, bytes: 0 };
  const dicom = new Map(); // study key -> [{ ref, info, frames }]
  const nifti = [];
  const seen = new Set(); // SOP Instance UIDs: the same image twice (copies) counts once

  const inspect = async (ref, name, size, head, full) => {
    const base = baseOf(name);
    if (/\.nii(\.gz)?$/i.test(base)) {
      if (MASK_FILE.test(stripExt(base)) || inMaskFolder(name)) { stats.masks++; return; }
      if (NOT_MR.test(stripExt(base))) { stats.other++; return; }
      try { nifti.push({ ref, size, ...readNiftiHeader(await head(true)) }); stats.nifti++; } catch (e) { stats.unreadable++; }
      return;
    }
    if (OTHER_FILE.test(base)) { stats.other++; return; }
    const h = await head(false);
    if (!DCM.isDicom(h)) { stats.other++; return; }
    let f = DCM.parseHeader(h, ref);
    if (!f && size > h.length) f = DCM.parseHeader(await full(), ref);
    if (!f) { stats.other++; return; }
    if (f.sop) { if (seen.has(f.sop)) { stats.duplicates++; return; } seen.add(f.sop); }
    stats.dicom++;
    const key = f.info.studyUID || 'folder:' + dirOf(name);
    if (!dicom.has(key)) dicom.set(key, []);
    dicom.get(key).push({ ref, size, info: f.info, frames: f.frames });
  };

  let next = 0, done = 0, last = 0;
  const one = async () => {
    while (next < sources.length && !stop()) {
      const i = next++, s = sources[i];
      try {
        if (!OTHER_FILE.test(baseOf(s.path))) {
          const file = await sourceFile(s); stats.bytes += file.size;
          const zip = /\.zip$/i.test(s.path) || (!/\.(nii|gz|dcm)$/i.test(s.path) && file.size > 4 && await isZip(file));
          if (zip) {
            for (const [n, d] of Object.entries(unzipSync(await bytesOf(file)))) {
              if (!d.length || n.endsWith('/')) continue;
              await inspect({ path: s.path.replace(/\.zip$/i, '') + '/' + n, src: i, inner: n }, s.path.replace(/\.zip$/i, '') + '/' + n, d.length,
                async nii => (nii && isGzip(d) ? gunzipHead(new Blob([d]), 1024) : d), async () => d);
            }
          } else {
            await inspect({ path: s.path, src: i, inner: null }, s.path, file.size,
              async nii => { if (nii && /\.gz$/i.test(s.path)) return gunzipHead(file, 1024); return bytesOf(file, nii ? 1024 : HEAD); }, () => bytesOf(file));
          }
        } else stats.other++;
      } catch (e) { stats.unreadable++; }
      done++;
      const t = performance.now();
      if (t - last > 150) { last = t; onProgress(done, sources.length, dicom.size + new Set(nifti.map(x => dirOf(x.ref.path))).size); }
    }
  };
  await Promise.all(Array.from({ length: 8 }, one));
  if (stop()) throw new Error('Cancelled');
  // files were read side by side: put them in order, so that the same folder always gives the same list
  const byPath = (a, b) => (a.ref.path < b.ref.path ? -1 : a.ref.path > b.ref.path ? 1 : 0);
  nifti.sort(byPath);

  const studies = [], single = [];
  // DICOM
  for (const files of dicom.values()) {
    files.sort(byPath);
    const bySeries = new Map();
    for (const f of files) { if (!bySeries.has(f.info.seriesUID)) bySeries.set(f.info.seriesUID, []); bySeries.get(f.info.seriesUID).push(f); }
    const series = DCM.groupHeaders(files).map(v => {
      const d = DCM.describe(v), fs = bySeries.get(v.info.seriesUID), folder = baseOf(commonDir(fs.map(f => f.ref.path)));
      let scores = DCM.roleScores(d);
      // de-identified files without a series description: the folder's name says what it is
      if (!d.description && !d.protocol) { d.label = d.label.replace('Series', folder || 'Series'); if (Math.max(...ROLES.map(r => scores[r])) < 5) scores = folderScores(folder); }
      return { ...d, id: 'dcm:' + v.id, kind: 'dicom', scores, other: DCM.OTHER_SERIES.test(((d.description || '') + ' ' + (d.protocol || '')).toLowerCase()),
        date: d.date || '', refs: fs.map(f => f.ref), bytes: fs.reduce((a, f) => a + f.size, 0) };
    });
    if (!series.length) { stats.noSeries++; continue; }
    const st = { path: commonDir(files.map(f => f.ref.path)), series, n: files.length };
    if (series.length === 1) single.push(st); else studies.push(makeStudy('dicom', st.path, st.series, st.n));
  }
  // one folder per sequence, each with a Study Instance UID of its own (some de-identified sets): put the exam back together
  const joined = joinFolders(single, s => s.path, s => topRole(s.series[0].scores));
  for (const g of joined) {
    const dates = new Set(g.items.map(s => s.series[0].date).filter(Boolean));
    if (g.items.length > 1 && dates.size < 2) studies.push(makeStudy('dicom', g.path, g.items.flatMap(s => s.series), g.items.reduce((a, s) => a + s.n, 0)));
    else for (const s of g.items) studies.push(makeStudy('dicom', s.path, s.series, s.n));
  }
  // NIfTI
  for (const g of groupNifti(nifti)) {
    const series = g.files.map(f => ({ id: 'nii:' + f.ref.path, kind: 'nifti', label: g.name && f.ref.path.startsWith(g.name + '/') ? f.ref.path.slice(g.name.length + 1) : baseOf(f.ref.path),
      dims: f.dims, affine: Array.from(f.affine), spacing: G.spacing(f.affine).map(v => +v.toFixed(3)), nt: f.nt, scores: f.scores,
      other: DCM.OTHER_SERIES.test(stripExt(baseOf(f.ref.path)).toLowerCase()), date: '', refs: [f.ref], bytes: f.size }));
    studies.push(makeStudy('nifti', g.name, series, series.length));
  }
  studies.sort((a, b) => a.path.localeCompare(b.path, 'en', { numeric: true }));
  studies.forEach((s, i) => { s.key = 's' + (i + 1); });
  return { studies, stats };
}

async function isZip(file) { const b = new Uint8Array(await file.slice(0, 4).arrayBuffer()); return b[0] === 0x50 && b[1] === 0x4b && b[2] === 3 && b[3] === 4; }

// { path (its folder, '' = the chosen folder itself), kind, series, guess: { T1: id, ... },
//   inferred: role taken by elimination or null, ties: { role: number of equally likely series },
//   dates: study dates found, nFiles }
function makeStudy(kind, path, series, nFiles) {
  const guess = DCM.assignRoles(series.map(s => ({ id: s.id, scores: s.scores, bonus: kind === 'dicom' && s.acqType === '3D' ? 0.5 : 0 })));
  // by elimination only among series that could be anatomical (not a leftover diffusion series)
  const inferred = DCM.fillByElimination(guess, series.filter(s => !s.other || Object.values(guess).includes(s.id)).map(s => s.id));
  const ties = {}, used = new Set(Object.values(guess));
  const eff = (s, r) => s.scores[r] + (kind === 'dicom' && s.acqType === '3D' ? 0.5 : 0);
  for (const r of ROLES) {
    const w = series.find(s => s.id === guess[r]);
    if (!w || r === inferred) continue;
    const n = series.filter(s => s !== w && !used.has(s.id) && s.scores[r] > 0 && Math.max(...ROLES.map(q => s.scores[q])) === s.scores[r] && eff(s, r) >= eff(w, r) - 0.25).length;
    if (n) ties[r] = n + 1;
  }
  return { path, kind, series, guess, inferred, ties, dates: [...new Set(series.map(s => s.date).filter(Boolean))].sort(), nFiles };
}

// role words in a NIfTI name, taken out to find which files belong to one case
const ROLE_WORD = /^(t1|t1n|t1w|t1c|t1ce|t1gd|t1post|ct1|cet1|t1cw|t2|t2w|t2f|flair|fla|flr|t2flair|gd|gad|post|pre|contrast|mprage|space|000[0-3])$/i;
const wordsOf = n => n.split(/[_\-. ]+/).filter(Boolean);
const stemOf = p => wordsOf(stripExt(baseOf(p))).filter(w => !ROLE_WORD.test(w)).join('_');
const folderScores = n => DCM.nameRoleScores(wordsOf(n).filter(w => ROLE_WORD.test(w)).join('_') || n);
const topRole = s => ROLES.reduce((a, r) => (s[r] > (a ? s[a] : 0) ? r : a), null);

// Items that lie in one folder each (case/T1, case/T2 or case/T1_2021-06-10, case/T2_2021-06-10): those
// whose folders differ only in the sequence belong together. Returns [{ path, items }]; an item that
// has no such partner is alone.
function joinFolders(items, dir, role) {
  const by = new Map(), out = [];
  for (const it of items) { const d = dir(it), k = d ? dirOf(d) + '\n' + stemOf(d) : '\n\n' + by.size; if (!by.has(k)) by.set(k, []); by.get(k).push(it); }
  for (const list of by.values()) {
    const roles = list.map(role), d = dir(list[0]), stem = d ? stemOf(d) : '';
    if (list.length > 1 && roles.every(Boolean) && new Set(roles).size === roles.length) out.push({ path: [dirOf(d), stem].filter(Boolean).join('/'), items: list });
    else for (const it of list) out.push({ path: dir(it), items: [it] });
  }
  return out;
}

function groupNifti(files) {
  for (const f of files) f.scores = DCM.nameRoleScores(baseOf(f.ref.path));
  const byDir = new Map();
  for (const f of files) { const d = dirOf(f.ref.path); if (!byDir.has(d)) byDir.set(d, []); byDir.get(d).push(f); }
  // one sequence per folder (case/T1/x.nii.gz, case/T2/x.nii.gz): put the case back together
  const kids = [...byDir].filter(([d, fs]) => d && fs.length === 1).map(([d, fs]) => ({ d, f: fs[0], scores: folderScores(baseOf(d)) }));
  for (const g of joinFolders(kids, k => k.d, k => topRole(k.scores))) {
    if (g.items.length < 2 || byDir.has(g.path)) continue;
    byDir.set(g.path, g.items.map(k => ({ ...k.f, scores: k.scores })));
    for (const k of g.items) byDir.delete(k.d);
  }
  const out = [];
  for (const [d, fs] of byDir) {
    const stems = new Map();
    for (const f of fs) { const s = stemOf(f.ref.path); if (!stems.has(s)) stems.set(s, []); stems.get(s).push(f); }
    const full = [...stems].filter(([, l]) => new Set(l.map(f => topRole(f.scores)).filter(Boolean)).size > 1 || l.length > 1);
    // several cases side by side in one folder, or one file per case (single-sequence models)
    const roleOf = l => new Set(l.map(f => topRole(f.scores)));
    const single = stems.size > 1 && stems.size === fs.length && roleOf(fs).size === 1 && fs.length > 1;
    if ((stems.size > 1 && full.length > 1) || single) for (const [s, l] of stems) out.push({ name: (d ? d + '/' : '') + (s || 'case'), files: l });
    else out.push({ name: d, files: fs });
  }
  return out;
}

// Reads the files of the chosen series: refs with the source (see files.js) in place of its index.
// Returns [{ name, buffer }] named by path, as the series ids expect.
export async function readRefs(refs, onProgress = () => {}, stop = () => false) {
  const out = new Array(refs.length), zips = new Map();
  let done = 0, next = 0;
  const plain = refs.map((r, i) => [r, i]).filter(([r]) => r.inner == null);
  refs.forEach((r, i) => { if (r.inner != null) { if (!zips.has(r.zip)) zips.set(r.zip, []); zips.get(r.zip).push([r, i]); } });
  const one = async () => {
    while (next < plain.length && !stop()) {
      const [r, i] = plain[next++];
      out[i] = { name: r.path, buffer: await (await sourceFile(r)).arrayBuffer() };
      if (++done % 25 === 0) onProgress(done / refs.length);
    }
  };
  await Promise.all(Array.from({ length: 8 }, one));
  for (const list of zips.values()) {
    if (stop()) break;
    const want = new Set(list.map(([r]) => r.inner));
    const z = unzipSync(await bytesOf(await sourceFile(list[0][0])), { filter: f => want.has(f.name) });
    for (const [r, i] of list) { const d = z[r.inner]; if (!d) throw new Error('A file in the zip could not be read again'); out[i] = { name: r.path, buffer: d.buffer.slice(d.byteOffset, d.byteOffset + d.byteLength) }; }
  }
  if (stop()) throw new Error('Cancelled');
  return out;
}
