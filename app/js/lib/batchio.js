// Batch processing, page side: choosing folders, writing results, names, and keeping the computer
// awake. Shared by the Brain Tumor Segmentation Workbench and RANOmeter (keep the copies identical).
//
// Folders are chosen in the system's own dialog, shown by the program that serves the page, which
// also reads and writes the files (files.js, launcher/files.go). On a plain web server
// (development) the browser's File System Access dialogs are used instead; without either, studies come
// from the ordinary folder chooser or a drop, and results go to Downloads.
import { zipSync } from '../../vendor/fflate.mjs';
import { program, chooseFolder, listFolder, ProgramOut } from './files.js';

const browserPick = () => typeof window.showDirectoryPicker === 'function';
export const canPick = () => program.dialog || browserPick();
export const MARKER = 'batch_settings.json'; // a folder holding this file is a results folder: not searched

// All files below a folder handle: [{ path (relative), handle }]. Hidden folders and earlier results
// folders are left out.
export async function listHandle(dir, onCount = () => {}, stop = () => false) {
  const out = [];
  let last = 0;
  const walk = async (d, base, depth) => {
    const files = [], dirs = [];
    for await (const [name, h] of d.entries()) {
      if (stop()) throw new Error('Cancelled');
      if (h.kind === 'directory') { if (!name.startsWith('.') && name !== '__MACOSX') dirs.push([name, h]); } else files.push([name, h]);
    }
    if (files.some(([n]) => n === MARKER)) return;
    for (const [n, h] of files) out.push({ path: base + n, handle: h });
    const t = performance.now(); if (t - last > 200) { last = t; onCount(out.length); }
    if (depth < 24) for (const [n, h] of dirs) await walk(h, base + n + '/', depth + 1);
  };
  await walk(dir, '', 0);
  return out;
}

// a file the scan should not see: in a hidden folder or in a results folder
const outside = list => { const marked = list.filter(s => s.path.split('/').pop() === MARKER).map(s => s.path.slice(0, -MARKER.length)); return s => !marked.some(m => s.path.startsWith(m)) && !s.path.split('/').some(p => p.startsWith('.') || p === '__MACOSX'); };

// Folder of studies: { root (its name), sources, ref (for holds) }, null when cancelled
export async function pickInput(title, id, onCount, stop) {
  if (program.dialog) {
    const c = await chooseFolder(title, false); if (!c) return null;
    onCount(0);
    const { files, tooMany } = await listFolder(c.token);
    if (tooMany) throw new Error('it holds more than a million files');
    return { root: c.name, sources: files.filter(outside(files)), ref: { token: c.token } };
  }
  let dir;
  try { dir = await window.showDirectoryPicker({ id, mode: 'read' }); } catch (e) { if (e.name === 'AbortError') return null; throw e; }
  return { root: dir.name, sources: await listHandle(dir, onCount, stop), ref: { dir } };
}
// Results folder, null when cancelled
export async function pickOutput(title, id) {
  if (program.dialog) { const c = await chooseFolder(title, true); return c && new ProgramOut(c); }
  try { return new FolderOut(await window.showDirectoryPicker({ id, mode: 'readwrite', startIn: 'documents' })); } catch (e) { if (e.name === 'AbortError') return null; throw e; }
}

// Files of <input webkitdirectory> or of a dropped folder: the chosen folder's own name is dropped
// when they all lie in one folder. Returns { root, sources }.
export function listFiles(files) {
  const all = [...files].map(f => ({ path: f.webkitRelativePath || f.relPath || f.name, file: f }));
  const tops = new Set(all.map(s => s.path.split('/')[0]));
  const one = all.length && tops.size === 1 && all.every(s => s.path.includes('/'));
  const root = one ? [...tops][0] : '';
  let list = one ? all.map(s => ({ ...s, path: s.path.slice(root.length + 1) })) : all;
  list = list.filter(outside(list));
  return { root, sources: list, ref: { root, sample: list[0] && list[0].path, size: list[0] && list[0].file.size } };
}

// refs of a series with the file or handle in place of the source index, for the worker
export const bindRefs = (refs, sources) => refs.map(r => { const s = sources[r.src]; return { path: r.path, inner: r.inner, zip: r.inner == null ? null : r.src, ...(s.file ? { file: s.file } : s.url ? { url: s.url, size: s.size } : { handle: s.handle }) }; });

// file and folder names: plain ASCII, safe on Windows, unique without regard to case
const RESERVED = /^(con|prn|aux|nul|com\d|lpt\d)$/i;
export function safeName(s, fallback = 'study') {
  let n = String(s).normalize('NFKD').replace(/[\u0300-\u036f]/g, '').replace(/[^A-Za-z0-9._-]+/g, '_').replace(/_+/g, '_').replace(/^[_. ]+|[_. ]+$/g, '').slice(0, 100);
  if (!n) n = fallback;
  return RESERVED.test(n) ? '_' + n : n;
}
export function uniqueNames(list, taken = []) {
  const used = new Set(taken.map(x => x.toLowerCase()));
  return list.map(n => { let u = n, k = 2; while (used.has(u.toLowerCase())) u = n + '_' + k++; used.add(u.toLowerCase()); return u; });
}

export const csvText = rows => rows.map(r => r.map(v => { const s = v == null ? '' : String(v); return /[",\r\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s; }).join(',')).join('\r\n') + '\r\n';
export function parseCsv(t) {
  const rows = []; let row = [], cur = '', q = false;
  for (let i = 0; i < t.length; i++) {
    const c = t[i];
    if (q) { if (c === '"') { if (t[i + 1] === '"') { cur += '"'; i++; } else q = false; } else cur += c; }
    else if (c === '"') q = true;
    else if (c === ',') { row.push(cur); cur = ''; }
    else if (c === '\n') { row.push(cur.replace(/\r$/, '')); rows.push(row); row = []; cur = ''; }
    else cur += c;
  }
  if (cur || row.length) { row.push(cur); rows.push(row); }
  return rows;
}

// Results folder chosen by the user.
export class FolderOut {
  constructor(dir) { this.dir = dir; this.name = dir.name; this.kind = 'folder'; }
  async ok(ask = true) {
    if (!this.dir.queryPermission) return true;
    const o = { mode: 'readwrite' };
    if (await this.dir.queryPermission(o) === 'granted') return true;
    return ask && await this.dir.requestPermission(o) === 'granted';
  }
  async sub(folder, create) { let d = this.dir; for (const p of folder ? folder.split('/') : []) d = await d.getDirectoryHandle(p, { create }); return d; }
  async write(folder, name, data) {
    const h = await (await this.sub(folder, true)).getFileHandle(name, { create: true });
    const w = await h.createWritable();
    try { await w.write(data); await w.close(); } catch (e) { try { await w.abort(); } catch (x) { /* closed */ } throw e; }
  }
  async file(folder, name) { try { return await (await (await this.sub(folder, false)).getFileHandle(name)).getFile(); } catch (e) { return null; } }
  async text(folder, name) { const f = await this.file(folder, name); return f ? f.text() : null; }
  async remove(folder, name) { try { await (await this.sub(folder, false)).removeEntry(name); } catch (e) { /* not there */ } }
  async done() {}
  // the folder is, or contains, the folder of studies
  async holds(input) { try { return !!input.dir && await this.dir.resolve(input.dir) !== null; } catch (e) { return false; } }
  // one file, to be opened and saved again in place
  handle(name) { return { name, getFile: async () => (await this.dir.getFileHandle(name)).getFile(), save: data => this.write('', name, data) }; }
  async list(re) { const l = []; for await (const [n, h] of this.dir.entries()) if (h.kind === 'file' && re.test(n)) l.push(n); return l; }
}

// Without a results folder: each study's files as one .zip in Downloads, tables at the end.
export class DownloadOut {
  constructor(download) { this.download = download; this.name = 'your Downloads folder'; this.kind = 'downloads'; this.held = new Map(); this.loose = new Map(); }
  async ok() { return true; }
  async write(folder, name, data) {
    if (!folder) { this.loose.set(name, data); return; }
    if (!this.held.has(folder)) this.held.set(folder, {});
    this.held.get(folder)[name] = data;
  }
  async file() { return null; }
  async text() { return null; }
  async remove() {}
  async holds() { return false; }
  async flush(folder) {
    const files = this.held.get(folder); if (!files) return;
    this.held.delete(folder);
    const z = {};
    for (const [n, d] of Object.entries(files)) z[folder + '/' + n] = [typeof d === 'string' ? new TextEncoder().encode(d) : new Uint8Array(d instanceof ArrayBuffer ? d : d.buffer || await d.arrayBuffer()), { level: 0 }];
    await this.download(folder + '.zip', new Blob([zipSync(z)], { type: 'application/zip' }));
  }
  async done() { for (const [n, d] of this.loose) { await this.download(n, new Blob([d], { type: 'text/plain' })); await new Promise(r => setTimeout(r, 400)); } this.loose.clear(); }
}

// Keeps the computer from going to sleep (the program does it, launcher/awake.go; on a plain web server
// the browser's screen lock, only while the window is visible), and the page from being frozen in the
// background, while a batch runs. Returns a function that ends it.
export function keepAwake() {
  let lock = null, on = true, release = null;
  const ask = async () => { try { if (on && document.visibilityState === 'visible' && navigator.wakeLock) lock = await navigator.wakeLock.request('screen'); } catch (e) { /* not available */ } };
  const vis = () => { if (document.visibilityState === 'visible') ask(); };
  const tell = method => fetch('/__bts/awake', { method, cache: 'no-store' }).catch(() => {});
  let beat = 0;
  if (program.here) { tell('POST'); beat = setInterval(() => tell('POST'), 60000); } else { document.addEventListener('visibilitychange', vis); ask(); }
  if (navigator.locks) navigator.locks.request('batch-running', { mode: 'shared' }, () => new Promise(r => { release = r; if (!on) r(); })).catch(() => {});
  return () => { on = false; if (beat) { clearInterval(beat); tell('DELETE'); } document.removeEventListener('visibilitychange', vis); if (lock) lock.release().catch(() => {}); if (release) release(); };
}

export const sha16 = async s => [...new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(s)))].slice(0, 8).map(b => b.toString(16).padStart(2, '0')).join('');
export const fmtLeft = ms => { const m = Math.round(ms / 60000); return m < 1 ? 'less than a minute' : m < 60 ? m + ' min' : Math.floor(m / 60) + ' h ' + (m % 60) + ' min'; };
