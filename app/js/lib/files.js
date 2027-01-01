// Files through the program that serves this page (launcher/files.go): the system's own folder
// dialogs, the files of the chosen folder, and saving. The program writes the files itself; a browser
// that saves a file may send its name and a checksum to its maker (Chrome's Safe Browsing does for
// .nii.gz, .zip and others). Shared by the Brain Tumor Segmentation Workbench and RANOmeter (keep
// the copies identical). Used by the page and by the worker.
const API = '/__bts/files';

// what the program offers; here is false on a plain web server (development)
export const program = { here: false, dialog: false, save: false };
export const programReady = typeof document === 'undefined' ? Promise.resolve(program)
  : fetch(API, { cache: 'no-store' }).then(r => (r.ok ? r.json() : {})).then(j => Object.assign(program, { here: 'dialog' in j, dialog: !!j.dialog, save: !!j.save })).catch(() => program);

const enc = p => p.split('/').map(encodeURIComponent).join('/');
const urlOf = (token, path) => API + '/f/' + token + '/' + enc(path);

// A file in a folder opened through the program, with the parts of the File interface used here
export class RemoteFile {
  constructor(url, name, size) { this.url = url; this.name = name; this.size = size; }
  async read(a, b) {
    if (this.size === 0 || a >= this.size || b <= a) return new ArrayBuffer(0);
    const part = a > 0 || b < this.size;
    const r = await fetch(this.url, { cache: 'no-store', headers: part ? { Range: 'bytes=' + a + '-' + (b - 1) } : {} });
    if (!r.ok) throw new Error('The file could not be read');
    return r.arrayBuffer();
  }
  slice(a = 0, b = this.size) { const e = Math.min(b, this.size); return { size: Math.max(0, e - a), arrayBuffer: () => this.read(a, e) }; }
  arrayBuffer() { return this.read(0, this.size); }
  async blob(type) { return new Blob([await this.arrayBuffer()], { type: type || '' }); }
  async text() { return new TextDecoder().decode(await this.arrayBuffer()); }
}
// a source of a scan: { file } from the browser, { handle } of a folder it opened, { url, size } from the program
export const sourceFile = s => (s.file ? Promise.resolve(s.file) : s.url ? Promise.resolve(new RemoteFile(s.url, s.path.split('/').pop(), s.size)) : s.handle.getFile());

// The system's folder dialog: { token, name }, null when cancelled
export async function chooseFolder(title, write) {
  const r = await fetch(API + '/folder?' + new URLSearchParams({ title, mode: write ? 'write' : 'read' }), { method: 'POST', cache: 'no-store' });
  const j = await r.json().catch(() => ({}));
  if (j.busy) throw new Error('a folder dialog is already open');
  if (j.cancelled) return null;
  if (!j.token) throw new Error(j.error || 'the folder dialog could not be shown');
  return { token: j.token, name: j.name };
}
// { files: [{ path, url, size }], skipped, tooMany }
export async function listFolder(token, deep = true) {
  const r = await fetch(API + '/f/' + token + '/?list=' + (deep ? 'all' : 'top'), { cache: 'no-store' });
  if (!r.ok) throw new Error('the folder could not be read');
  const j = await r.json();
  return { files: j.files.map(f => ({ path: f.p, size: f.n, url: urlOf(token, f.p) })), skipped: j.skipped, tooMany: j.tooMany };
}
async function send(method, url, body) {
  const r = await fetch(url, { method, body, cache: 'no-store' });
  if (r.ok) return r.json();
  const j = await r.json().catch(() => ({}));
  throw new Error(j.error || 'not allowed');
}
function browserSave(name, blob) {
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name;
  document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 4000);
}
// Saves to the Downloads folder. Resolves to the name used (a number is added when it is taken), or
// null when the file was not saved.
export async function saveToDownloads(name, blob) {
  await programReady;
  if (program.here) {
    try {
      if (!program.save) throw new Error('the folder was not found');
      return (await send('POST', API + '/save?name=' + encodeURIComponent(name), blob)).name;
    } catch (e) {
      if (!window.confirm(name + ' could not be written to your Downloads folder: ' + e.message + '.\n\nSave it through the browser instead? The browser may send the file name and a checksum to its maker for a virus check.')) return null;
    }
  }
  browserSave(name, blob);
  return name;
}

// A results folder opened through the program. The same methods as FolderOut in batchio.js.
export class ProgramOut {
  constructor({ token, name }) { this.token = token; this.name = name; this.kind = 'folder'; }
  async ok() { return true; }
  async write(folder, name, data) { await send('PUT', urlOf(this.token, (folder ? folder + '/' : '') + name), data); }
  async file(folder, name) {
    const u = urlOf(this.token, (folder ? folder + '/' : '') + name), r = await fetch(u, { method: 'HEAD', cache: 'no-store' });
    return r.ok ? new RemoteFile(u, name, +r.headers.get('Content-Length')) : null;
  }
  async text(folder, name) { const f = await this.file(folder, name); return f ? f.text() : null; }
  async remove(folder, name) { await send('DELETE', urlOf(this.token, (folder ? folder + '/' : '') + name)).catch(() => {}); }
  async done() {}
  // the folder is, or contains, the folder of studies: { token } or, for a dropped one, { root, sample, size }
  async holds(input) {
    const q = input.token ? { in: input.token } : { root: input.root || '', sample: input.sample || '', size: input.size || 0 };
    const r = await fetch(API + '/holds?' + new URLSearchParams({ out: this.token, ...q }), { cache: 'no-store' });
    return r.ok && !!(await r.json()).holds;
  }
  // one file, to be opened and saved again in place (as a FileSystemFileHandle)
  handle(name) { return { name, getFile: async () => { const f = await this.file('', name); if (!f) throw new Error('the file is not there any more'); return f; }, save: data => this.write('', name, data) }; }
  async list(re) { return (await listFolder(this.token, false)).files.filter(f => re.test(f.path)).map(f => f.path); }
}
