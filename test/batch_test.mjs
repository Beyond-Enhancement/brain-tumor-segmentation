// Batch mode in headless Chrome: a folder of studies in, results folder out. The folder dialogs are
// replaced by folders in the browser's private file system (same handles, same calls); everything
// else is the page as it ships. Uses the stand-in networks (test/make_standin_models.py) for speed.
//   node test/batch_test.mjs <base url> <tree from make_batch_tree.py> <out dir>
import { chromium } from '/opt/npm-tools/node_modules/playwright/index.mjs';
import fs from 'fs';
import path from 'path';
const [base, tree, out] = process.argv.slice(2);
fs.rmSync(out, { recursive: true, force: true }); fs.mkdirSync(out, { recursive: true });
let bad = 0; const ok = (c, t) => { console.log((c ? 'ok   ' : 'FAIL ') + t); if (!c) bad++; };
const browser = await chromium.launch({ executablePath: '/usr/bin/google-chrome', headless: true, args: ['--no-sandbox', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
const ctx = await browser.newContext({ viewport: { width: 1600, height: 1000 }, acceptDownloads: true });
const page = await ctx.newPage();
const errors = [], requests = [];
page.on('console', m => { if (m.type() === 'error' && !/404|Error: Cancelled|could not be read/.test(m.text())) errors.push(m.text()); });
page.on('pageerror', e => errors.push('pageerror: ' + e.message));
const dialogs = []; page.on('dialog', d => { dialogs.push(d.message()); d.accept(); });
ctx.on('request', r => requests.push(r.url()));
await page.goto(base, { waitUntil: 'load' });
await page.waitForFunction(() => window.__hdglio && window.__hdglio.batch && document.querySelectorAll('#modelList input').length, null, { timeout: 30000 });
await page.selectOption('#optDevice', 'cpu');

// the tree, copied into the private file system
await page.evaluate(() => { const i = document.createElement('input'); i.type = 'file'; i.id = 'tFiles'; i.multiple = true; i.webkitdirectory = true; document.body.append(i); });
await page.setInputFiles('#tFiles', tree);
await page.evaluate(async () => {
  const root = await navigator.storage.getDirectory(); window.T = { root };
  for await (const [n] of root.entries()) await root.removeEntry(n, { recursive: true });
  const into = async (dir, p) => { for (const x of p) dir = await dir.getDirectoryHandle(x, { create: true }); return dir; };
  window.T.in = await root.getDirectoryHandle('studies', { create: true }); window.T.out = await root.getDirectoryHandle('results', { create: true });
  for (const f of document.querySelector('#tFiles').files) {
    const p = f.webkitRelativePath.split('/').slice(1), d = await into(window.T.in, p.slice(0, -1));
    const w = await (await d.getFileHandle(p[p.length - 1], { create: true })).createWritable(); await w.write(f); await w.close();
  }
  window.showDirectoryPicker = async o => { window.T.asked = (window.T.asked || []).concat(o.mode); return o.mode === 'readwrite' ? window.T.out : window.T.in; };
  window.T.list = async (d = window.T.out, b = '') => { const r = {}; for await (const [n, h] of d.entries()) { if (h.kind === 'directory') Object.assign(r, await window.T.list(h, b + n + '/')); else { const f = await h.getFile(); r[b + n] = [f.size, f.lastModified]; } } return r; };
  window.T.text = async p => { let d = window.T.out; const q = p.split('/'); for (const x of q.slice(0, -1)) d = await d.getDirectoryHandle(x); return (await (await d.getFileHandle(q[q.length - 1])).getFile()).text(); };
});
const B = f => page.evaluate(f);
const waitIdle = async (ms = 900000) => { await page.waitForFunction(() => { const s = window.__hdglio.batch.state; return !s.running && !s.scanning; }, null, { timeout: ms, polling: 300 }); };
const rowText = k => page.$eval(`#batchTable tr[data-key="${k}"]`, e => e.innerText.replace(/\s+/g, ' '));
const keyOf = p => page.evaluate(x => window.__hdglio.batch.state.studies.find(s => s.path === x)?.key, p);

await page.click('#batchBtn');
await page.screenshot({ path: path.join(out, '0-empty.png') });
await page.click('#batchPickIn'); await page.waitForTimeout(300); await waitIdle();
ok(await B(() => window.__hdglio.batch.state.studies.length) === 10, 'ten studies listed');
console.log('     ', await page.$eval('#batchNote', e => e.textContent));
await page.screenshot({ path: path.join(out, '1-scanned.png') });
await page.click('#batchPickOut');
ok((await B(() => window.T.asked)).join() === 'read,readwrite', 'studies folder opened for reading only, results folder for writing');
const kNoF = await keyOf('noflair'), kOdd = await keyOf('odd'), kTwo = await keyOf('two_t2'), kDcm = await keyOf('CANARY_ZEBRA/2020'), kBroken = await keyOf('broken');
ok(/Cannot run: no FLAIR/.test(await rowText(kNoF)), 'study without FLAIR: cannot run, says why');
ok(/FLAIR assigned by elimination/.test(await rowText(kOdd)) && /T2: 2 series fit equally/.test(await rowText(kTwo)), 'uncertain sequences pointed out');
await page.click(`button[data-ok="${kTwo}"]`);
ok(!/fit equally/.test(await rowText(kTwo)), 'a checked assignment can be confirmed');

// run: first with a stop in the middle, then resumed
await page.selectOption('#batchNames', 'number');
await page.click('#batchStart');
await page.waitForFunction(() => window.__hdglio.batch.state.studies.filter(s => s.status === 'done').length >= 2, null, { timeout: 600000, polling: 200 });
await page.screenshot({ path: path.join(out, '2-running.png') });
await page.click('#batchStop'); await waitIdle(60000);
const n1 = await B(() => window.__hdglio.batch.state.studies.filter(s => s.status === 'done').length);
ok(n1 >= 2 && n1 < 9, 'stopped after ' + n1 + ' studies');
const l1 = await B(() => window.T.list());
ok(l1['volumes.csv'] && l1['case_key.csv'] && l1['batch_settings.json'], 'table, key and settings are there after a stop');
await page.click('#batchStart'); await waitIdle();
await page.screenshot({ path: path.join(out, '3-done.png') });
console.log('     ', await page.$eval('#batchProg', e => e.innerText));
const l2 = await B(() => window.T.list()), again = Object.keys(l1).filter(f => f.endsWith('result.json')).filter(f => l1[f][1] !== l2[f][1]);
ok(again.length === 0, 'finished studies not run again');
const st = await B(() => window.__hdglio.batch.state.studies.map(s => ({ key: s.key, path: s.path, folder: s.folder, status: s.status, error: s.error, flags: s.flags, row: s.row, ms: Math.round(s.ms) })));
for (const s of st) console.log('     ', s.folder, s.path, s.status, s.error, s.flags.join('; '), s.row ? s.row.summary : '', s.ms);
const S = Object.fromEntries(st.map(s => [s.path, s]));
ok(st.filter(s => s.status === 'done').length === 8, 'eight studies done');
ok(S.broken.status === 'failed' && S.broken.error, 'broken study failed with a reason, the rest went on: ' + S.broken.error);
ok(S.noflair.status === '', 'incomplete study not run');
ok(S.odd.flags.some(f => /elimination/.test(f)) && !S.two_t2.flags.some(f => /equally/.test(f)), 'flag for the unconfirmed guess only');
const csv = await B(() => window.T.text('volumes.csv')); fs.writeFileSync(path.join(out, 'volumes.csv'), csv);
const lines = csv.trim().split('\r\n');
ok(lines.length === 11 && /cannot run/.test(csv) && /failed/.test(csv), 'volumes.csv: one line per study, also for those not run');
const key = await B(() => window.T.text('case_key.csv'));
ok(/CANARY_ZEBRA/.test(key) && !/CANARY|ZEBRA/.test(csv), 'folder names only in the key file');
ok(S['CANARY_ZEBRA/2020'].row && S['siteA/p01'].row, 'DICOM and NIfTI both ran');
ok(!dialogs.length, 'resuming asks nothing');
const f = S['siteA/p01'].folder;
console.log('     ', Object.entries(l2).filter(([n]) => n.startsWith(f + '/')).map(([n, v]) => n.slice(f.length + 1) + ' ' + v[0]).join(', '));

// everything written, to disk for further checks
const names = Object.keys(l2);
for (const n of names) {
  const b64 = await page.evaluate(async p => { let d = window.T.out; const q = p.split('/'); for (const x of q.slice(0, -1)) d = await d.getDirectoryHandle(x); const u = new Uint8Array(await (await (await d.getFileHandle(q[q.length - 1])).getFile()).arrayBuffer()); let s = ''; for (let i = 0; i < u.length; i += 32768) s += String.fromCharCode(...u.subarray(i, i + 32768)); return btoa(s); }, n);
  const p = path.join(out, 'results', n); fs.mkdirSync(path.dirname(p), { recursive: true }); fs.writeFileSync(p, Buffer.from(b64, 'base64'));
}

// other options into the same folder: asks first, then replaces the study's files
await B(() => { for (const s of window.__hdglio.batch.state.studies) s.on = s.path === 'siteA/p01'; window.__hdglio.batch.render(); });
await page.uncheck('#batchBrain'); await page.click('#batchStart'); await page.waitForTimeout(500); await waitIdle();
const l3 = Object.keys(await B(() => window.T.list())).filter(n => n.startsWith(f + '/')).map(n => n.slice(f.length + 1));
ok(dialogs.length === 1 && /^1 study was already run/.test(dialogs[0]), 'changed options: asks before replacing (' + dialogs[0] + ')');
ok(l3.includes('result.json') && !l3.includes('hdbet_brain_mask.nii.gz') && l3.length === 4, 'the replaced run leaves no files behind: ' + l3.join(', '));
const csv3 = await B(() => window.T.text('volumes.csv'));
ok(csv3.trim().split('\r\n').length === 11 && (csv3.match(/not selected/g) || []).length === 9, 'table lists the studies that were not selected');
// the results folder must not be the folder of studies
await B(() => { window.T.keep = window.T.out; window.T.out = window.T.in; });
await page.click('#batchPickOut'); await page.waitForTimeout(200);
ok(await B(() => window.__hdglio.batch.state.out.name) === 'results' && /folder of their own/.test(await page.$$eval('.toast', t => t.map(x => x.textContent).join(' '))), 'the folder of studies is refused as results folder');
await B(() => { window.T.out = window.T.keep; window.T.keepIn = window.T.in; window.T.in = window.T.out; });
await page.click('#batchPickIn'); await page.waitForTimeout(400); await waitIdle();
ok(/No studies there/.test(await page.$eval('#batchNote', e => e.textContent)), 'a results folder is not taken for a folder of studies');

// the batch gives what a single run gives, study by study: same files, same bytes
await page.click('#batchClose');
const single = async (files, dir) => {
  await page.setInputFiles('#filesInput', []);
  await page.evaluate(() => { document.querySelector('#clearBtn')?.click(); });
  await page.setInputFiles('#filesInput', files);
  await page.waitForFunction(() => [...document.querySelectorAll('#roles select')].filter(s => s.value).length >= 4 && !document.querySelector('#runBtn').disabled, null, { timeout: 60000 });
  await page.evaluate(() => { window.__hdglio.ui.result = null; });
  await page.click('#runBtn');
  await page.waitForFunction(() => window.__hdglio.ui.result && !window.__hdglio.ui.running, null, { timeout: 600000, polling: 300 });
  const [dl] = await Promise.all([page.waitForEvent('download'), page.click('[data-exp^="seg"]')]);
  const p = path.join(out, dir + '_single.nii.gz'); await dl.saveAs(p);
  return { p, vol: await page.$$eval('#volTable tbody tr', r => r.map(x => x.innerText.replace(/\s+/g, ' ').trim())) };
};
const treeFiles = d => { const r = []; (function w(x) { for (const n of fs.readdirSync(x)) { const p = path.join(x, n); fs.statSync(p).isDirectory() ? w(p) : r.push(p); } })(path.join(tree, d)); return r; };
for (const [d, keep] of [['siteA/p01', /(t1|t1c|t2|flair)\.nii\.gz$/], ['CANARY_ZEBRA/2020', /I\d+$/]]) {
  const r = await single(treeFiles(d).filter(x => keep.test(x)), d.replace(/\W/g, '_'));
  const bf = names.find(n => n.startsWith(S[d].folder + '/') && /segmentation\.nii\.gz$/.test(n));
  ok(bf && Buffer.compare(fs.readFileSync(path.join(out, 'results', bf)), fs.readFileSync(r.p)) === 0, d + ': batch segmentation identical to a single run (' + r.vol[0] + ')');
}
// without the folder dialogs: ordinary folder chooser in, one .zip per study out
{
  const p2 = await ctx.newPage(); const dl = []; p2.on('download', d => dl.push(d));
  p2.on('pageerror', e => errors.push('pageerror: ' + e.message));
  await p2.addInitScript(() => { delete window.showDirectoryPicker; delete Window.prototype.showDirectoryPicker; });
  await p2.goto(base, { waitUntil: 'load' });
  await p2.waitForFunction(() => window.__hdglio && window.__hdglio.batch && document.querySelectorAll('#modelList input').length, null, { timeout: 30000 });
  await p2.selectOption('#optDevice', 'cpu'); await p2.click('#batchBtn'); await p2.selectOption('#batchNames', 'folder');
  await p2.setInputFiles('#batchInput', path.join(tree, 'siteA')); await p2.waitForFunction(() => window.__hdglio.batch.state.studies.length === 2, null, { timeout: 30000 });
  await p2.evaluate(() => { window.__hdglio.batch.state.studies[1].on = false; window.__hdglio.batch.render(); });
  await p2.click('#batchStart'); await p2.waitForFunction(() => !window.__hdglio.batch.state.running, null, { timeout: 600000, polling: 300 }); await p2.waitForTimeout(1500);
  const got = dl.map(d => d.suggestedFilename()).sort(); ok(got.join() === 'batch_settings.json,p01.zip,volumes.csv', 'downloads instead of a results folder: ' + got.join(', '));
  await p2.close();
}
const host = new URL(base).host;
ok(requests.every(u => u.startsWith('blob:') || u.startsWith('data:') || new URL(u).host === host), requests.length + ' requests, all to the page\'s own address');
ok(!errors.length, 'no errors on the page' + (errors.length ? ': ' + errors.slice(0, 3).join(' | ') : ''));
await browser.close();
console.log(bad ? bad + ' failed' : 'all passed'); process.exit(bad ? 1 : 0);
