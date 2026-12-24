// Folders and saving through the program (launcher/files.go), as shipped: a batch, resuming it in a new
// window, and exports of a single study to Downloads. Stand-in networks (BTSW_TEST_MODELS).
//   node test/native_check.mjs <url of the launcher> <tree from make_batch_tree.py> <work dir> <control file>
// The launcher runs with a stand-in zenity on PATH that prints the control file's folder (exit 1 for
// CANCEL) and HOME set to <work dir>/home (with a Downloads folder).
import { chromium } from '/opt/npm-tools/node_modules/playwright/index.mjs';
import fs from 'fs';
import path from 'path';
const [url, tree, work, control] = process.argv.slice(2);
let bad = 0; const ok = (c, t) => { console.log((c ? 'ok   ' : 'FAIL ') + t); if (!c) bad++; };
const dl = path.join(work, 'home/Downloads'), out = path.join(work, 'results'), inp = path.join(work, 'studies');
for (const d of [out, inp]) fs.rmSync(d, { recursive: true, force: true });
fs.mkdirSync(out, { recursive: true }); for (const f of fs.readdirSync(dl)) fs.rmSync(path.join(dl, f), { recursive: true });
fs.cpSync(path.join(tree, 'siteA/p01'), path.join(inp, 'SMITH John #1 100%'), { recursive: true }); fs.cpSync(path.join(tree, 'CANARY_ZEBRA'), path.join(inp, 'CANARY_ZEBRA'), { recursive: true });
fs.cpSync(path.join(tree, 'zipped'), path.join(inp, 'zipped'), { recursive: true });
const b = await chromium.launch({ executablePath: '/usr/bin/google-chrome', headless: true, args: ['--no-sandbox', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
const errs = [], reqs = []; let choosers = 0, downloads = 0;
const open = async () => {
  const page = await (await b.newContext({ viewport: { width: 1600, height: 1000 }, acceptDownloads: true })).newPage();
  page.on('pageerror', e => errs.push(e.message)); page.on('filechooser', () => choosers++); page.on('download', () => downloads++); page.context().on('request', r => reqs.push(r.url())); page.on('dialog', d => d.accept());
  await page.goto(url); await page.waitForFunction(() => window.__hdglio && window.__hdglio.batch && document.querySelectorAll('#modelList input').length, null, { timeout: 60000 }); await page.selectOption('#optDevice', 'cpu'); return page;
};
let page = await open();
const pick = async (btn, dir) => { fs.writeFileSync(control, dir); await page.click(btn); await page.waitForTimeout(900); };
const idle = () => page.waitForFunction(() => { const s = window.__hdglio.batch.state; return !s.running && !s.scanning; }, null, { timeout: 900000, polling: 300 });
await page.click('#batchBtn'); await pick('#batchPickIn', inp); await page.waitForFunction(() => window.__hdglio.batch.state.studies.length === 3, null, { timeout: 60000 }); ok(true, 'three studies found in a folder read through the program (NIfTI, DICOM, zip)');
await pick('#batchPickOut', work); ok(!(await page.evaluate(() => window.__hdglio.batch.state.out)), 'a results folder that contains the studies is refused');
await pick('#batchPickOut', out); await page.click('#batchStart'); await page.waitForTimeout(500); await idle();
const st = await page.evaluate(() => window.__hdglio.batch.state.studies.map(s => [s.folder, s.status, s.error])); console.log('     ', JSON.stringify(st));
const all = []; (function w(d, r) { for (const f of fs.readdirSync(d)) { const p = path.join(d, f); fs.statSync(p).isDirectory() ? w(p, r + f + '/') : all.push(r + f); } })(out, '');
ok(st.every(s => s[1] === 'done') && all.filter(f => /segmentation\.nii\.gz$/.test(f)).length === 3 && !all.some(f => /\.part$|check-/.test(f)), 'all three ran; ' + all.length + ' files written, no temporary files left');
ok(st.some(s => s[0] === 'SMITH_John_1_100'), 'a folder name with special characters becomes ' + st.map(s => s[0]).join(', '));
await page.close(); page = await open(); // a new window: folders chosen again, finished studies recognised
await page.click('#batchBtn'); await pick('#batchPickIn', inp); await page.waitForFunction(() => window.__hdglio.batch.state.studies.length === 3, null, { timeout: 60000 }); await pick('#batchPickOut', out);
const t0 = Date.now(); await page.click('#batchStart'); await page.waitForTimeout(500); await idle();
ok(Date.now() - t0 < 20000 && await page.evaluate(() => window.__hdglio.batch.state.studies.every(s => s.earlier && s.pic)), 'in a new window the finished studies are recognised, with their pictures');
// the results folder disappears during a run: the batch stops and says so
{ const gone = path.join(work, 'gone'); fs.mkdirSync(gone, { recursive: true }); await pick('#batchPickOut', gone); await page.click('#batchStart'); await page.waitForTimeout(3000); fs.rmSync(gone, { recursive: true }); await idle();
  const s = await page.evaluate(() => window.__hdglio.batch.state.studies.map(x => x.status).join()); ok(s === 'failed,,' && /can no longer be written to/.test(await page.$$eval('.toast', t => t.map(x => x.textContent).join(' '))), 'results folder lost during the run: stopped after the study at hand (' + s + ')'); }
await page.click('#batchClose'); await page.setInputFiles('#filesInput', ['t1', 't1c', 't2', 'flair'].map(s => path.join(tree, 'siteA/p01', s + '.nii.gz')));
await page.waitForFunction(() => !document.querySelector('#runBtn').disabled, null, { timeout: 60000 }); await page.check('#optReg'); await page.click('#runBtn'); await page.waitForFunction(() => window.__hdglio.ui.result && !window.__hdglio.ui.running, null, { timeout: 600000, polling: 300 });
for (const s of ['[data-exp^="seg"]', '[data-exp="brain"]', '#csvBtn', '[data-exp="brain"]']) { await page.click(s); await page.waitForTimeout(2500); }
const saved = fs.readdirSync(dl).sort(); console.log('      Downloads:', saved.join(', '));
ok(saved.join() === 'hdbet_brain_mask (1).nii.gz,hdbet_brain_mask.nii.gz,hdglio_segmentation.json,hdglio_segmentation.nii.gz,hdglio_volumes.csv', 'exports of a single study are written to Downloads by the program');
ok(Buffer.compare(fs.readFileSync(path.join(dl, 'hdglio_segmentation.nii.gz')), fs.readFileSync(path.join(out, 'SMITH_John_1_100/hdglio_segmentation.nii.gz'))) === 0, 'and equal the batch result byte for byte');
ok(!downloads && !choosers, 'the browser itself saved nothing');
const host = new URL(url).host; ok(reqs.every(u => /^(blob|data):/.test(u) || new URL(u).host === host), reqs.length + ' page requests, all to the program');
ok(!errs.length, 'no page errors' + (errs.length ? ': ' + errs.slice(0, 3).join(' | ') : ''));
await b.close(); console.log(bad ? bad + ' failed' : 'all passed'); process.exit(bad ? 1 : 0);
