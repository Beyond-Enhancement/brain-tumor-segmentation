// Batch scan (app/js/lib/batchscan.js) on the folder made by test/make_batch_tree.py: which studies
// are found, which series gets which role, what is left out, and that readRefs returns the files.
//   node test/unit/batchscan_test.mjs <tree>
import fs from 'fs';
import path from 'path';
import { createRequire } from 'module';
globalThis.require = createRequire(import.meta.url);
globalThis.__dirname = new URL('../../app/vendor/codecs/', import.meta.url).pathname;
const { scanStudies, readRefs, ROLES } = await import('../../app/js/lib/batchscan.js');
const { bindRefs, listFiles, safeName, uniqueNames, csvText, parseCsv } = await import('../../app/js/lib/batchio.js');
const DCM = await import('../../app/js/lib/dicom.js');
const { readNifti, readNiftiHeader } = await import('../../app/js/lib/nifti.js');
let bad = 0; const ok = (c, t) => { console.log((c ? 'ok   ' : 'FAIL ') + t); if (!c) bad++; };
const root = path.resolve(process.argv[2]);
const all = []; (function walk(d) { for (const f of fs.readdirSync(d).sort()) { const p = path.join(d, f); fs.statSync(p).isDirectory() ? walk(p) : all.push(p); } })(root);
let read = 0;
const file = p => { const size = fs.statSync(p).size; const f = new File([fs.readFileSync(p)], path.basename(p)); const s = f.slice.bind(f); f.slice = (a, b) => { read += Math.min(b ?? size, size) - (a || 0); return s(a, b); }; return f; };
const files = all.map(p => { const f = file(p); Object.defineProperty(f, 'webkitRelativePath', { value: path.basename(root) + '/' + path.relative(root, p) }); return f; });
const { root: top, sources } = listFiles(files);
ok(top === path.basename(root) && !sources[0].path.startsWith(top + '/'), 'the chosen folder is taken off the paths');
const t = performance.now(), { studies, stats } = await scanStudies(sources);
console.log('     ', Math.round(performance.now() - t), 'ms', JSON.stringify(stats));
for (const s of studies) console.log('     ', s.key, s.path, s.kind, s.series.length, JSON.stringify(Object.fromEntries(Object.entries(s.guess).map(([r, id]) => [r, s.series.find(x => x.id === id)?.label]))), s.inferred || '', JSON.stringify(s.ties));
const by = Object.fromEntries(studies.map(s => [s.path, s]));
const roles = s => ROLES.filter(r => s.guess[r]).join(' ');
const nameOf = (s, r) => s.series.find(x => x.id === s.guess[r]).refs[0].path.split('/').slice(-2).join('/');
ok(studies.length === 10, '10 studies (found ' + studies.length + ')');
ok(by['siteA/p01'] && by['siteA/p01'].series.length === 4 && roles(by['siteA/p01']) === 'T1 T1c T2 FLAIR', 'p01: four sequences, segmentation and mask left out');
ok(stats.masks === 2, 'two mask files counted');
ok(by['siteA/p02'] && roles(by['siteA/p02']) === 'T1 T1c T2 FLAIR' && nameOf(by['siteA/p02'], 'T1c') === 't1c/x.nii.gz', 'p02: one sequence per folder put together');
ok(by['pooled/c1'] && by['pooled/c2'] && ROLES.every(r => nameOf(by['pooled/c2'], r).startsWith('pooled/c2_')), 'two cases in one folder kept apart');
ok(by.noflair && roles(by.noflair) === 'T1 T1c T2' && !by.noflair.inferred, 'missing FLAIR stays missing');
ok(by.odd && by.odd.inferred === 'FLAIR', 'unnamed file: FLAIR by elimination, marked');
ok(by.two_t2 && by.two_t2.ties.T2 === 2 && !by.two_t2.ties.T1, 'two equal T2 files: marked');
const z = studies.find(s => s.path.startsWith('zipped'));
ok(z && roles(z) === 'T1 T1c T2 FLAIR', 'zip: ' + (z && z.path));
const d = studies.find(s => s.kind === 'dicom');
ok(d && d.path === 'CANARY_ZEBRA/2020' && roles(d) === 'T1 T1c T2 FLAIR' && !d.inferred && !Object.keys(d.ties).length, 'DICOM: four sequences from one mixed folder, localiser not used');
ok(stats.duplicates === 1, 'the file present twice counted once');
ok(!JSON.stringify(studies.map(s => ({ ...s, path: '', series: s.series.map(x => ({ ...x, refs: 0 })) }))).match(/CANARY|7741|19010101/), 'no patient tags in the study list');
// the ids are those the single-study path makes from the same files
{
  const refs = bindRefs(d.series.flatMap(s => s.refs), sources), got = await readRefs(refs);
  const parsed = got.map(f => DCM.parseFile(f.name, new Uint8Array(f.buffer))), vols = DCM.groupSeries(parsed);
  const ids = new Set(vols.map(v => 'dcm:' + v.id));
  ok(Object.values(d.guess).every(id => ids.has(id)), 'DICOM series ids match those of full reading');
  const full = vols.map(v => ({ id: 'dcm:' + v.id, d: DCM.describe(v) }));
  ok(full.every(f => { const s = d.series.find(x => x.id === f.id); return s && s.dims.join() === f.d.dims.join() && JSON.stringify(s.spacing) === JSON.stringify(f.d.spacing) && JSON.stringify(s.scores) === JSON.stringify(DCM.roleScores(f.d)); }), 'and so do size, spacing and role scores');
}
{
  const got = await readRefs(bindRefs(z.series.flatMap(s => s.refs), sources));
  const want = fs.readFileSync(path.join(root, 'siteA/p01/t1c.nii.gz')), g = got.find(f => /t1c/.test(f.name));
  ok(g && Buffer.from(g.buffer).equals(want), 'file inside a zip read back exactly');
}
{
  const f = fs.readFileSync(path.join(root, 'siteA/p01/t1.nii.gz')), v = readNifti(f), s = by['siteA/p01'].series.find(x => x.id === by['siteA/p01'].guess.T1);
  ok(s.dims.join() === v.dims.join() && s.affine.every((a, i) => Math.abs(a - v.affine[i]) < 1e-9), 'NIfTI header reading gives the grid of full reading');
}
ok(safeName('J\u00fcrgen M\u00fcller/#2') === 'Jurgen_Muller_2' && safeName('CON') === '_CON' && safeName('...') === 'study', 'file names: ASCII and safe on Windows');
ok(uniqueNames(['a', 'A', 'b', 'a']).join() === 'a,A_2,b,a_3', 'names unique without regard to case');
{ const rows = [['a', 'b,c', 'd "e"', ''], ['1', 'x\ny', '', '2']]; ok(JSON.stringify(parseCsv(csvText(rows))) === JSON.stringify(rows), 'CSV written and read back'); }
// de-identified DICOM: one folder per sequence and date, no descriptions, a study UID per folder
{
  const top = root + '_anon', l = []; (function w(d) { for (const f of fs.readdirSync(d)) { const p = path.join(d, f); fs.statSync(p).isDirectory() ? w(p) : l.push(p); } })(top);
  const r = await scanStudies(l.map(p => ({ path: path.relative(top, p), file: file(p) })));
  const nm = s => ROLES.map(x => (s.series.find(y => y.id === s.guess[x]) || {}).label).join(' ');
  ok(r.studies.length === 2 && r.studies[0].path === 'P02/DICOM/2021_06_10' && /^#2 T1w_2021-06-10 #3 T1C_2021-06-10 #4 T2w_2021-06-10 #5 FLR_2021-06-10$/.test(nm(r.studies[0])) && !r.studies[0].inferred, 'de-identified DICOM in one folder per sequence: two exams, sequences from the folder names, CT left out');
}
// LUMIERE's layout: images beside folders that hold segmentations and skull-stripped copies
{
  const b = fs.readFileSync(path.join(root, 'siteA/p01/t1.nii.gz')), src = [];
  for (const w of ['week-000-1', 'week-000-2', 'week-012']) for (const n of ['CT1', 'T1', 'T2', 'FLAIR', 'DeepBraTumIA-segmentation/atlas/skull_strip/ct1_skull_strip', 'DeepBraTumIA-segmentation/native/segmentation/seg_mask', 'HD-GLIO-AUTO-segmentation/registered/CT1_r2s_bet_reg'])
    src.push({ path: 'Patient-001/' + w + '/' + n + '.nii.gz', file: new File([b], n.split('/').pop() + '.nii.gz') });
  const r = await scanStudies(src);
  ok(r.studies.map(s => s.path).join() === 'Patient-001/week-000-1,Patient-001/week-000-2,Patient-001/week-012' && r.studies.every(s => s.series.length === 4 && s.series.find(x => x.id === s.guess.T1c).label === 'CT1.nii.gz') && r.stats.masks === 9, 'LUMIERE layout: three exams of four images, CT1 is T1c, segmentation folders left out');
}
console.log(bad ? bad + ' failed' : 'all passed'); process.exit(bad ? 1 : 0);
