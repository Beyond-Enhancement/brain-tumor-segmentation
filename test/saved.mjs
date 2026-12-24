// Files a page saves, for the tests: browser downloads when it is served by test/serve.py; when it is
// served by the program (which writes the files itself), the new files in the Downloads folder of the
// user the program runs as (DOWNLOADS, default ~/Downloads); those are moved to the test's folder.
import fs from 'fs';
import os from 'os';
import path from 'path';

const DIR = process.env.DOWNLOADS || path.join(os.homedir(), 'Downloads');

// act: clicks the button; n: number of files expected. Returns [{ name, saveAs(file) }].
export async function saved(page, act, n = 1, timeout = 120000) {
  const program = await page.evaluate(() => fetch('/__bts/files', { cache: 'no-store' }).then(r => (r.ok ? r.json() : {})).catch(() => ({})));
  if (!program.save) {
    const got = [];
    const done = new Promise((resolve, reject) => {
      const on = d => { got.push(d); if (got.length === n) { clearTimeout(t); page.off('download', on); resolve(); } };
      const t = setTimeout(() => { page.off('download', on); reject(new Error(got.length + ' of ' + n + ' files saved')); }, timeout);
      page.on('download', on);
    });
    await act(); await done;
    return got.map(d => ({ name: d.suggestedFilename(), saveAs: f => d.saveAs(f) }));
  }
  const list = () => fs.readdirSync(DIR).filter(f => !f.startsWith('.')), before = new Set(list()), t0 = Date.now();
  await act();
  for (;;) {
    const now = list().filter(f => !before.has(f) && fs.statSync(path.join(DIR, f)).size > 0);
    if (now.length >= n) {
      await new Promise(r => setTimeout(r, 200));
      return now.map(f => ({ name: f, t: fs.statSync(path.join(DIR, f)).mtimeMs })).sort((a, b) => a.t - b.t).map(({ name }) => ({ name, saveAs: async to => { fs.copyFileSync(path.join(DIR, name), to); fs.rmSync(path.join(DIR, name)); } }));
    }
    if (Date.now() - t0 > timeout) throw new Error(now.length + ' of ' + n + ' files saved in ' + DIR);
    await new Promise(r => setTimeout(r, 200));
  }
}
