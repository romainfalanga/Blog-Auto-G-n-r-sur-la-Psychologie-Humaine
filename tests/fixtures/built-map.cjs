// Browser fixtures use the same fingerprinted public assets as the Netlify build.
const { execFileSync } = require('node:child_process');
const { mkdtempSync, readFileSync, rmSync } = require('node:fs');
const { tmpdir } = require('node:os');
const path = require('node:path');

const root = path.resolve(__dirname, '../..');
const directory = mkdtempSync(path.join(tmpdir(), 'cartographie-hugo-'));
process.on('exit', () => rmSync(directory, { recursive: true, force: true }));
execFileSync(process.env.HUGO_BIN || 'hugo', ['--minify', '--destination', directory], { cwd: root });
exports.childhoodHTML = readFileSync(path.join(directory, 'cartographie/index.html'), 'utf8');
exports.symptomsHTML = readFileSync(path.join(directory, 'mes-symptomes/index.html'), 'utf8');
exports.asset = (route, pathname) => route.fulfill({ path: path.join(directory, pathname) });
