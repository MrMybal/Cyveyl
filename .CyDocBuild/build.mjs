import { readFile, mkdir, copyFile } from 'node:fs/promises';
import { dirname, resolve, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';

const workspace = dirname(fileURLToPath(import.meta.url));
const root = resolve(process.env.CYDOC_ROOT || join(workspace, 'node_modules/cydoc'));
const command = process.argv[2] || 'build';
if (!['build', 'check'].includes(command)) throw new Error('Expected build or check.');
let pkg;
try {
  pkg = JSON.parse(await readFile(join(root, 'package.json'), 'utf8'));
} catch {
  throw new Error('Install the official CyDoc 0.2.0 archive in .CyDocBuild, or set CYDOC_ROOT to its built checkout. See .CyDocBuild/README.md.');
}
if (pkg.name !== 'cydoc' || pkg.version !== '0.2.0' ||
    pkg.repository?.url !== 'git+https://github.com/MrMybal/CyDoc.git') {
  throw new Error('This manual requires the official CyDoc 0.2.0 package.');
}
console.log(`Generating Cyveyl documentation with CyDoc ${pkg.version}`);
const result = spawnSync(process.execPath, [join(root, 'tools/cli.mjs'), command,
  join(workspace, 'cydoc.config.json')], { cwd: workspace, stdio: 'inherit' });
if (result.error) throw result.error;
if (result.status !== 0) process.exit(result.status || 1);
const output = resolve(workspace, '../Documentation');
await mkdir(join(output, 'DocData'), { recursive: true });
await copyFile(join(root, 'LICENSE'), join(output, 'DocData/cydoc.LICENSE.txt'));
await copyFile(join(workspace, 'DocAI.md'), join(output, 'DocAI.md'));
