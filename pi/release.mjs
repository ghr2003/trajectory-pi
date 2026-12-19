import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createHash } from 'node:crypto';
import { digest } from './domain.mjs';

const here = dirname(fileURLToPath(import.meta.url));

export async function verifyController(config, configPath) {
  if (!config.release?.manifest_path || !config.release.release_id) {
    throw new Error('Session requires an immutable release manifest');
  }
  const path = resolve(dirname(configPath), config.release.manifest_path);
  const raw = await readFile(path);
  const manifest = JSON.parse(raw);
  if (
    manifest.release_id !== config.release.release_id ||
    manifest.catalog_digest !== config.release.catalog_digest ||
    manifest.protocol_digest !== config.release.protocol_digest
  ) {
    throw new Error('Local release binding differs from SESSION');
  }
  for (const [name, expected] of Object.entries(manifest.files ?? {})) {
    if (!name.startsWith('pi/') || name.includes('node_modules/')) continue;
    const actual = createHash('sha256').update(await readFile(resolve(here, name.slice(3)))).digest('hex');
    if (actual !== expected) throw new Error(`Controller changed after release: ${name}`);
  }
  const node = process.versions.node.split('.').map(Number);
  if (node[0] < 22 || (node[0] === 22 && node[1] < 19)) {
    throw new Error('Pi requires Node >=22.19.0');
  }

  const lockPath = resolve(here, 'RUNTIME_LOCK.json');
  if (existsSync(lockPath)) {
    const lock = JSON.parse(await readFile(lockPath, 'utf8'));
    for (const [name, expected] of Object.entries(lock.packages ?? {})) {
      const packagePath = resolve(here, 'node_modules', name, 'package.json');
      const packageBytes = await readFile(packagePath);
      const pkg = JSON.parse(packageBytes);
      if (
        pkg.version !== expected.version ||
        createHash('sha256').update(packageBytes).digest('hex') !== expected.package_sha256
      ) {
        throw new Error(`Runtime dependency differs from locked installation: ${name}`);
      }
    }
  } else if (existsSync(resolve(here, 'node_modules')) && !config.release?.skip_runtime_lock) {
    const pkgManifest = JSON.parse(await readFile(resolve(here, 'package.json'), 'utf8'));
    for (const [name, spec] of Object.entries(pkgManifest.dependencies ?? {})) {
      if (typeof spec !== 'string' || spec.startsWith('http') || spec.startsWith('file:')) continue;
      const packagePath = resolve(here, 'node_modules', name, 'package.json');
      if (!existsSync(packagePath)) continue;
      const installed = JSON.parse(await readFile(packagePath, 'utf8'));
      const cleanSpec = spec.replace(/^[~^=<>]+/, '');
      if (cleanSpec && installed.version !== cleanSpec) {
        throw new Error(`Runtime dependency version differs from package.json: ${name}@${installed.version} != ${spec}`);
      }
    }
  }

  return {
    release_id: manifest.release_id,
    catalog_digest: manifest.catalog_digest,
    protocol_digest: manifest.protocol_digest,
    controller_digest: digest(
      Object.fromEntries(Object.entries(manifest.files ?? {}).filter(([name]) => name.startsWith('pi/')))
    ),
    manifest_path: path,
    manifest_sha256: createHash('sha256').update(raw).digest('hex'),
  };
}
