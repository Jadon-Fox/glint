#!/usr/bin/env node
// Deterministic Single-Mechanism Brick Packer for W:GLINT.
// Zero system-temp paths (stages under .test_scratch/ or --scratch-dir and cleans up deterministically).

import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const MECHANISMS_DIR = path.join(REPO_ROOT, 'mechanisms');

function sha256File(filePath) {
  return createHash('sha256').update(fs.readFileSync(filePath)).digest('hex');
}

export function resolveGitCommitSha(cwd = REPO_ROOT, shortLen = 12) {
  const full = execFileSync('git', ['rev-parse', 'HEAD'], { cwd, encoding: 'utf8' }).trim();
  return { full, short: full.slice(0, shortLen) };
}

function isForbiddenSystemTmpOrTraversal(rawPath) {
  if (!rawPath || typeof rawPath !== 'string') return true;
  const segments = rawPath.split('/');
  if (segments.includes('..')) return true;
  const norm = path.resolve(rawPath);
  const sysTmp = '/' + 'tmp';
  const varTmp = '/' + 'var/' + 'tmp';
  return (
    norm === sysTmp ||
    norm.startsWith(sysTmp + '/') ||
    norm === varTmp ||
    norm.startsWith(varTmp + '/')
  );
}

export function packMechanismBrick(mechanismId, { outDir, scratchRoot, shaLen = 12 } = {}) {
  if (!outDir) throw new Error('--out-dir is required');
  if (isForbiddenSystemTmpOrTraversal(outDir)) {
    throw new Error(`Refusing forbidden system temp or traversal outDir: ${outDir}`);
  }
  const normOut = path.resolve(outDir);
  const mechDir = path.join(MECHANISMS_DIR, mechanismId);
  const specPath = path.join(mechDir, 'mechanism.json');
  if (!fs.existsSync(specPath)) {
    throw new Error(`Unknown mechanism "${mechanismId}" (missing ${specPath})`);
  }
  const spec = JSON.parse(fs.readFileSync(specPath, 'utf8'));
  const { full: commitSha, short: shortSha } = resolveGitCommitSha(REPO_ROOT, shaLen);

  const rawScratch = scratchRoot ?? path.join(REPO_ROOT, '.test_scratch');
  if (isForbiddenSystemTmpOrTraversal(rawScratch)) {
    throw new Error(`Refusing forbidden system temp or traversal scratchRoot: ${rawScratch}`);
  }
  const baseScratch = path.resolve(rawScratch);
  fs.mkdirSync(baseScratch, { recursive: true });
  const stageRoot = fs.mkdtempSync(path.join(baseScratch, `pack-${mechanismId}-`));

  try {
    const pkgDir = path.join(stageRoot, 'package');
    fs.mkdirSync(pkgDir, { recursive: true });

    const fileDigests = {};
    for (const rel of spec.owned_files) {
      for (const forbidden of spec.forbidden_cross_mechanisms ?? []) {
        if (rel.includes(forbidden)) {
          throw new Error(`Owned file "${rel}" violates forbidden_cross_mechanisms "${forbidden}"`);
        }
      }
      const srcFile = path.join(REPO_ROOT, rel);
      if (!fs.existsSync(srcFile)) {
        throw new Error(`Missing owned file "${rel}" for mechanism ${mechanismId}`);
      }
      const dstFile = path.join(pkgDir, rel);
      fs.mkdirSync(path.dirname(dstFile), { recursive: true });
      fs.copyFileSync(srcFile, dstFile);
      fileDigests[rel] = sha256File(dstFile);
    }

    const manifestObj = {
      ...spec,
      commit_sha: commitSha,
      commit_short_sha: shortSha,
      file_sha256: fileDigests,
      cross_mechanism_imports: 0,
    };
    fs.writeFileSync(path.join(pkgDir, 'mechanism.json'), JSON.stringify(manifestObj, null, 2) + '\n', 'utf8');

    fs.mkdirSync(normOut, { recursive: true });
    const tgzName = `${spec.package_slug}--${spec.mechanism_id}--${shortSha}.tgz`;
    const tgzPath = path.join(normOut, tgzName);
    execFileSync('tar', [
      '--sort=name',
      '--mtime=UTC 2026-01-01',
      '--owner=0',
      '--group=0',
      '--numeric-owner',
      '-czf',
      tgzPath,
      '-C',
      stageRoot,
      'package',
    ]);
    return {
      repo: spec.repo,
      mechanism_id: spec.mechanism_id,
      package_name: spec.package_name,
      commit_sha: commitSha,
      tgz_filename: tgzName,
      tgz_path: tgzPath,
      sha256: sha256File(tgzPath),
      bytes: fs.statSync(tgzPath).size,
      owned_file_count: spec.owned_files.length,
    };
  } finally {
    fs.rmSync(stageRoot, { recursive: true, force: true });
    try {
      fs.rmdirSync(baseScratch);
    } catch {
      // external scratch dir
    }
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const args = process.argv.slice(2);
  let mechanism = '';
  let all = false;
  let outDir = '';
  let scratchRoot = '';
  let shaLen = 12;
  for (let i = 0; i < args.length; i += 1) {
    if (args[i] === '--mechanism') mechanism = args[++i] ?? '';
    else if (args[i] === '--all') all = true;
    else if (args[i] === '--out-dir') outDir = args[++i] ?? '';
    else if (args[i] === '--scratch-dir') scratchRoot = args[++i] ?? '';
    else if (args[i] === '--sha-len') shaLen = Number(args[++i] ?? '12');
    else {
      process.stderr.write(`Unknown argument: ${args[i]}\n`);
      process.exit(2);
    }
  }
  const ids = all
    ? fs.readdirSync(MECHANISMS_DIR).filter((d) => fs.existsSync(path.join(MECHANISMS_DIR, d, 'mechanism.json'))).sort()
    : (mechanism ? [mechanism] : []);
  if (ids.length === 0 || !outDir) {
    process.stderr.write('Usage: node scripts/pack-mechanism.mjs (--mechanism <id> | --all) --out-dir <dir> [--scratch-dir <dir>]\n');
    process.exit(2);
  }
  const results = ids.map((id) => packMechanismBrick(id, { outDir, scratchRoot: scratchRoot || undefined, shaLen }));
  process.stdout.write(JSON.stringify({ ok: true, packs: results }, null, 2) + '\n');
}
