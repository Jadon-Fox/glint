#!/usr/bin/env node
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const SELF = path.resolve(fileURLToPath(import.meta.url));
const ALLOW_ACTIVE_PYTEST_CACHE = process.argv.includes('--inside-pytest');

const FORBIDDEN_TOKENS =
  '(?:research[_-]ledger|mam[_-]database|multi[_-]agent[_-]memory|diagnostic[_-]memory[_-]database|vram[_-]geometry[_-]mapper|pattern[_-]matching[_-]machine|semantic[_-]proposition[_-]parser|tier1[_-]crt|parked[_-]kv|llmve[_-]meaning|node:sqlite|sqlite3)';
const FORBIDDEN_IMPORT_RE = new RegExp(
  [
    `from\\s+['"\`][^'"\`]*${FORBIDDEN_TOKENS}[^'"\`]*['"\`]`,
    `(?:^|\\n|;)\\s*import\\s+['"\`][^'"\`]*${FORBIDDEN_TOKENS}[^'"\`]*['"\`]`,
    `import\\s*\\([^)]*${FORBIDDEN_TOKENS}[^)]*\\)`,
    `require\\s*\\(\\s*['"\`][^'"\`]*${FORBIDDEN_TOKENS}[^'"\`]*['"\`]`,
    `#include\\s+[<"][^>"]*${FORBIDDEN_TOKENS}[^>"]*[>"]`,
    `(?:^|\\n)\\s*(?:from\\s+[^\\s#\\n]*${FORBIDDEN_TOKENS}|import\\s+[^\\n#]*${FORBIDDEN_TOKENS})`,
  ].join('|'),
  'im',
);
const FORBIDDEN_CRT_RE = /\[CRT:[A-Za-z0-9_.:-]+\]/;
const SCAN_EXT_RE = /\.(?:py|mojo|cu|cpp|c|hpp|h|mjs|cjs|js|mts|ts|json)$/;

const violations = [];

if (fs.existsSync(path.join(ROOT, 'hanid_relational_prior_loader.py'))) {
  violations.push({
    file: 'hanid_relational_prior_loader.py',
    rule: 'RETIRED_PYTHON_PRIOR_LOADER_STILL_PRESENT',
  });
}

const REQUIRED_NATIVE_PRIOR_FILES = [
  'include/glint_hanid_prior_v1.h',
  'tools/glint_hanid_prior_verify.cpp',
  'mojo/glint/hanid_prior.mojo',
  'mojo/test_hanid_prior.mojo',
  'mechanisms/binary-hanid-prior-reader/mechanism.json',
  'scripts/pack-mechanism.mjs',
];
for (const reqFile of REQUIRED_NATIVE_PRIOR_FILES) {
  if (!fs.existsSync(path.join(ROOT, reqFile))) {
    violations.push({
      file: reqFile,
      rule: 'MISSING_NATIVE_BINARY_HANID_PRIOR_READER',
    });
  }
}

function scan(relDir) {
  const start = relDir ? path.join(ROOT, relDir) : ROOT;
  if (!fs.existsSync(start)) return;
  for (const ent of fs.readdirSync(start, { withFileTypes: true })) {
    if (ent.name === '.git' || ent.name === 'node_modules') {
      continue;
    }
    const relPath = relDir ? path.join(relDir, ent.name) : ent.name;
    if (ent.name === '.test_scratch') {
      violations.push({ file: relPath, rule: 'FORBIDDEN_SCRATCH_RESIDUE_PRESENT' });
      continue;
    }
    if ((ent.name === '.pytest_cache' || ent.name === '__pycache__') && !ALLOW_ACTIVE_PYTEST_CACHE) {
      violations.push({ file: relPath, rule: 'FORBIDDEN_CACHE_RESIDUE_PRESENT' });
      continue;
    }
    if (ent.name === '.pytest_cache' || ent.name === '__pycache__') {
      continue;
    }
    const full = path.join(ROOT, relPath);
    if (ent.isDirectory()) {
      scan(relPath);
    } else {
      if (ent.name.endsWith('.sql') || ent.name.endsWith('.sqlite') || ent.name.endsWith('.sqlite3')) {
        violations.push({ file: relPath, rule: 'FORBIDDEN_SQL_OR_SQLITE_ARTIFACT' });
      }
      if (SCAN_EXT_RE.test(ent.name) && full !== SELF) {
        const txt = fs.readFileSync(full, 'utf8');
        if (!ent.name.endsWith('.json') && FORBIDDEN_IMPORT_RE.test(txt)) {
          violations.push({ file: relPath, rule: 'FORBIDDEN_CROSS_REPO_OR_SQLITE_IMPORT' });
        }
        if (FORBIDDEN_CRT_RE.test(txt)) {
          violations.push({ file: relPath, rule: 'FORBIDDEN_PARKED_KV_CRT_LITERAL' });
        }
      }
    }
  }
}

scan('');

if (violations.length > 0) {
  process.stderr.write(JSON.stringify({ ok: false, scope: 'W:GLINT', violations }, null, 2) + '\n');
  process.exit(1);
}
process.stdout.write(
  JSON.stringify(
    {
      ok: true,
      scope: 'W:GLINT',
      nativeBinaryPriorReaderVerified: true,
      pythonPriorLoaderRetired: true,
      upwardDbImports: 0,
      crossRepoImports: 0,
    },
    null,
    2,
  ) + '\n',
);
