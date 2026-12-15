#!/usr/bin/env node
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const SELF = path.resolve(fileURLToPath(import.meta.url));

const FORBIDDEN_TOKENS =
  '(?:research[_-]ledger|mam[_-]database|multi[_-]agent[_-]memory|diagnostic[_-]memory[_-]database|tier1[_-]crt|parked[_-]kv|llmve[_-]meaning)';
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

if (!fs.existsSync(path.join(ROOT, 'hanid_relational_prior_loader.py'))) {
  violations.push({ file: 'hanid_relational_prior_loader.py', rule: 'MISSING_READONLY_COORDINATE_CODEC_PRIOR_LOADER' });
}

function scan(relDir) {
  const start = relDir ? path.join(ROOT, relDir) : ROOT;
  if (!fs.existsSync(start)) return;
  for (const ent of fs.readdirSync(start, { withFileTypes: true })) {
    if (ent.name === '.git' || ent.name === '__pycache__' || ent.name === '.pytest_cache' || ent.name === '.test_scratch' || ent.name === 'node_modules') {
      continue;
    }
    const relPath = relDir ? path.join(relDir, ent.name) : ent.name;
    const full = path.join(ROOT, relPath);
    if (ent.isDirectory()) {
      scan(relPath);
    } else if (SCAN_EXT_RE.test(ent.name) && full !== SELF) {
      const txt = fs.readFileSync(full, 'utf8');
      if (!ent.name.endsWith('.json') && FORBIDDEN_IMPORT_RE.test(txt)) {
        violations.push({ file: relPath, rule: 'FORBIDDEN_UPWARD_MUTABLE_DB_OR_PARKED_KV_IMPORT' });
      }
      if (FORBIDDEN_CRT_RE.test(txt)) {
        violations.push({ file: relPath, rule: 'FORBIDDEN_PARKED_KV_CRT_LITERAL' });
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
      readOnlySnapshotPriorLoaderVerified: true,
      upwardDbImports: 0,
    },
    null,
    2
  ) + '\n'
);
