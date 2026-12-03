import fs from 'node:fs';
import path from 'node:path';

const args = new Set(process.argv.slice(2));
const shouldReset = args.has('--reset');
const schemaOnly = args.has('--schema-only');

const dataDir = path.resolve(process.cwd(), 'data');
const dbPath = process.env.VTF_DB_PATH
  ? path.resolve(process.env.VTF_DB_PATH)
  : path.join(dataDir, 'vtf.db');

if (shouldReset) {
  for (const suffix of ['', '-wal', '-shm']) {
    const target = `${dbPath}${suffix}`;
    if (fs.existsSync(target)) {
      fs.rmSync(target, { force: true });
    }
  }
}

const { db, ensureSeedBaseline } = await import('../server/db.ts');

if (!schemaOnly) {
  ensureSeedBaseline();
}

const taskCount = (db.prepare('SELECT COUNT(*) AS c FROM tasks').get() as { c: number }).c;
const evalCount = (db.prepare('SELECT COUNT(*) AS c FROM evaluations').get() as { c: number }).c;

console.log(
  JSON.stringify({
    ok: true,
    dbPath,
    schemaOnly,
    reset: shouldReset,
    tasks: taskCount,
    evaluations: evalCount,
  }),
);

db.close();
