import { PGlite } from '@electric-sql/pglite';
import { drizzle } from 'drizzle-orm/pglite';
import { migrate } from 'drizzle-orm/pglite/migrator';
import path from 'node:path';
import * as schema from './schema';
import { acquireDatabaseLock } from './lock';

/**
 * PGlite is real Postgres compiled to WASM, running in-process.
 *
 * We get actual Postgres semantics — jsonb, serial, foreign keys, the same SQL
 * we would write against a hosted instance — with no Docker daemon and no
 * connection string to configure. When this moves to a real server, the schema
 * and every query carry over unchanged; only this file changes.
 */

/**
 * Where the database lives. Read lazily, on first connection rather than at
 * module load, so a caller can still choose before the first query -- which is
 * what lets the test suite opt into an in-memory database without having to
 * dynamic-import every module that touches it.
 *
 * PGLITE_DATA_DIR=memory gives a throwaway in-process database.
 */
function dataDir(): string | undefined {
  const configured = process.env.PGLITE_DATA_DIR;
  if (configured === 'memory') return undefined;
  return configured ?? path.join(process.cwd(), '.pglite');
}

type Db = ReturnType<typeof drizzle<typeof schema>>;

// Cache across HMR reloads in dev, or every edit leaks a database handle.
const globalForDb = globalThis as unknown as {
  __signorderDb?: Promise<Db>;
  __signorderClient?: PGlite;
  __signorderRelease?: () => Promise<void>;
};

async function create(): Promise<Db> {
  const dir = dataDir();
  const release = dir ? await acquireDatabaseLock(dir) : undefined;
  const client = dir ? new PGlite(dir) : new PGlite();
  try {
    const db = drizzle(client, { schema });
    await migrate(db, { migrationsFolder: path.join(process.cwd(), 'drizzle') });
    globalForDb.__signorderClient = client;
    globalForDb.__signorderRelease = release;
    return db;
  } catch (error) {
    await client.close().catch(() => {});
    await release?.();
    throw error;
  }
}

export function getDb(): Promise<Db> {
  globalForDb.__signorderDb ??= create().catch((error) => {
    globalForDb.__signorderDb = undefined;
    throw error;
  });
  return globalForDb.__signorderDb;
}

export async function closeDb(): Promise<void> {
  if (globalForDb.__signorderDb) await globalForDb.__signorderDb.catch(() => {});
  await globalForDb.__signorderClient?.close();
  await globalForDb.__signorderRelease?.();
  globalForDb.__signorderClient = undefined;
  globalForDb.__signorderRelease = undefined;
  globalForDb.__signorderDb = undefined;
}

export { schema };
