import { mkdir, open, readFile, unlink } from 'node:fs/promises';
import path from 'node:path';

/** PGlite NodeFS requires one process per directory, including seed scripts. */
export async function acquireDatabaseLock(directory: string): Promise<() => Promise<void>> {
  const lock = `${path.resolve(directory)}.signorder.lock`;
  await mkdir(path.dirname(lock), { recursive: true });
  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      const file = await open(lock, 'wx');
      try { await file.writeFile(JSON.stringify({ pid: process.pid })); } finally { await file.close(); }
      return async () => {
        const owner = JSON.parse(await readFile(lock, 'utf8'));
        if (owner.pid === process.pid) await unlink(lock);
      };
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'EEXIST') throw error;
      let owner;
      try { owner = JSON.parse(await readFile(lock, 'utf8')); } catch {
        throw new Error(`Database lock is unreadable: ${lock}. Check that no other SignOrder process is running.`);
      }
      if (!Number.isInteger(owner.pid) || owner.pid <= 0) throw new Error('Invalid database lock owner');
      let running = true;
      try { process.kill(owner.pid, 0); } catch (reason) {
        if ((reason as NodeJS.ErrnoException).code === 'ESRCH') running = false;
      }
      if (running) throw new Error(`Database is already open in process ${owner.pid}. Stop it before opening ${directory}.`);
      await unlink(lock);
    }
  }
  throw new Error(`Could not acquire database lock for ${directory}`);
}
