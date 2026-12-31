/**
 * #5413: when 'auto' falls back from RuVector, the fallback backend must not
 * write at `${dbPath}.ruvector`, which holds RuVector's redb store.
 */
import { describe, it, expect, vi, afterEach } from 'vitest';
import { mkdtempSync, writeFileSync, readFileSync, existsSync, rmSync, statSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

vi.mock('../../src/backends/ruvector/RuVectorBackend.js', () => ({
  RuVectorBackend: class {
    name = 'ruvector';
    constructor(_config: unknown) {}
    async initialize(): Promise<void> {
      throw new Error('native init failed (test)');
    }
  },
}));

import { createBackend, fallbackStorageConfig } from '../../src/backends/factory.js';

const dirs: string[] = [];
function tempDir(): string {
  const d = mkdtempSync(join(tmpdir(), 'agentdb-5413-'));
  dirs.push(d);
  return d;
}
afterEach(() => {
  while (dirs.length) rmSync(dirs.pop()!, { recursive: true, force: true });
});

describe('fallbackStorageConfig', () => {
  it('moves a missing .ruvector path to the backend’s own suffix', async () => {
    const p = join(tempDir(), 'mem.db.ruvector');
    expect((await fallbackStorageConfig({ dimension: 4, storagePath: p } as any, 'rvf')) as any)
      .toMatchObject({ storagePath: p.replace(/\.ruvector$/, '.rvf') });
    expect((await fallbackStorageConfig({ dimension: 4, storagePath: p } as any, 'sqljs-rvf')) as any)
      .toMatchObject({ storagePath: p.replace(/\.ruvector$/, '.rvf.sqlite') });
  });

  it('moves away from a redb file at the shared path', async () => {
    const p = join(tempDir(), 'mem.db.ruvector');
    writeFileSync(p, Buffer.from('redb\x1a\x0a\xa9\x0d\x0a not rvf'));
    const out = (await fallbackStorageConfig({ dimension: 4, storagePath: p } as any, 'rvf')) as any;
    expect(out.storagePath).toBe(p.replace(/\.ruvector$/, '.rvf'));
  });

  it('keeps a file the same backend already wrote at the shared path', async () => {
    const p = join(tempDir(), 'mem.db.ruvector');
    writeFileSync(p, Buffer.from('SFVR\x01\x05\x00\x00'));
    expect(((await fallbackStorageConfig({ dimension: 4, storagePath: p } as any, 'rvf')) as any).storagePath).toBe(p);
    writeFileSync(p, Buffer.from('SQLite format 3\x00'));
    expect(((await fallbackStorageConfig({ dimension: 4, storagePath: p } as any, 'sqljs-rvf')) as any).storagePath).toBe(p);
  });

  it('leaves other paths alone', async () => {
    const cfg = { dimension: 4, storagePath: join(tempDir(), 'custom.rvf') } as any;
    expect(await fallbackStorageConfig(cfg, 'rvf')).toBe(cfg);
    const mem = { dimension: 4 } as any;
    expect(await fallbackStorageConfig(mem, 'rvf')).toBe(mem);
  });
});

describe("createBackend('auto') after RuVector init fails", () => {
  it('does not create a file at the .ruvector path', async () => {
    const p = join(tempDir(), 'mem.db.ruvector');
    const backend = await createBackend('auto', { dimension: 4, metric: 'cosine', storagePath: p } as any);
    expect(backend.constructor.name).not.toBe('Object');
    expect(existsSync(p)).toBe(false);
    await (backend as any).close?.();
  });

  it('leaves an existing redb file unchanged', async () => {
    const p = join(tempDir(), 'mem.db.ruvector');
    const redb = Buffer.from('redb\x1a\x0a\xa9\x0d\x0a existing store');
    writeFileSync(p, redb);
    const before = statSync(p).mtimeMs;
    const backend = await createBackend('auto', { dimension: 4, metric: 'cosine', storagePath: p } as any);
    await (backend as any).close?.();
    expect(readFileSync(p).equals(redb)).toBe(true);
    expect(statSync(p).mtimeMs).toBe(before);
  });
});
