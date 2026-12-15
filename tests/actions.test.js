import test from 'node:test';
import assert from 'node:assert/strict';
import { safeChildOptions, logOutbound, logShellAction, spawnAsyncSafe } from '../src/core/actions.js';

test('all wrapped child processes are hidden and never use a shell', () => {
  assert.deepEqual(safeChildOptions({ encoding: 'utf8', shell: true, windowsHide: false }), { encoding: 'utf8', shell: false, windowsHide: true });
});

test('child process helper is asynchronous and captures output without a shell', async () => {
  const result = await spawnAsyncSafe(process.execPath, ['-e', "process.stdout.write('async-ok')"], { encoding: 'utf8' });
  assert.equal(result.status, 0);
  assert.equal(result.stdout, 'async-ok');
  assert.equal(result.stderr, '');
});

test('trigger diagnostics retain target and caller but drop URL query secrets', () => {
  const rows = [];
  logOutbound((row) => rows.push(row), 'http://127.0.0.1:1234/v1/models?api_key=never-log-this', 'test.probe');
  logShellAction((row) => rows.push(row), 'openExternal', 'https://example.test/path?token=never-log-this', 'test.shell');
  assert.equal(rows.length, 2);
  assert.equal(rows[0].target, '127.0.0.1:1234/v1/models');
  assert.equal(rows[1].target, 'https://example.test/path');
  assert.ok(rows.every((row) => row.timestamp));
  assert.equal(JSON.stringify(rows).includes('never-log-this'), false);
});
