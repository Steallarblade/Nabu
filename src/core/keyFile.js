import { createHash } from 'node:crypto';
import fs from 'node:fs/promises';
import { constants as fsConstants } from 'node:fs';
import path from 'node:path';
import { spawnAsyncSafe } from './actions.js';

export const MAX_KEY_FILE_BYTES = 4096;

function normalizedPath(value) {
  return value ? path.resolve(String(value)).replaceAll('\\', '/').toLowerCase() : '';
}

export function stableEngineIdentity(engineType, executablePath, keyFilePath) {
  const identity = [String(engineType || '').toLowerCase(), normalizedPath(executablePath), normalizedPath(keyFilePath)];
  return createHash('sha256').update(identity.join('\0')).digest('hex');
}

export function consentMatches(record, engine) {
  if (!record || !engine) return false;
  if (String(record.engineType || '').toLowerCase() !== String(engine.kind || '').toLowerCase()) return false;
  if (normalizedPath(record.executablePath) !== normalizedPath(engine.executablePath)) return false;
  const liveKeyPath = engine.settings?.apiKeyFile;
  return !liveKeyPath || normalizedPath(liveKeyPath) === normalizedPath(record.keyFilePath);
}

export function maskPathSuffix(filePath) {
  const base = path.basename(String(filePath || ''));
  const ext = path.extname(base);
  const stem = ext ? base.slice(0, -ext.length) : base;
  const visible = stem.length > 2 ? stem.slice(0, 2) : '';
  const masked = `${visible}••••${ext}`;
  const dir = path.dirname(String(filePath || ''));
  return `${dir}${dir === path.parse(dir).root ? '' : path.sep}${masked}`;
}

function decodeUtf8(bytes) {
  try { return new TextDecoder('utf-8', { fatal: true }).decode(bytes).replace(/^\uFEFF/, '').trim(); }
  catch { throw new Error('Key file is not valid UTF-8 text.'); }
}

async function readPosixKeyFile(filePath) {
  if (!fsConstants.O_NOFOLLOW) throw new Error('This platform cannot safely reject symlinked key files.');
  const absolute = path.resolve(filePath);
  const root = path.parse(absolute).root;
  const parts = path.relative(root, absolute).split(path.sep).filter(Boolean);
  let parent = root;
  for (const segment of parts.slice(0, -1)) {
    parent = path.join(parent, segment);
    const parentStat = await fs.lstat(parent);
    if (parentStat.isSymbolicLink() || !parentStat.isDirectory()) throw new Error('Key file path contains a symlink or non-directory parent.');
  }
  let handle;
  try { handle = await fs.open(absolute, fsConstants.O_RDONLY | fsConstants.O_NOFOLLOW); }
  catch { throw new Error('Key file could not be opened as a non-symlink file.'); }
  try {
    const stat = await handle.stat();
    if (!stat.isFile()) throw new Error('Key file must be a regular file.');
    if (stat.size >= MAX_KEY_FILE_BYTES) throw new Error('Key file must be smaller than 4 KB.');
    const buffer = Buffer.alloc(MAX_KEY_FILE_BYTES);
    const { bytesRead } = await handle.read(buffer, 0, buffer.length, 0);
    if (bytesRead >= MAX_KEY_FILE_BYTES) throw new Error('Key file must be smaller than 4 KB.');
    return decodeUtf8(buffer.subarray(0, bytesRead));
  } finally { await handle.close(); }
}

const WINDOWS_SAFE_READER = String.raw`
$ErrorActionPreference = 'Stop'
$source = @'
using System;
using System.IO;
using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;
public static class IVKeyFileReader {
  const uint GENERIC_READ = 0x80000000;
  const uint FILE_SHARE_READ = 0x00000001;
  const uint FILE_SHARE_WRITE = 0x00000002;
  const uint FILE_SHARE_DELETE = 0x00000004;
  const uint OPEN_EXISTING = 3;
  const uint FILE_FLAG_OPEN_REPARSE_POINT = 0x00200000;
  const uint FILE_FLAG_BACKUP_SEMANTICS = 0x02000000;
  const uint FILE_READ_ATTRIBUTES = 0x00000080;
  const uint FILE_ATTRIBUTE_DIRECTORY = 0x10;
  const uint FILE_ATTRIBUTE_REPARSE_POINT = 0x400;
  const int FileStandardInfo = 1;
  const int FileAttributeTagInfo = 9;
  const uint FILE_TYPE_DISK = 1;
  [StructLayout(LayoutKind.Sequential)] struct StandardInfo {
    public long AllocationSize; public long EndOfFile; public uint NumberOfLinks;
    [MarshalAs(UnmanagedType.U1)] public bool DeletePending;
    [MarshalAs(UnmanagedType.U1)] public bool Directory;
  }
  [StructLayout(LayoutKind.Sequential)] struct AttributeTagInfo { public uint FileAttributes; public uint ReparseTag; }
  [DllImport("kernel32.dll", CharSet=CharSet.Unicode, SetLastError=true)]
  static extern SafeFileHandle CreateFileW(string name, uint access, uint share, IntPtr security, uint creation, uint flags, IntPtr template);
  [DllImport("kernel32.dll", SetLastError=true)] static extern bool GetFileInformationByHandleEx(SafeFileHandle h, int infoClass, out StandardInfo info, uint size);
  [DllImport("kernel32.dll", SetLastError=true)] static extern bool GetFileInformationByHandleEx(SafeFileHandle h, int infoClass, out AttributeTagInfo info, uint size);
  [DllImport("kernel32.dll", SetLastError=true)] static extern uint GetFileType(SafeFileHandle h);
  public static byte[] Read(string name) {
    using (SafeFileHandle h = CreateFileW(name, GENERIC_READ, FILE_SHARE_READ, IntPtr.Zero, OPEN_EXISTING,
      FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS, IntPtr.Zero)) {
      if (h.IsInvalid) throw new IOException("open failed");
      StandardInfo standard; AttributeTagInfo attributes;
      if (!GetFileInformationByHandleEx(h, FileStandardInfo, out standard, (uint)Marshal.SizeOf(typeof(StandardInfo)))) throw new IOException("stat failed");
      if (!GetFileInformationByHandleEx(h, FileAttributeTagInfo, out attributes, (uint)Marshal.SizeOf(typeof(AttributeTagInfo)))) throw new IOException("attributes failed");
      if (GetFileType(h) != FILE_TYPE_DISK || standard.Directory ||
          (attributes.FileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) != 0) throw new IOException("not a regular file");
      if (standard.EndOfFile < 0 || standard.EndOfFile >= 4096) throw new IOException("too large");
      byte[] buffer = new byte[4096]; int total = 0;
      using (FileStream stream = new FileStream(h, FileAccess.Read, 1024, false)) {
        while (total < buffer.Length) { int n = stream.Read(buffer, total, buffer.Length - total); if (n == 0) break; total += n; }
      }
      if (total >= 4096) throw new IOException("too large");
      byte[] output = new byte[total]; Array.Copy(buffer, output, total); return output;
    }
  }
}
'@
Add-Type -TypeDefinition $source -Language CSharp
try {
  $bytes = [IVKeyFileReader]::Read($env:IV_KEY_FILE_PATH)
  [Console]::Out.Write([Convert]::ToBase64String($bytes))
} catch { exit 31 }
`;

async function readWindowsKeyFile(filePath, { onTrigger } = {}) {
  const result = await spawnAsyncSafe('powershell.exe', ['-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-Command', WINDOWS_SAFE_READER], {
    encoding: 'utf8', timeout: 10000, maxBuffer: 8192, windowsHide: true, shell: false,
    env: { ...process.env, IV_KEY_FILE_PATH: filePath }, onTrigger, caller: 'keyfile.read',
  });
  if (result.error || result.status !== 0) throw new Error('Key file must be a readable regular file, not a link or directory, and smaller than 4 KB.');
  const encoded = String(result.stdout || '').trim();
  if (!encoded) throw new Error('Key file is empty.');
  return decodeUtf8(Buffer.from(encoded, 'base64'));
}

export async function readKeyFile(filePath, options = {}) {
  if (typeof filePath !== 'string' || !filePath.trim()) throw new Error('Key file path is unavailable.');
  const contents = process.platform === 'win32' ? await readWindowsKeyFile(filePath, options) : await readPosixKeyFile(filePath);
  if (!contents) throw new Error('Key file is empty.');
  return contents;
}
