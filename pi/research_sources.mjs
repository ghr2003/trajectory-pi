/**
 * Trusted host-side autonomous external source fetcher for research sessions (V2 §3.3).
 *
 * Supports `search`, `read`, `sample`, and bounded `batch` across real public providers:
 *   - `arxiv` (Atom API search, HTML/abstract read + outbound repo/project link discovery)
 *   - `github` (REST repo search, pinned commit SHA resolution, tree/search/line-range file read)
 *   - `huggingface` (Hub dataset search, pinned revision card/tree read, pre-download byte-checked sampling)
 * Plus an extensible provider registry.
 *
 * Security & Accounting invariants:
 *   - Runs strictly on the trusted controller host (Python worker remains 100% offline).
 *   - Zero network calls when `enabled !== true`.
 *   - Recursive raw + URL-decoded case-insensitive outbound privacy sanitizer (blocks paths, creds, sealed tokens).
 *   - Strict HTTPS-only, port-443-only, no-credentials URLs, full IPv4/IPv6/CGNAT/mapped-IPv6 private-IP block,
 *     and DNS resolution IP validation when using real network fetch.
 *   - Strict ref/segment validation blocking `..`, `%2e%2e`, `?`, `#`, `\`.
 *   - Unified per-HTTP-request metering + streaming byte-cap metering (aborted bytes charged) + full-body timeout.
 *   - Stages fetched excerpts/files into a research-only read-only directory (NEVER Solver's public/history).
 */
import { createHash } from 'node:crypto';
import { lookup as dnsLookup } from 'node:dns/promises';
import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { isIP } from 'node:net';
import { dirname, join, resolve } from 'node:path';

export const DEFAULT_ALLOWED_HOSTS = Object.freeze({
  arxiv: ['export.arxiv.org', 'arxiv.org'],
  github: ['api.github.com', 'raw.githubusercontent.com'],
  huggingface: ['huggingface.co'],
});

const FORBIDDEN_OUTBOUND_PATTERNS = [
  /\/(?:Users|root|home|mnt\/pfs)\//i,
  /\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{16,})\b/i,
  /\bBearer[\s\r\n]+[A-Za-z0-9._-]{16,}\b/i,
  /CASE_PRIVATE\.json|EXPECTED_CLOCKS\.npz|SEALED_SECRET/i,
];

const ARXIV_ID_RE = /^(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[a-z-]+)?\/\d{7})(?:v\d+)?$/i;
const SAFE_SEGMENT_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$/;
const SAFE_COMMIT_RE = /^[A-Za-z0-9._/-]{1,80}$/;

function sha256Text(text) {
  return createHash('sha256').update(String(text)).digest('hex');
}

function sha256Buf(buf) {
  return createHash('sha256').update(buf).digest('hex');
}

function safeFsName(raw) {
  return String(raw || 'item').replace(/[^A-Za-z0-9._-]+/g, '_').replace(/^[._-]+|[._-]+$/g, '').slice(0, 80) || 'item';
}

function tolerantDecodePass(str) {
  try {
    return decodeURIComponent(str);
  } catch {
    // Lone invalid '%' MUST NOT disable decoding of valid %XX runs elsewhere in the string (NEW-P1-2)!
    return String(str).replace(/(?:%[0-9a-fA-F]{2})+/g, (seq) => {
      try {
        return decodeURIComponent(seq);
      } catch {
        return seq.replace(/%[0-9a-fA-F]{2}/g, b => String.fromCharCode(parseInt(b.slice(1), 16)));
      }
    });
  }
}

function multiDecodeUri(raw) {
  let cur = String(raw || '');
  for (let i = 0; i < 3; i += 1) {
    const next = tolerantDecodePass(cur);
    if (next === cur) break;
    cur = next;
  }
  return cur;
}

function escapeRegExp(s) {
  return String(s).replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function sanitizeSingleString(value, lowerForbiddenTokens) {
  const raw = String(value || '');
  const decoded = multiDecodeUri(raw);
  for (const cand of [raw, decoded]) {
    for (const rx of FORBIDDEN_OUTBOUND_PATTERNS) {
      if (rx.test(cand)) {
        throw new Error(`Outbound privacy policy blocked query/ref containing restricted pattern (${rx.source})`);
      }
    }
    const low = cand.toLowerCase();
    for (const tok of lowerForbiddenTokens) {
      if (!tok) continue;
      if (tok.length < 6) {
        // Short case IDs (e.g. 'P1', 'P2') use alphanumeric boundary matching so 'step1'/'exp1'/'clip1' stay allowed (NEW-P2-2)
        const rx = new RegExp(`(?<![a-z0-9])${escapeRegExp(tok)}(?![a-z0-9])`, 'i');
        if (rx.test(low)) {
          throw new Error('Outbound privacy policy blocked query/ref containing sealed token');
        }
      } else if (low.includes(tok)) {
        throw new Error('Outbound privacy policy blocked query/ref containing sealed token');
      }
    }
  }
}

function sanitizeOutboundPayload(obj, forbiddenTokens = []) {
  const lowerTokens = (forbiddenTokens || []).map(t => String(t || '').toLowerCase()).filter(Boolean);
  const stack = [obj];
  while (stack.length > 0) {
    const cur = stack.pop();
    if (cur === null || cur === undefined) continue;
    if (typeof cur === 'string') {
      sanitizeSingleString(cur, lowerTokens);
    } else if (Array.isArray(cur)) {
      for (const item of cur) stack.push(item);
    } else if (typeof cur === 'object') {
      for (const [k, v] of Object.entries(cur)) {
        sanitizeSingleString(k, lowerTokens);
        stack.push(v);
      }
    }
  }
}

function ipv4StringFromBigInt(v32) {
  const n = Number(v32 & 0xffffffffn);
  return `${(n >>> 24) & 255}.${(n >>> 16) & 255}.${(n >>> 8) & 255}.${n & 255}`;
}

function parseIpv6ToBigInt(rawIp) {
  const s = String(rawIp || '').split('%')[0].toLowerCase();
  const parts = s.split('::');
  if (parts.length > 2) return null;
  const expandSide = (side) => {
    if (!side) return [];
    const tokens = side.split(':');
    const out = [];
    for (let i = 0; i < tokens.length; i += 1) {
      const tok = tokens[i];
      if (tok.includes('.')) {
        if (i !== tokens.length - 1 || isIP(tok) !== 4) return null;
        const o = tok.split('.').map(Number);
        out.push((o[0] << 8) | o[1], (o[2] << 8) | o[3]);
      } else {
        if (!/^[0-9a-f]{1,4}$/.test(tok)) return null;
        out.push(parseInt(tok, 16));
      }
    }
    return out;
  };
  const left = expandSide(parts[0]);
  if (left === null) return null;
  let groups;
  if (parts.length === 1) {
    if (left.length !== 8) return null;
    groups = left;
  } else {
    const right = expandSide(parts[1]);
    if (right === null) return null;
    const missing = 8 - (left.length + right.length);
    if (missing < 1) return null;
    groups = [...left, ...new Array(missing).fill(0), ...right];
  }
  let acc = 0n;
  for (const g of groups) acc = (acc << 16n) | BigInt(g);
  return acc;
}

export function isPrivateOrReservedIp(rawHost) {
  const host = String(rawHost || '').trim().replace(/^\[|\]$/g, '').toLowerCase();
  if (!host) return true;
  if (host === 'localhost' || host.endsWith('.localhost') || host.endsWith('.local')) return true;

  const ipVer = isIP(host);
  if (ipVer === 4) {
    const parts = host.split('.').map(Number);
    if (parts.length !== 4 || parts.some(n => !Number.isInteger(n) || n < 0 || n > 255)) return true;
    const [a, b] = parts;
    if (a === 0 || a === 10 || a === 127) return true;
    if (a === 100 && b >= 64 && b <= 127) return true; // CGNAT 100.64.0.0/10
    if (a === 169 && b === 254) return true; // Link-local
    if (a === 172 && b >= 16 && b <= 31) return true;
    if (a === 192 && b === 168) return true;
    if (a === 192 && b === 0 && (parts[2] === 0 || parts[2] === 2)) return true;
    if (a === 198 && (b === 18 || b === 19)) return true; // Benchmarking
    if (a === 198 && b === 51 && parts[2] === 100) return true; // TEST-NET-2 (RFC 5737)
    if (a === 203 && b === 0 && parts[2] === 113) return true; // TEST-NET-3 (RFC 5737)
    if (a >= 224) return true; // Multicast & reserved
    return false;
  }
  if (ipVer === 6) {
    const v = parseIpv6ToBigInt(host);
    if (v === null) return true;
    if (v === 0n || v === 1n) return true; // ::/128 unspecified, ::1/128 loopback (including 0:0:...:1)
    const top96 = v >> 32n;
    // ::/96 IPv4-compatible (e.g. ::7f00:1), ::ffff:0:0/96 IPv4-mapped, ::ffff:0:0:0/96 IPv4-translated (top96=0xffff0000), 64:ff9b::/96 NAT64
    if (
      top96 === 0n
      || top96 === 0xffffn
      || top96 === 0xffff0000n
      || top96 === 0x0064ff9b0000000000000000n
    ) {
      return isPrivateOrReservedIp(ipv4StringFromBigInt(v));
    }
    if ((v >> 80n) === 0x0064ff9b0001n) return true; // 64:ff9b:1::/48 local-use NAT64
    if ((v >> 64n) === 0x0100000000000000n) return true; // 100::/64 discard-only (RFC 6666)
    if ((v >> 96n) === 0x20010000n) return true; // 2001::/32 Teredo (RFC 4380)
    if ((v >> 96n) === 0x20010db8n) return true; // 2001:db8::/32 documentation
    const top16 = Number(v >> 112n);
    if (top16 === 0x2002) return true; // 2002::/16 6to4 (deprecated transition, embeds arbitrary IPv4)
    if ((top16 & 0xfe00) === 0xfc00) return true; // fc00::/7 ULA
    if ((top16 & 0xffc0) === 0xfe80) return true; // fe80::/10 link-local
    if ((top16 & 0xffc0) === 0xfec0) return true; // fec0::/10 site-local (deprecated)
    if ((top16 & 0xff00) === 0xff00) return true; // ff00::/8 multicast
    return false;
  }
  return false;
}

const DEFAULT_PROVIDER_HOST_SET = new Set(
  Object.values(DEFAULT_ALLOWED_HOSTS).flat().map(h => h.toLowerCase()),
);

function isRfc2544ProxyFakeIp(rawIp) {
  const ip = String(rawIp || '').trim();
  if (isIP(ip) !== 4) return false;
  const parts = ip.split('.').map(Number);
  return parts.length === 4 && parts[0] === 198 && (parts[1] === 18 || parts[1] === 19);
}

export function isHostBypassedByNoProxy(host) {
  // Union both no_proxy and NO_PROXY (fail-closed) and support '*.example.com' matching undici EnvHttpProxyAgent
  const parts = [process.env.no_proxy, process.env.NO_PROXY]
    .map(v => String(v || '').trim())
    .filter(Boolean);
  if (!parts.length) return false;
  const target = String(host || '').trim().toLowerCase().replace(/\.$/, '');
  if (!target) return false;
  for (const item of parts.join(',').split(',')) {
    let pat = item.trim().toLowerCase();
    if (!pat) continue;
    if (pat === '*') return true;
    // Strip optional :port suffix (for non-IPv6 entries)
    if (!pat.startsWith('[')) {
      const colon = pat.indexOf(':');
      if (colon !== -1) pat = pat.slice(0, colon);
    }
    if (pat.startsWith('*.')) pat = pat.slice(1); // '*.example.com' -> '.example.com'
    pat = pat.replace(/\.$/, '');
    if (!pat) continue;
    if (pat.startsWith('.')) {
      const suffix = pat.slice(1);
      if (suffix && (target === suffix || target.endsWith(`.${suffix}`))) return true;
    } else if (target === pat || target.endsWith(`.${pat}`)) {
      return true;
    }
  }
  return false;
}

export function hasActiveEnvHttpsProxy(host) {
  if (process.env.NODE_USE_ENV_PROXY !== '1') return false;
  // Match Node/undici EnvHttpProxyAgent precedence (lowercase https_proxy preferred over HTTPS_PROXY)
  const proxyRaw = String(process.env.https_proxy ?? process.env.HTTPS_PROXY ?? '').trim();
  if (!proxyRaw) return false;
  try {
    const pu = new URL(proxyRaw);
    if (pu.protocol !== 'http:' && pu.protocol !== 'https:') return false;
    if (!pu.hostname) return false;
  } catch {
    return false;
  }
  return !isHostBypassedByNoProxy(host);
}

async function assertAllowedPublicUrl(rawUrl, allowedHostsSet, { checkDns = false } = {}) {
  let u;
  try {
    u = new URL(rawUrl);
  } catch {
    throw new Error(`Invalid URL: ${rawUrl}`);
  }
  if (u.protocol !== 'https:') {
    throw new Error(`Only https:// public endpoints are permitted, got ${u.protocol}`);
  }
  if (u.username || u.password) {
    throw new Error('URLs with embedded credentials (user:pass@host) are forbidden');
  }
  if (u.port && u.port !== '443') {
    throw new Error(`Non-standard HTTPS port blocked: ${u.port}`);
  }
  const host = u.hostname.toLowerCase();
  if (isPrivateOrReservedIp(host)) {
    throw new Error(`Private/reserved host blocked: ${host}`);
  }
  if (!allowedHostsSet.has(host)) {
    const err = new Error(`Domain ${host} is outside authorized source providers`);
    err.code = 'UNAUTHORIZED_DOMAIN';
    err.domain = host;
    throw err;
  }
  if (checkDns && isIP(host.replace(/^\[|\]$/g, '')) === 0) {
    const records = await dnsLookup(host, { all: true });
    if (!records.length) throw new Error(`DNS resolution failed for ${host}`);
    const allowFakeIp = DEFAULT_PROVIDER_HOST_SET.has(host) && hasActiveEnvHttpsProxy(host);
    for (const rec of records) {
      if (isPrivateOrReservedIp(rec.address)) {
        if (allowFakeIp && isRfc2544ProxyFakeIp(rec.address)) continue;
        throw new Error(`DNS resolved ${host} to private/reserved IP ${rec.address}`);
      }
    }
  }
  return u;
}

function validateSafeSubpath(rawPath, label) {
  const s = String(rawPath || '').replace(/^\/+/, '');
  if (!s) return [];
  const decoded = multiDecodeUri(s);
  for (const cand of [s, decoded]) {
    if (/[?#\\\0%]/.test(cand)) {
      throw new Error(`Unsafe characters blocked in ${label}: ${JSON.stringify(rawPath)}`);
    }
  }
  const segs = decoded.split('/');
  for (const seg of segs) {
    if (!seg || seg === '.' || seg === '..') {
      throw new Error(`Path traversal segment blocked in ${label}: ${JSON.stringify(rawPath)}`);
    }
  }
  return segs;
}

function xmlDecode(str) {
  return String(str || '')
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/\s+/g, ' ')
    .trim();
}

export function parseArxivAtomXml(xmlText) {
  const entries = [];
  const entryMatches = String(xmlText || '').matchAll(/<entry>([\s\S]*?)<\/entry>/gi);
  for (const m of entryMatches) {
    const block = m[1];
    const idRaw = (block.match(/<id>([\s\S]*?)<\/id>/i) || [])[1] || '';
    const title = xmlDecode((block.match(/<title>([\s\S]*?)<\/title>/i) || [])[1] || '');
    const summary = xmlDecode((block.match(/<summary>([\s\S]*?)<\/summary>/i) || [])[1] || '');
    const published = xmlDecode((block.match(/<published>([\s\S]*?)<\/published>/i) || [])[1] || '');
    const updated = xmlDecode((block.match(/<updated>([\s\S]*?)<\/updated>/i) || [])[1] || '');
    const authors = Array.from(block.matchAll(/<author>\s*<name>([\s\S]*?)<\/name>\s*<\/author>/gi)).map(a => xmlDecode(a[1]));
    const arxivId = idRaw.trim().replace(/^https?:\/\/arxiv\.org\/abs\//i, '');
    if (!arxivId) continue;
    entries.push({
      ref: `arxiv:${arxivId}`,
      provider: 'arxiv',
      kind: 'paper',
      arxiv_id: arxivId,
      title,
      authors: authors.slice(0, 10),
      published,
      updated,
      summary: summary.slice(0, 600),
      abs_url: `https://arxiv.org/abs/${arxivId}`,
      html_url: `https://arxiv.org/html/${arxivId}`,
      pdf_url: `https://arxiv.org/pdf/${arxivId}`,
    });
  }
  return entries;
}

function extractOutboundLinks(text) {
  const rawUrls = Array.from(String(text || '').matchAll(/https:\/\/[^\s"'<>)\]]+/gi)).map(m => m[0].replace(/[.,;]+$/, ''));
  const githubRepos = new Set();
  const hfDatasets = new Set();
  const projectPages = new Set();
  for (const u of rawUrls) {
    const gh = u.match(/^https:\/\/github\.com\/([A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+)/i);
    if (gh) githubRepos.add(`github:${gh[1].replace(/\.git$/i, '')}`);
    const hf = u.match(/^https:\/\/huggingface\.co\/datasets\/([A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+)/i);
    if (hf) hfDatasets.add(`hf:${hf[1]}`);
    if (/\.github\.io\//i.test(u)) projectPages.add(u);
  }
  return {
    github_refs: Array.from(githubRepos).slice(0, 12),
    huggingface_refs: Array.from(hfDatasets).slice(0, 12),
    project_pages: Array.from(projectPages).slice(0, 12),
  };
}

function stripHtmlToPlainText(html) {
  return String(html || '')
    .replace(/<script[\s\S]*?<\/script>/gi, ' ')
    .replace(/<style[\s\S]*?<\/style>/gi, ' ')
    .replace(/<\/(?:p|div|h1|h2|h3|h4|li|tr|section)>/gi, '\n')
    .replace(/<[^>]+>/g, ' ')
    .replace(/[ \t]+/g, ' ')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

export function createSourceClient({
  enabled = false,
  allowedProviders = ['arxiv', 'github', 'huggingface'],
  extraAllowedHosts = [],
  customProviders = {},
  maxRequests = 12,
  maxBytes = 4 * 1024 * 1024,
  cacheDir,
  stageDir,
  ledgerPath,
  pendingApprovalsPath,
  forbiddenTokens = [],
  fetchFn = globalThis.fetch,
  timeoutMs = 20000,
  initialUsedRequests = 0,
  initialUsedBytes = 0,
  restoreStagedIndex = false,
} = {}) {
  const providersSet = new Set((allowedProviders || []).map(p => String(p).toLowerCase()));
  const allowedHosts = new Set((extraAllowedHosts || []).map(h => String(h).toLowerCase()));
  for (const p of providersSet) {
    for (const h of DEFAULT_ALLOWED_HOSTS[p] || []) allowedHosts.add(h);
  }
  const useLiveDnsCheck = fetchFn === globalThis.fetch;
  let usedRequests = Math.max(0, Number(initialUsedRequests || 0));
  let usedBytes = Math.max(0, Number(initialUsedBytes || 0));
  const stagedIndex = [];
  const pendingApprovals = [];

  if (cacheDir) mkdirSync(cacheDir, { recursive: true });
  if (stageDir) mkdirSync(stageDir, { recursive: true });
  if (ledgerPath) mkdirSync(dirname(ledgerPath), { recursive: true });
  if (pendingApprovalsPath) mkdirSync(dirname(pendingApprovalsPath), { recursive: true });
  if (restoreStagedIndex && stageDir) {
    const idxFile = join(stageDir, 'sources', 'SOURCE_INDEX.json');
    if (existsSync(idxFile)) {
      try {
        const parsedIdx = JSON.parse(readFileSync(idxFile, 'utf8'));
        if (Array.isArray(parsedIdx?.items)) {
          for (const it of parsedIdx.items) {
            if (it && typeof it === 'object') stagedIndex.push(it);
          }
        }
      } catch {
        // ignore corrupt index
      }
    }
  }

  function recordLedger(entry) {
    if (!ledgerPath) return;
    appendFileSync(ledgerPath, JSON.stringify({ timestamp_s: Date.now() / 1000, ...entry }) + '\n', 'utf8');
  }

  function recordPendingApproval(entry) {
    const rec = { timestamp_s: Date.now() / 1000, ...entry };
    pendingApprovals.push(rec);
    if (pendingApprovalsPath) {
      writeFileSync(pendingApprovalsPath, JSON.stringify({ pending: pendingApprovals }, null, 2) + '\n', 'utf8');
    }
    return rec;
  }

  function remainingQuota() {
    return {
      requests_used: usedRequests,
      requests_remaining: Math.max(0, maxRequests - usedRequests),
      bytes_used: usedBytes,
      bytes_remaining: Math.max(0, maxBytes - usedBytes),
    };
  }

  async function guardedFetch(rawUrl, { method = 'GET', headers = {}, maxRespBytes = null } = {}) {
    let curUrl = rawUrl;
    for (let hop = 0; hop <= 3; hop += 1) {
      await assertAllowedPublicUrl(curUrl, allowedHosts, { checkDns: useLiveDnsCheck });
      if (maxBytes <= 0 || usedBytes >= maxBytes) {
        const err = new Error(`Source byte budget exhausted before fetch (${usedBytes}/${maxBytes})`);
        err.code = 'BYTE_BUDGET_EXCEEDED';
        err.remaining_bytes = Math.max(0, maxBytes - usedBytes);
        throw err;
      }
      if (usedRequests >= maxRequests) {
        const err = new Error(`Source request budget exhausted (${usedRequests}/${maxRequests})`);
        err.code = 'REQUEST_BUDGET_EXCEEDED';
        throw err;
      }
      usedRequests += 1;

      const ac = new AbortController();
      const timer = setTimeout(() => ac.abort(), timeoutMs);
      try {
        const resp = await fetchFn(curUrl, {
          method,
          headers: { 'User-Agent': 'spline-rpc-clean-research-lab/1.0', ...headers },
          redirect: 'manual',
          signal: ac.signal,
        });
        if (resp.status >= 300 && resp.status < 400) {
          const loc = resp.headers?.get?.('location');
          if (!loc) throw new Error(`Redirect without Location header from ${curUrl}`);
          curUrl = new URL(loc, curUrl).toString();
          continue;
        }
        if (!resp.ok) {
          const err = new Error(`HTTP ${resp.status} fetching ${curUrl}`);
          err.status = resp.status;
          throw err;
        }
        const clHeader = resp.headers?.get?.('content-length');
        const declaredLen = clHeader !== null && clHeader !== undefined ? Number(clHeader) : null;
        const cap = maxRespBytes !== null ? Math.min(maxRespBytes, maxBytes - usedBytes) : (maxBytes - usedBytes);
        if (declaredLen !== null && Number.isFinite(declaredLen) && declaredLen > cap) {
          const err = new Error(`Response content-length (${declaredLen} B) exceeds remaining byte budget (${cap} B)`);
          err.code = 'BYTE_BUDGET_EXCEEDED';
          err.declared_bytes = declaredLen;
          err.remaining_bytes = cap;
          throw err;
        }
        if (method === 'HEAD') {
          return { status: resp.status, url: curUrl, contentLength: declaredLen, buf: Buffer.alloc(0), headers: resp.headers };
        }
        let buf;
        if (resp.body && typeof resp.body.getReader === 'function') {
          const reader = resp.body.getReader();
          const chunks = [];
          let totalLen = 0;
          while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            const cLen = value.byteLength;
            totalLen += cLen;
            usedBytes += cLen; // Always charge transferred bytes honestly, even if aborted mid-stream (P1-4)!
            if (totalLen > cap) {
              await reader.cancel().catch(() => {});
              const err = new Error(`Streaming payload (${totalLen} B) exceeded remaining byte budget (${cap} B)`);
              err.code = 'BYTE_BUDGET_EXCEEDED';
              err.declared_bytes = totalLen;
              err.remaining_bytes = Math.max(0, maxBytes - usedBytes);
              throw err;
            }
            chunks.push(Buffer.from(value));
          }
          buf = Buffer.concat(chunks, totalLen);
        } else {
          const arrBuf = await resp.arrayBuffer();
          buf = Buffer.from(arrBuf);
          usedBytes += buf.length;
          if (buf.length > cap) {
            const err = new Error(`Downloaded payload (${buf.length} B) exceeds remaining byte budget (${cap} B)`);
            err.code = 'BYTE_BUDGET_EXCEEDED';
            err.declared_bytes = buf.length;
            err.remaining_bytes = Math.max(0, maxBytes - usedBytes);
            throw err;
          }
        }
        return { status: resp.status, url: curUrl, contentLength: buf.length, buf, headers: resp.headers };
      } finally {
        clearTimeout(timer);
      }
    }
    throw new Error(`Too many redirects fetching ${rawUrl}`);
  }

  function stageTextFile(subdir, filename, text, meta) {
    if (!stageDir) return null;
    const rel = `sources/${safeFsName(subdir)}/${safeFsName(filename)}`;
    const full = resolve(stageDir, rel);
    mkdirSync(dirname(full), { recursive: true });
    writeFileSync(full, String(text), 'utf8');
    const rec = {
      history_rel_path: `history/${rel}`,
      stage_rel_path: rel,
      bytes: Buffer.byteLength(String(text), 'utf8'),
      sha256: sha256Text(text),
      ...meta,
    };
    stagedIndex.push(rec);
    writeFileSync(join(stageDir, 'sources', 'SOURCE_INDEX.json'), JSON.stringify({ items: stagedIndex }, null, 2) + '\n', 'utf8');
    return rec;
  }

  function resolveProvider(kind, ref) {
    const r = String(ref || '').trim();
    if (r.startsWith('arxiv:') || /^https?:\/\/arxiv\.org\//i.test(r)) return 'arxiv';
    if (r.startsWith('github:') || /^https?:\/\/github\.com\//i.test(r)) return 'github';
    if (r.startsWith('hf:') || /^https?:\/\/huggingface\.co\//i.test(r)) return 'huggingface';
    for (const cname of Object.keys(customProviders || {})) {
      if (r.startsWith(`${cname}:`)) return cname;
    }
    const k = String(kind || '').toLowerCase();
    if (k === 'paper') return 'arxiv';
    if (k === 'repo' || k === 'code') return 'github';
    if (k === 'dataset' || k === 'data') return 'huggingface';
    return k;
  }

  async function executeSingle(req) {
    if (!enabled) {
      return { ok: false, error: 'External source acquisition is disabled for this session.', quota: remainingQuota() };
    }
    const op = String(req?.op || '').toLowerCase();
    if (!['search', 'read', 'sample'].includes(op)) {
      return { ok: false, error: `Unsupported source op ${JSON.stringify(req?.op)}; expected search, read, or sample.`, quota: remainingQuota() };
    }
    const refresh = Boolean(req?.refresh);
    const cacheKey = sha256Text(JSON.stringify({ op, kind: req.kind || null, provider: req.provider || null, query: req.query || null, ref: req.ref || null, selection: req.selection || null }));
    const cacheFile = cacheDir ? join(cacheDir, `${cacheKey}.json`) : null;
    if (!refresh && cacheFile && existsSync(cacheFile)) {
      const cached = JSON.parse(readFileSync(cacheFile, 'utf8'));
      recordLedger({ op, cached: true, cache_key: cacheKey, ref: req.ref || null, query: req.query || null });
      return { ...cached, cached: true, quota: remainingQuota() };
    }

    if (usedRequests >= maxRequests) {
      recordPendingApproval({ reason: 'request_quota_exhausted', request: req });
      return { ok: false, error: `Source request budget exhausted (${usedRequests}/${maxRequests}).`, quota: remainingQuota() };
    }

    // Recursive outbound privacy check over raw + URL-decoded strings (immune to JSON escape / case bypass!)
    try {
      sanitizeOutboundPayload({ query: req.query, ref: req.ref, selection: req.selection, provider: req.provider }, forbiddenTokens);
    } catch (err) {
      recordLedger({ op, blocked: true, reason: err.message });
      return { ok: false, error: err.message, blocked: true, quota: remainingQuota() };
    }

    const provider = String(req.provider || resolveProvider(req.kind, req.ref) || '').toLowerCase();
    if (!provider || (!providersSet.has(provider) && !customProviders[provider])) {
      const pending = recordPendingApproval({ reason: 'unauthorized_provider_or_domain', provider, ref: req.ref || null, kind: req.kind || null });
      recordLedger({ op, blocked: true, reason: 'unauthorized_provider', provider, ref: req.ref || null });
      return {
        ok: false,
        error: `Provider/domain '${provider || req.ref}' is not authorized in this session (allowed: ${Array.from(providersSet).join(', ')}). Recorded in pending approvals; continue other work.`,
        pending_approval: pending,
        quota: remainingQuota(),
      };
    }

    if (typeof customProviders[provider] === 'function') {
      usedRequests += 1;
      const customOut = await customProviders[provider](req, { guardedFetch, stageTextFile, remainingQuota, consumeBytes: b => { usedBytes += b; } });
      if (customOut?.ok && cacheFile) writeFileSync(cacheFile, JSON.stringify(customOut, null, 2) + '\n', 'utf8');
      recordLedger({ op, provider, cached: false, ok: Boolean(customOut?.ok), ref: req.ref || null, query: req.query || null });
      return { ...customOut, cached: false, quota: remainingQuota() };
    }

    try {
      let result;
      if (provider === 'arxiv') {
        result = await handleArxiv(op, req);
      } else if (provider === 'github') {
        result = await handleGithub(op, req);
      } else if (provider === 'huggingface') {
        result = await handleHuggingFace(op, req);
      } else {
        throw new Error(`No handler for provider ${provider}`);
      }
      if (result.ok && cacheFile) {
        writeFileSync(cacheFile, JSON.stringify(result, null, 2) + '\n', 'utf8');
      }
      recordLedger({ op, provider, cached: false, ok: Boolean(result.ok), ref: req.ref || null, query: req.query || null, staged: result.staged || null });
      return { ...result, cached: false, quota: remainingQuota() };
    } catch (err) {
      if (err?.code === 'UNAUTHORIZED_DOMAIN' || err?.code === 'BYTE_BUDGET_EXCEEDED' || err?.code === 'REQUEST_BUDGET_EXCEEDED') {
        recordPendingApproval({ reason: err.code, message: err.message, request: req });
      }
      recordLedger({ op, provider, cached: false, ok: false, error: err.message, ref: req.ref || null, query: req.query || null });
      return {
        ok: false,
        error: err.message,
        error_code: err?.code || 'SOURCE_ERROR',
        declared_bytes: err?.declared_bytes ?? null,
        quota: remainingQuota(),
      };
    }
  }

  async function handleArxiv(op, req) {
    if (op === 'search') {
      const q = String(req.query || '').trim();
      if (!q) return { ok: false, error: 'arxiv search requires non-empty query' };
      const limit = Math.max(1, Math.min(10, Number(req.limit ?? 5)));
      const start = Math.max(0, Number(req.start ?? 0));
      const url = `https://export.arxiv.org/api/query?search_query=all:${encodeURIComponent(q)}&start=${start}&max_results=${limit}`;
      const resp = await guardedFetch(url);
      const items = parseArxivAtomXml(resp.buf.toString('utf8'));
      return { ok: true, provider: 'arxiv', op: 'search', query: q, count: items.length, next_start: start + items.length, items };
    }
    if (op === 'read') {
      const rawId = multiDecodeUri(String(req.ref || '').replace(/^arxiv:/i, '').replace(/^https?:\/\/arxiv\.org\/(?:abs|html|pdf)\//i, '').trim());
      if (!ARXIV_ID_RE.test(rawId)) {
        return { ok: false, error: `Invalid arXiv ID format: ${JSON.stringify(req.ref)}` };
      }
      let text = '';
      let sourceUrl = `https://arxiv.org/html/${rawId}`;
      let format = 'html';
      try {
        const resp = await guardedFetch(sourceUrl);
        text = stripHtmlToPlainText(resp.buf.toString('utf8'));
      } catch (err) {
        // Only fall back to Atom metadata on genuine HTTP 404 (never swallow security/budget errors!)
        if (err?.status !== 404) throw err;
        sourceUrl = `https://export.arxiv.org/api/query?id_list=${encodeURIComponent(rawId)}`;
        const resp = await guardedFetch(sourceUrl);
        const parsed = parseArxivAtomXml(resp.buf.toString('utf8'));
        text = parsed.length ? JSON.stringify(parsed[0], null, 2) : resp.buf.toString('utf8');
        format = 'atom_metadata';
      }
      const links = extractOutboundLinks(text);
      const staged = stageTextFile(`arxiv_${rawId}`, `${format}.txt`, text, { provider: 'arxiv', ref: `arxiv:${rawId}`, source_url: sourceUrl, format });
      const sel = req.selection || {};
      const lines = text.split('\n');
      const [l0, l1] = Array.isArray(sel.lines) ? [Math.max(1, Number(sel.lines[0] || 1)), Math.max(1, Number(sel.lines[1] || 120))] : [1, 120];
      const excerpt = lines.slice(l0 - 1, l1).join('\n').slice(0, 6000);
      return {
        ok: true,
        provider: 'arxiv',
        op: 'read',
        ref: `arxiv:${rawId}`,
        format,
        total_lines: lines.length,
        lines_shown: [l0, Math.min(l1, lines.length)],
        excerpt,
        outbound_links: links,
        staged,
      };
    }
    return { ok: false, error: 'arxiv supports op=search or op=read (use huggingface for dataset sampling)' };
  }

  async function handleGithub(op, req) {
    const ghHeaders = { Accept: 'application/vnd.github+json' };
    if (op === 'search') {
      const q = String(req.query || '').trim();
      if (!q) return { ok: false, error: 'github search requires non-empty query' };
      const limit = Math.max(1, Math.min(10, Number(req.limit ?? 5)));
      const url = `https://api.github.com/search/repositories?q=${encodeURIComponent(q)}&per_page=${limit}`;
      const resp = await guardedFetch(url, { headers: ghHeaders });
      const data = JSON.parse(resp.buf.toString('utf8'));
      const items = (data.items || []).map(it => ({
        ref: `github:${it.full_name}`,
        provider: 'github',
        kind: 'repo',
        full_name: it.full_name,
        description: String(it.description || '').slice(0, 300),
        default_branch: it.default_branch,
        license: it.license?.spdx_id || null,
        html_url: it.html_url,
      }));
      return { ok: true, provider: 'github', op: 'search', query: q, count: items.length, items };
    }
    if (op === 'read') {
      const rawRef = String(req.ref || '').replace(/^github:/i, '').replace(/^https?:\/\/github\.com\//i, '').trim();
      const [repoPart, explicitCommit] = rawRef.split('@');
      const repoSegs = validateSafeSubpath(repoPart, 'github ref');
      if (repoSegs.length < 2 || !SAFE_SEGMENT_RE.test(repoSegs[0]) || !SAFE_SEGMENT_RE.test(repoSegs[1])) {
        return { ok: false, error: `Invalid GitHub owner/repo reference: ${JSON.stringify(req.ref)}` };
      }
      if (explicitCommit && (!SAFE_COMMIT_RE.test(explicitCommit) || explicitCommit.includes('..'))) {
        return { ok: false, error: `Invalid GitHub commit reference: ${JSON.stringify(explicitCommit)}` };
      }
      const owner = repoSegs[0];
      const repo = repoSegs[1];
      const fullName = `${owner}/${repo}`;
      const sel = req.selection || {};
      const rawFilePath = sel.path !== undefined ? String(sel.path || '') : repoSegs.slice(2).join('/');
      const fileSegs = validateSafeSubpath(rawFilePath, 'github selection.path');
      const filePath = fileSegs.join('/');

      const metaUrl = explicitCommit
        ? `https://api.github.com/repos/${encodeURIComponent(owner)}/${encodeURIComponent(repo)}/commits/${encodeURIComponent(explicitCommit)}`
        : `https://api.github.com/repos/${encodeURIComponent(owner)}/${encodeURIComponent(repo)}`;
      const metaResp = await guardedFetch(metaUrl, { headers: ghHeaders });
      const metaDoc = JSON.parse(metaResp.buf.toString('utf8'));
      const commitRef = explicitCommit ? (metaDoc.sha || explicitCommit) : (metaDoc.default_branch || 'main');
      const licenseId = metaDoc.license?.spdx_id || null;

      if (!filePath || sel.tree) {
        const treeUrl = `https://api.github.com/repos/${encodeURIComponent(owner)}/${encodeURIComponent(repo)}/git/trees/${encodeURIComponent(commitRef)}?recursive=1`;
        const treeResp = await guardedFetch(treeUrl, { headers: ghHeaders });
        const treeDoc = JSON.parse(treeResp.buf.toString('utf8'));
        const paths = (treeDoc.tree || []).filter(n => n.type === 'blob').map(n => n.path);
        const queryPat = String(sel.grep || '').toLowerCase();
        const filtered = queryPat ? paths.filter(p => p.toLowerCase().includes(queryPat)) : paths;
        const staged = stageTextFile(`gh_${fullName}`, 'tree.txt', filtered.join('\n'), { provider: 'github', repo: fullName, commit: treeDoc.sha || commitRef, license: licenseId });
        return {
          ok: true,
          provider: 'github',
          op: 'read',
          ref: `github:${fullName}@${treeDoc.sha || commitRef}`,
          commit: treeDoc.sha || commitRef,
          license: licenseId,
          file_count: filtered.length,
          paths: filtered.slice(0, 120),
          staged,
        };
      }

      const contentUrl = `https://api.github.com/repos/${encodeURIComponent(owner)}/${encodeURIComponent(repo)}/contents/${fileSegs.map(encodeURIComponent).join('/')}?ref=${encodeURIComponent(commitRef)}`;
      const cResp = await guardedFetch(contentUrl, { headers: ghHeaders });
      const cDoc = JSON.parse(cResp.buf.toString('utf8'));
      if (Array.isArray(cDoc)) {
        return { ok: true, provider: 'github', op: 'read', ref: `github:${fullName}@${commitRef}`, path: filePath, entries: cDoc.map(e => ({ name: e.name, path: e.path, type: e.type, size: e.size })) };
      }
      const rawText = cDoc.encoding === 'base64' ? Buffer.from(String(cDoc.content || ''), 'base64').toString('utf8') : String(cDoc.content || '');
      const lines = rawText.split('\n');
      const [l0, l1] = Array.isArray(sel.lines) ? [Math.max(1, Number(sel.lines[0] || 1)), Math.max(1, Number(sel.lines[1] || 120))] : [1, Math.min(120, lines.length)];
      const excerpt = lines.slice(l0 - 1, l1).map((ln, idx) => `${l0 + idx}: ${ln}`).join('\n').slice(0, 6000);
      const staged = stageTextFile(`gh_${fullName}`, filePath, rawText, { provider: 'github', repo: fullName, commit: commitRef, path: filePath, blob_sha: cDoc.sha, license: licenseId });
      return {
        ok: true,
        provider: 'github',
        op: 'read',
        ref: `github:${fullName}@${commitRef}`,
        commit: commitRef,
        path: filePath,
        blob_sha: cDoc.sha || null,
        license: licenseId,
        total_lines: lines.length,
        lines_shown: [l0, Math.min(l1, lines.length)],
        excerpt,
        staged,
      };
    }
    return { ok: false, error: 'github supports op=search or op=read' };
  }

  async function handleHuggingFace(op, req) {
    if (op === 'search') {
      const q = String(req.query || '').trim();
      if (!q) return { ok: false, error: 'huggingface search requires non-empty query' };
      const limit = Math.max(1, Math.min(10, Number(req.limit ?? 5)));
      const url = `https://huggingface.co/api/datasets?search=${encodeURIComponent(q)}&limit=${limit}`;
      const resp = await guardedFetch(url);
      const rows = JSON.parse(resp.buf.toString('utf8'));
      const items = (Array.isArray(rows) ? rows : []).map(it => ({
        ref: `hf:${it.id}`,
        provider: 'huggingface',
        kind: 'dataset',
        dataset_id: it.id,
        revision: it.sha || 'main',
        license: it.cardData?.license || null,
        tags: Array.isArray(it.tags) ? it.tags.slice(0, 10) : [],
      }));
      return { ok: true, provider: 'huggingface', op: 'search', query: q, count: items.length, items };
    }

    const rawRef = String(req.ref || '').replace(/^hf:/i, '').replace(/^https?:\/\/huggingface\.co\/datasets\//i, '').trim();
    const [dsPart, explicitRev] = rawRef.split('@');
    const dsSegs = validateSafeSubpath(dsPart, 'huggingface ref');
    if (dsSegs.length < 1 || dsSegs.length > 2 || !dsSegs.every(s => SAFE_SEGMENT_RE.test(s))) {
      return { ok: false, error: `Invalid Hugging Face dataset reference: ${JSON.stringify(req.ref)}` };
    }
    if (explicitRev && (!SAFE_COMMIT_RE.test(explicitRev) || explicitRev.includes('..'))) {
      return { ok: false, error: `Invalid Hugging Face revision: ${JSON.stringify(explicitRev)}` };
    }
    const dsId = dsSegs.join('/');
    const dsEnc = dsSegs.map(encodeURIComponent).join('/');

    if (op === 'read') {
      const infoUrl = `https://huggingface.co/api/datasets/${dsEnc}`;
      const infoResp = await guardedFetch(infoUrl);
      const info = JSON.parse(infoResp.buf.toString('utf8'));
      const rev = explicitRev || info.sha || 'main';
      const license = info.cardData?.license || null;
      const sel = req.selection || {};
      const subSegs = validateSafeSubpath(sel.path || '', 'huggingface selection.path');
      const subPath = subSegs.join('/');

      if (subPath && !sel.tree) {
        const fUrl = `https://huggingface.co/datasets/${dsEnc}/resolve/${encodeURIComponent(rev)}/${subSegs.map(encodeURIComponent).join('/')}`;
        const fResp = await guardedFetch(fUrl);
        const text = fResp.buf.toString('utf8');
        const staged = stageTextFile(`hf_${dsId}`, subPath, text, { provider: 'huggingface', dataset_id: dsId, revision: rev, path: subPath, license });
        return {
          ok: true,
          provider: 'huggingface',
          op: 'read',
          ref: `hf:${dsId}@${rev}`,
          revision: rev,
          license,
          path: subPath,
          excerpt: text.slice(0, 6000),
          staged,
        };
      }

      const treeUrl = `https://huggingface.co/api/datasets/${dsEnc}/tree/${encodeURIComponent(rev)}${subSegs.length ? `/${subSegs.map(encodeURIComponent).join('/')}` : ''}`;
      const treeResp = await guardedFetch(treeUrl);
      const entries = JSON.parse(treeResp.buf.toString('utf8'));
      const files = (Array.isArray(entries) ? entries : []).map(e => ({
        path: e.path,
        type: e.type,
        size_bytes: e.size ?? e.lfs?.size ?? null,
      }));
      return {
        ok: true,
        provider: 'huggingface',
        op: 'read',
        ref: `hf:${dsId}@${rev}`,
        revision: rev,
        license,
        files: files.slice(0, 120),
      };
    }

    if (op === 'sample') {
      const sel = req.selection || {};
      const fileSegs = validateSafeSubpath(sel.file || '', 'huggingface selection.file');
      if (!fileSegs.length) return { ok: false, error: 'huggingface sample requires selection.file' };
      const filePath = fileSegs.join('/');
      const rev = explicitRev || 'main';
      const fUrl = `https://huggingface.co/datasets/${dsEnc}/resolve/${encodeURIComponent(rev)}/${fileSegs.map(encodeURIComponent).join('/')}`;

      const head = await guardedFetch(fUrl, { method: 'HEAD' });
      const remBytes = Math.max(0, maxBytes - usedBytes);
      if (head.contentLength !== null && head.contentLength > remBytes) {
        const pending = recordPendingApproval({ reason: 'sample_exceeds_byte_budget', file: filePath, bytes: head.contentLength, remaining_bytes: remBytes });
        return {
          ok: false,
          error: `Requested file ${filePath} is ${head.contentLength} bytes, exceeding remaining byte budget (${remBytes} B). Choose a smaller file or request quota increase.`,
          error_code: 'BYTE_BUDGET_EXCEEDED',
          declared_bytes: head.contentLength,
          pending_approval: pending,
        };
      }

      const fResp = await guardedFetch(fUrl);
      const rawBuf = fResp.buf;
      const rawSha = sha256Buf(rawBuf);
      const lower = filePath.toLowerCase();
      const [r0, r1] = Array.isArray(sel.rows) ? [Math.max(0, Number(sel.rows[0] || 0)), Math.max(0, Number(sel.rows[1] || 50))] : [0, 50];
      const cols = Array.isArray(sel.columns) ? sel.columns.map(String) : null;

      let previewText = '';
      if (lower.endsWith('.json') || lower.endsWith('.jsonl') || lower.endsWith('.csv') || lower.endsWith('.txt') || lower.endsWith('.md')) {
        const txt = rawBuf.toString('utf8');
        if (lower.endsWith('.jsonl')) {
          const sliceRows = txt.split('\n').filter(Boolean).slice(r0, r1).map(ln => {
            try {
              const obj = JSON.parse(ln);
              if (cols && obj && typeof obj === 'object') {
                return Object.fromEntries(cols.filter(c => c in obj).map(c => [c, obj[c]]));
              }
              return obj;
            } catch {
              return ln;
            }
          });
          previewText = JSON.stringify(sliceRows, null, 2);
        } else if (lower.endsWith('.csv')) {
          const allLines = txt.split('\n').filter(Boolean);
          const header = allLines[0] || '';
          const body = allLines.slice(1 + r0, 1 + r1);
          previewText = [header, ...body].join('\n');
        } else {
          previewText = txt;
        }
        const staged = stageTextFile(`hf_${dsId}`, filePath, previewText, {
          provider: 'huggingface',
          dataset_id: dsId,
          revision: rev,
          file: filePath,
          downloaded_bytes: rawBuf.length,
          raw_sha256: rawSha,
          rows: [r0, r1],
          columns: cols,
        });
        return {
          ok: true,
          provider: 'huggingface',
          op: 'sample',
          ref: `hf:${dsId}@${rev}`,
          file: filePath,
          downloaded_bytes: rawBuf.length,
          raw_sha256: rawSha,
          excerpt: previewText.slice(0, 6000),
          staged,
        };
      }

      if (stageDir) {
        const rel = `sources/${safeFsName(`hf_${dsId}`)}/${safeFsName(filePath)}`;
        const full = resolve(stageDir, rel);
        mkdirSync(dirname(full), { recursive: true });
        writeFileSync(full, rawBuf);
        const rec = {
          history_rel_path: `history/${rel}`,
          stage_rel_path: rel,
          provider: 'huggingface',
          dataset_id: dsId,
          revision: rev,
          file: filePath,
          bytes: rawBuf.length,
          sha256: rawSha,
        };
        stagedIndex.push(rec);
        writeFileSync(join(stageDir, 'sources', 'SOURCE_INDEX.json'), JSON.stringify({ items: stagedIndex }, null, 2) + '\n', 'utf8');
        return {
          ok: true,
          provider: 'huggingface',
          op: 'sample',
          ref: `hf:${dsId}@${rev}`,
          file: filePath,
          downloaded_bytes: rawBuf.length,
          raw_sha256: rawSha,
          staged: rec,
        };
      }
      return { ok: true, provider: 'huggingface', op: 'sample', ref: `hf:${dsId}@${rev}`, file: filePath, downloaded_bytes: rawBuf.length, raw_sha256: rawSha };
    }
    return { ok: false, error: `huggingface does not support op=${op}` };
  }

  async function handleAction(action) {
    if (String(action?.op || '').toLowerCase() === 'batch') {
      const subReqs = Array.isArray(action.requests) ? action.requests.slice(0, 5) : [];
      if (!subReqs.length) {
        return { ok: false, error: 'source batch requires non-empty requests array (max 5)', quota: remainingQuota() };
      }
      const results = [];
      for (const r of subReqs) {
        results.push(await executeSingle(r));
      }
      return { ok: results.some(r => r.ok), op: 'batch', results, quota: remainingQuota() };
    }
    return executeSingle(action);
  }

  return {
    handleAction,
    remainingQuota,
    getStagedIndex: () => [...stagedIndex],
    getPendingApprovals: () => [...pendingApprovals],
  };
}
