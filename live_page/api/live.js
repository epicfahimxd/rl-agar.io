// GET: the newest clips, or with ?part=stats the table of all agents. POST (with the secret): replace them.
// Kept in Vercel's runtime cache: it is temporary data, and losing it only means waiting a minute.
import { getCache } from '@vercel/functions';
import { createHash, timingSafeEqual } from 'node:crypto';
import { gunzipSync } from 'node:zlib';

const digest = s => createHash('sha256').update(String(s)).digest();

const key = request => new URL(request.url).searchParams.get('part') === 'stats' ? 'stats' : 'live';

export async function GET(request) {
  const data = await getCache().get(key(request));
  const headers = { 'content-type': 'application/json', 'cache-control': 'public, max-age=0, s-maxage=10' };
  if (!data) return new Response('{"agents":[]}', { headers });
  return new Response(Buffer.from(data, 'base64'), { headers: { ...headers, 'content-encoding': 'gzip' } });
}

export async function POST(request) {
  const secret = process.env.PUSH_SECRET, given = (request.headers.get('authorization') || '').replace('Bearer ', '');
  if (!secret || !timingSafeEqual(digest(secret), digest(given))) return new Response('no', { status: 401 });
  const body = await request.text();   // JSON, compressed with gzip, as base64
  if (body.length > 1_900_000) return new Response('too big', { status: 413 });
  JSON.parse(gunzipSync(Buffer.from(body, 'base64'), { maxOutputLength: 20_000_000 }));
  await getCache().set(key(request), body, { ttl: 86400 });
  return new Response('ok');
}
