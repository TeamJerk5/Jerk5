// Cloudflare Pages Function — catch-all proxy to the current trycloudflare tunnel URL.
// The active tunnel URL is stored in KV (binding: TUNNEL_KV, key: "current_url").
// Local startup script updates that key each time cloudflared spawns a new quick tunnel.

export async function onRequest(context) {
  const { request, env } = context;

  const targetUrlStr = await env.TUNNEL_KV.get("current_url");

  if (!targetUrlStr) {
    return offlineResponse();
  }

  let target;
  try {
    target = new URL(targetUrlStr);
  } catch (e) {
    return new Response(
      "Internal: invalid tunnel URL stored in KV (" + targetUrlStr + ")",
      { status: 500, headers: { "Content-Type": "text/plain; charset=utf-8" } }
    );
  }

  const incoming = new URL(request.url);
  const proxied = new URL(target.toString());
  proxied.pathname = incoming.pathname;
  proxied.search = incoming.search;

  const upgrade = (request.headers.get("Upgrade") || "").toLowerCase();
  if (upgrade === "websocket") {
    return await proxyWebSocket(request, proxied.toString(), targetUrlStr);
  }

  // Plain HTTP — mirror the incoming request and forward.
  const proxiedReq = new Request(proxied.toString(), request);
  proxiedReq.headers.set("Host", proxied.host);

  try {
    const upstream = await fetch(proxiedReq);
    // Streamlit relies on Set-Cookie + cache-control as upstream sends them.
    // We pass the response through unchanged so cookies & streaming both work.
    return upstream;
  } catch (e) {
    return new Response(
      "Tunnel unreachable.\nStored URL: " + targetUrlStr + "\nError: " + e.message,
      { status: 502, headers: { "Content-Type": "text/plain; charset=utf-8" } }
    );
  }
}

// WebSocket proxy.
// `fetch(req)` against an Upgrade request makes Cloudflare hand back a Response
// whose `webSocket` field is the upstream-side socket. To actually proxy
// messages between browser and origin we have to:
//   1. accept() the upstream socket
//   2. create a WebSocketPair, accept() the server side, return the client side
//      to the browser in a 101 response
//   3. bridge `message` / `close` / `error` events in both directions.
// Returning the upstream Response unchanged completes the HTTP-level handshake
// but never wires the message streams, so the browser sees the socket open and
// then silently fail to receive anything.
//
// Header hygiene: forwarding the incoming Request unchanged to trycloudflare
// triggered a 403 on the upgrade (the browser's Origin / Cloudflare-injected
// CF-* headers seem to trip the trycloudflare zone WAF). We rebuild a clean
// Request that carries only the handshake-relevant headers + Cookie, with a
// neutral User-Agent.
async function proxyWebSocket(originalReq, proxiedUrl, targetUrlStr) {
  // Forward all browser headers EXCEPT Origin/Referer (trycloudflare WAF
  // 403s on these) and Cloudflare-internal headers (cf-*, x-forwarded-*,
  // x-real-ip — re-injected by the upstream edge anyway). Host is not
  // copied; fetch() derives it from the target URL.
  const wsHeaders = new Headers();
  const skipExact = new Set([
    "host", "origin", "referer", "referrer",
    "x-forwarded-for", "x-forwarded-proto", "x-forwarded-host",
    "x-real-ip", "true-client-ip",
  ]);
  for (const [name, value] of originalReq.headers) {
    const lower = name.toLowerCase();
    if (skipExact.has(lower)) continue;
    if (lower.startsWith("cf-")) continue;
    if (lower.startsWith("sec-fetch-")) continue;   // browser fetch-metadata, not WS
    if (lower.startsWith("sec-ch-")) continue;      // client hints
    wsHeaders.set(name, value);
  }

  const proxiedReq = new Request(proxiedUrl, {
    method: "GET",
    headers: wsHeaders,
  });

  let upstreamResp;
  try {
    upstreamResp = await fetch(proxiedReq);
  } catch (e) {
    return new Response("Tunnel unreachable (WS): " + e.message, { status: 502 });
  }
  const upstreamWs = upstreamResp.webSocket;
  if (!upstreamWs) {
    return new Response(
      "Upstream did not negotiate a WebSocket (status=" + upstreamResp.status +
      ", target=" + targetUrlStr + ")",
      { status: 502 }
    );
  }
  upstreamWs.accept();

  const pair = new WebSocketPair();
  const clientWs = pair[0];
  const serverWs = pair[1];
  serverWs.accept();

  // browser → origin
  serverWs.addEventListener("message", (ev) => {
    try { upstreamWs.send(ev.data); } catch (_) {}
  });
  // origin → browser
  upstreamWs.addEventListener("message", (ev) => {
    try { serverWs.send(ev.data); } catch (_) {}
  });

  const closeOther = (target) => (ev) => {
    try { target.close(ev.code, ev.reason); } catch (_) {}
  };
  serverWs.addEventListener("close", closeOther(upstreamWs));
  upstreamWs.addEventListener("close", closeOther(serverWs));
  serverWs.addEventListener("error", () => { try { upstreamWs.close(); } catch (_) {} });
  upstreamWs.addEventListener("error", () => { try { serverWs.close(); } catch (_) {} });

  // 업스트림이 협상한 subprotocol("streamlit")을 브라우저에 그대로 돌려줘야
  // Streamlit 클라이언트가 세션을 시작한다. 이게 빠지면 WS는 열리지만 세션이
  // 시작되지 않아 흰 화면이 된다. upstreamResp(101) 헤더의 협상값을 우선 쓰고,
  // 없으면 브라우저가 요청한 값으로 폴백한다.
  const negotiatedProto =
    upstreamResp.headers.get("Sec-WebSocket-Protocol") ||
    originalReq.headers.get("Sec-WebSocket-Protocol");
  const respHeaders = negotiatedProto
    ? { "Sec-WebSocket-Protocol": negotiatedProto }
    : undefined;

  return new Response(null, { status: 101, webSocket: clientWs, headers: respHeaders });
}

function offlineResponse() {
  const html = `<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<title>역도 자동 판정 — 오프라인</title>
<style>
  html,body{margin:0;padding:0;background:#000;color:#fff;font-family:'Pretendard','Segoe UI',sans-serif;font-weight:800;}
  body{min-height:100vh;display:flex;align-items:center;justify-content:center;}
  .box{padding:48px 56px;border:2px solid #fff;text-align:center;max-width:520px;}
  h1{margin:0 0 16px;font-size:28px;letter-spacing:-0.02em;}
  p{margin:6px 0;font-size:14px;font-weight:500;line-height:1.6;color:#ccc;}
  code{font-family:'Consolas',monospace;background:#111;padding:2px 6px;color:#fff;font-weight:600;}
</style>
</head>
<body>
  <div class="box">
    <h1>현재 오프라인</h1>
    <p>역도 자동 판정 시스템에 연결할 수 없습니다.</p>
    <p>관리자가 분석 서버를 켜야 접속됩니다.</p>
  </div>
</body>
</html>`;
  return new Response(html, {
    status: 503,
    headers: {
      "Content-Type": "text/html; charset=utf-8",
      "Cache-Control": "no-store",
    },
  });
}
