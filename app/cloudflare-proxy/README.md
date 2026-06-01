# Cloudflare Pages 고정 URL 프록시

## 고정 URL

**https://weightlifting-referee.pages.dev**

이 URL 은 PC 재부팅과 무관하게 영원히 같음. 사용자에게 알려줘야 할 건 이 한 줄뿐.

## 동작 구조

```
[사용자 브라우저]
    → https://weightlifting-referee.pages.dev (고정)
        → Cloudflare Pages Function (functions/[[path]].js)
            → KV "current_url" 조회
                → https://<random>.trycloudflare.com (PC 켤 때마다 새로 받음)
                    → http://127.0.0.1:8502 (로컬 Streamlit)
```

## 평소 사용 — PC 켠 직후

프로젝트 루트에서:

```powershell
.\start-tunnel.ps1
```

스크립트가 자동으로:
1. Streamlit 8502 띄움 (이미 떠 있으면 패스)
2. cloudflared quick tunnel 시작 → 새 trycloudflare URL 발급
3. 그 URL 을 Cloudflare KV `current_url` 키에 PUT (Cloudflare API 사용)
4. 고정 URL 출력

스크립트가 의존하는 비밀값은 `.env` (gitignored) 에 들어 있고 다음 4개:
- `CLOUDFLARE_API_TOKEN`
- `CLOUDFLARE_ACCOUNT_ID`
- `TUNNEL_KV_NAMESPACE_ID`
- `PAGES_PROJECT_NAME`

## 인프라 (이미 셋업 완료, 다시 안 해도 됨)

| 자원 | 값 |
|---|---|
| Cloudflare Account | `<your-cloudflare-account>` |
| Account ID | `.env` 의 `CLOUDFLARE_ACCOUNT_ID` |
| Pages 프로젝트 | weightlifting-referee |
| KV namespace | TUNNEL_KV (id = `.env` 의 `TUNNEL_KV_NAMESPACE_ID`) |
| API 토큰 | `.env` 의 `CLOUDFLARE_API_TOKEN` (Edit Cloudflare Workers 템플릿) |

## 코드 수정 후 재배포

`cloudflare-proxy/functions/[[path]].js` 의 프록시 로직을 바꿨다면:

```powershell
$env:CLOUDFLARE_API_TOKEN = "<.env 의 토큰>"
$env:CLOUDFLARE_ACCOUNT_ID = "<.env 의 account id>"
cd cloudflare-proxy
wrangler pages deploy . --project-name weightlifting-referee --branch main
```

KV 값은 그대로 유지되므로 재배포 후 별도 작업 필요 없음.

## 문제 진단

```powershell
# Worker 가 살아있는지
Invoke-WebRequest https://weightlifting-referee.pages.dev/_stcore/health

# KV 의 현재 값 확인 (wrangler 설치 + .env 의 토큰을 env 에 export 후)
cd cloudflare-proxy
wrangler kv key get --namespace-id <TUNNEL_KV_NAMESPACE_ID> current_url --remote

# cloudflared 가 살아있는지
Get-Process cloudflared
```

만약 고정 URL 이 503 ("현재 오프라인") 만 띄운다면:
- cloudflared 가 죽었거나 (start-tunnel.ps1 다시 실행)
- KV 의 URL 이 만료된 옛날 URL (start-tunnel.ps1 다시 실행해서 갱신)
