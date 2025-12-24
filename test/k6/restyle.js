import http from 'k6/http';
import { check, sleep } from 'k6';

export const options = { vus: 50, duration: '2m' };

export default function () {
  const baseUrl = __ENV.BASE_URL || 'http://172.17.0.1:8000';
  const res = http.post(`${baseUrl}/api/restyle`, JSON.stringify({
    advocate_id: "7-0",
    board_id: "1",
    posts: [
      { text: "Ever notice a post get tons of engagement and think" }
    ]
  }), { headers: { 'Content-Type': 'application/json', 'X-API-Key': 'your-secure-api-key-here' } });

  check(res, { '200': r => r.status === 200 });
  sleep(Math.random() * 0.6);
}