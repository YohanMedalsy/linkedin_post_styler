import http from 'k6/http';
import { check, sleep } from 'k6';

export const options = { vus: 50, duration: '2m' };

export default function () {
  const baseUrl = __ENV.BASE_URL || 'http://172.17.0.1:8000';
  const res = http.post(`${baseUrl}/api/process-posts`, JSON.stringify({
    advocate_id: "7-0",
    board_id: "1",
    output_posts_limit: 3,
    posts: [
      {
        text: "Just finished reading an amazing book about productivity and time management. The key insight was about focusing on deep work rather than shallow tasks. Highly recommend it to anyone looking to improve their workflow!",
        engagement_score: 15
      },
      {
        text: "Had an interesting conversation with a colleague today about the future of remote work. We discussed how hybrid models are becoming the new standard and what that means for team collaboration.",
        engagement_score: 8
      },
      {
        text: "Working on a new project that's really challenging but exciting. Learning so much about modern web development and the latest frameworks. Sometimes the best growth comes from stepping outside your comfort zone.",
        engagement_score: 12
      },
      {
        text: "Coffee break thoughts: Why do we always underestimate how long tasks will take? The planning fallacy is real, but awareness is the first step to better time management.",
        engagement_score: 5
      },
      {
        text: "Just attended a virtual conference on AI and machine learning. The speakers shared some fascinating insights about how these technologies are reshaping industries. The future is definitely here!",
        engagement_score: 20
      }
    ]
  }), { headers: { 'Content-Type': 'application/json', 'X-API-Key': 'your-secure-api-key-here' } });

  check(res, { 
    'status is 200': r => r.status === 200,
    'response has posts': r => {
      try {
        const data = JSON.parse(r.body);
        return Array.isArray(data) && data.length > 0;
      } catch (e) {
        return false;
      }
    },
    'response time < 5000ms': r => r.timings.duration < 5000
  });

  if (res.status !== 200) {
    console.log(`Failed response: ${res.status} - ${res.body}`);
  } else {
    try {
      const data = JSON.parse(res.body);
      console.log(`Successfully processed ${data.length} posts`);
    } catch (e) {
      console.log(`Response parsing error: ${e.message}`);
    }
  }

  sleep(Math.random() * 0.6);
}

