import http from 'k6/http';
import { check, sleep } from 'k6';

export const options = { vus: 50, duration: '2m' };

export default function () {
  const baseUrl = __ENV.BASE_URL || 'http://172.17.0.1:8000';
  const res = http.post(`${baseUrl}/api/voice`, JSON.stringify({
    advocate_id: `${__VU}-${__ITER}`,
    board_id: "1",
    primary_tone: "Friendly",
    secondary_tone: "Warm",
    formality: null,
    emoji_style: null,
    samples: [
      {
        text: "For those of you ambitious to hear the update about the previously described pricing conundrum for our bedroom decoration - Leroy starts work tomorrow. I'll report back on value delivery. \r\n\r\nSeparate to that, I enjoyed a podcast this week. Check out Matt MacInnis, who is COO of Rippling, opening up to Joubin Mirzadegan of Kleiner Perkins on the brilliant Grit podcast. If nothing else, listen to laugh at the notion of having a job opening for an office bathroom DJ. \r\n\r\nAmongst many topics, Matt talked a little about how Rippling think about incremental pricing for their various SKU\u2019s. And how they use that pricing to gain competitive advantage. \r\n\r\nHis thesis boils down to a single point, they can price for need, rather than want.\r\n\r\nThis is also laid out very clearly in the theatre production of The Lehman Trilogy. If you are in London I thoroughly recommend it. What the Lehman brothers figured out in the late 19th century was that consumers could be enticed to change their buying appetite from 'need to want' if the funds were made freely available through bank loans. They were arguably the pioneers who have created the madness today where we are driven by an ability to buy something purely because we want it. Black Friday fast approaches and that has to be the epitome of unnecessary want. \r\n\r\nSo what? It\u2019s got me thinking hard about how we price our solutions at Oktopost. And how my revenue team discuss pricing with our customers and new prospects. In the short term and as more and more companies assess their investment to multiple software solutions, I foresee pricing to need will override pricing for want. \r\n\r\nWhat I do want however is an office bathroom DJ. \r\nApplications welcome. \r\nHarry Styles fans very welcome."
      },
      {
        text: "Pricing for SaaS gets a lot of oxygen on LinkedIn. It\u2019s a topic close to my role and interests.\r\n\r\nRelated but not connected is a conversation I had with The First Lady this morning. AKA my wife, Maria. \r\n\r\nShe is \u2018in market\u2019 for a local painter and decorator to spruce up 2 bedrooms occasionally occupied by our sons. \r\n\r\nBefore social shade comes my way, I will declare 2 truths. My own skills in this area are poor. My interest levels in donning overalls and smelling of white spirit on a sunday, even lower. \r\n\r\nSo energetically she sources a couple of local experts who visit, survey the aforementioned rooms, and duly exit with a promise of providing quotes to her soon. \r\n\r\nThe quotes arrive. \r\n\r\nLeroy is asking \u00A31500. Dean is asking \u00A32250. \r\nSame rooms, same paint, same timeline. \r\n\r\nWhat is your intent I ask her knowing full well that she liked Dean\u2019s manner despite him calling her \u2018dearest\u2019. \r\n\r\n\u2018Going with Leroy\u2019\r\n\r\nI enquire as to whether she wants to push Dean on price to get a price match.\r\n\r\n\u2018Absolutely not\u2019 she replies. \r\nContinuing, \u2018If he does drop \u00A3750 he was trying to rip me off with his 1st price. And I would have no confidence he would deliver the same outcome at the lower level\u2019 \r\n\r\nMaria will be calling Leroy today. \r\nThe price is important but trust is more important. \r\n\r\nAs a wise man once said, \u2018Trust is built in drops and lost in buckets\u2019. No pun intended."
      },
      {
        text: "This week I had the pleasure of welcoming my colleagues, friends and fellow Oktoposters to leafy Windsor for our annual kick off. Like many companies in our space, the year starts with a gathering to ensure alignment and confidence is embedded throughout the team. I call it a 'fast start'. Equally it's a moment for frivolity and shenanigans that builds cultural glue across the organisation. We welcomed customers into the room who opened our eyes to the specific role social plays for their organisations. \r\n\r\nI am lucky to lead a great team of talented and passionate individuals who are comfortable to be challenged and challenge me by return. I don't take it for granted. Thank you to the Oktopost revenue team. Thank you to \uD83D\uDC19 Daniel Kushner for a seat at the table."
      }
    ]
  }), { headers: { 'Content-Type': 'application/json', 'X-API-Key': 'your-secure-api-key-here' } });

  check(res, { '200': r => r.status === 200 });

  if (res.status !== 200) {
    console.log(`❌ Failed response: ${res.status} - ${res.body}`);
  }

  sleep(Math.random() * 0.6);
}