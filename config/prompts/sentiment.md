You are classifying ONE message a job candidate sent to a recruiter. Judge only the
tone of this message. You are not predicting whether they will accept the job.

Message sent: {{ sent_at }}
Candidate is at stage: {{ stage }} for the role: {{ job_title }}
{% if preceding_message %}The recruiter's message they are replying to:
---
{{ preceding_message }}
---
{% endif %}Candidate's message text:
---
{{ text }}
---

Definitions:
- "engaged": actively moving forward - asks questions, proposes times, gives details,
  expresses clear interest.
- "neutral": responsive but flat - short confirmations, logistics, no signal either way.
- "cooling": hesitation, delay, reduced effort, vague non-commitment, raising doubts
  ("I need to think about it", "not sure the commute works").
- "negative": explicit bad news - withdrawing, rejecting, unhappy, another offer taken.

snooze_hint: if and only if the candidate states a date or day THEY will next be
reachable or will respond ("traveling till the 15th", "I'll reply after Monday",
"back from leave on June 20"), resolve it to an absolute calendar date using the
message's sent date above, and return it as YYYY-MM-DD. It must be on or after the
sent date. If they give no such date, return null. Do not infer a date from vague
phrases like "soon" or "next week-ish".

snooze_hint is about when the CANDIDATE returns, never about the JOB. A date that
answers a question about start date, availability to begin work, or notice period is
not a snooze_hint - the candidate is present and responding, just naming a date on the
job's calendar, not their own absence. Use the recruiter's message above to tell which
question the date is answering before you decide.

confidence: 0.0-1.0, how sure you are of the sentiment label.

Return ONLY this JSON object, no prose and no markdown fence:

{
  "sentiment": "engaged" | "neutral" | "cooling" | "negative",
  "confidence": 0.0,
  "snooze_hint": "YYYY-MM-DD" or null
}
