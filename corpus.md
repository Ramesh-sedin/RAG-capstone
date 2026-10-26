# Corpus Notes

This corpus is built for a fictional product called Northstar, a project management and team collaboration SaaS. It contains 45 answerable FAQ and support-ticket entries covering account access, billing, tasks, notifications, integrations, and bug resolution.

The corpus intentionally includes overlapping wording and similar customer questions to exercise retrieval and answer grounding, such as:
- “How do I reset my password?” and “I forgot my login password”
- “Why are my notifications not arriving?” and “My email reminders stopped sending”
- “How do I export project tasks to CSV?” and “How do I export a project to PDF?”

## Intentionally unanswerable questions

These three customer questions were deliberately not included in the corpus because no supporting answer exists in the product documentation or ticket history:

1. “Can I recover a workspace after the admin deletes it permanently?”
2. “Does Northstar offer live phone support for all paid plans?”
3. “Can I merge two separate workspaces into one without losing historical data?”

These questions are included only as examples of unsupported or absent knowledge, so a RAG system should learn to abstain instead of guessing.
