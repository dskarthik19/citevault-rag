# Engineering Handbook

## Onboarding & Development Environment
All new backend engineers receive repository access within their first business day and should configure local environments using Docker Compose and Python 3.12 virtual environments. Local secrets must reside in an untracked `.env` file and never be committed to Git history.

## Code Review & Pull Request Policy
Every pull request targeting `main` requires at least two peer approvals from code owners and passing CI checks including unit tests, type checking, and static security scanning. Small, focused pull requests under 400 changed lines receive faster turnaround and reduce defect escape rates.

## Release Cadence & Feature Flags
Production deployments run continuously Tuesday through Thursday between 10:00 and 16:00 UTC using canary rollouts at 5%, 25%, and 100% traffic stages. Risky features must be wrapped behind runtime feature flags so rollbacks take under 60 seconds without a database migration.

## On-Call Rotation & Escalation
Backend engineers join the primary on-call rotation after completing two shadow shifts. Pager acknowledgments are expected within 15 minutes for SEV-1 outages and 60 minutes for SEV-2 degradations. Following any customer-facing incident, the responder publishes a blameless postmortem within 48 hours documenting timeline, root cause, and preventative action items.

## Remote Work & Annual Stipend
Full-time employees may work remotely up to three days per week and receive a $1,200 annual learning and conference stipend. Reimbursements for technical certifications require manager approval prior to purchase and receipts submitted within 30 calendar days.

## Database Migration Standards
Schema modifications follow the expand-and-contract pattern to guarantee zero-downtime releases. Destructive column drops or renames must wait at least one full release cycle after application code stops referencing the legacy field. Always benchmark indexes against staging snapshots before applying migrations to production tables exceeding 10 million rows.
