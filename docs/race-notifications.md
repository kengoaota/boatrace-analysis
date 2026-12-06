# Event-driven Android forecast notifications (opt-in)

The production v0.3 formal 3連複 forecast is the only source. Research-only and 3連単 references never trigger alerts. After each race's individual calculation the inference worker enqueues a notice without waiting for other races or the Git publisher. The existing model and scheduler are unchanged.

Setup: subscribe to a private, access-controlled ntfy topic on the Android app (or your own compatible HTTPS server), then add Actions repository secrets BOATRACE_PUSH_URL (the full HTTPS topic URL) and BOATRACE_PUSH_TOKEN (access token if required). Do not use a public readable topic or put the URL/token in code or chat. With no URL configured, no network request is sent. Existing running jobs will need to finish before the new code and secrets take effect. No polling or additional paid service is required by this implementation; provider account and access-control availability may differ.

Only current-day, before-cutoff, formal 8-minute buy decisions with a fresh validated timestamp are eligible. One journal record per date/venue/race is saved under notification_events. An attempted or ambiguous send is not retried to avoid duplicate notices. The journal is asynchronously published by the existing live publisher; a runner crash before publication can still lose the marker. Server acceptance does not prove Android delivery. GitHub startup, collection and network delays remain possible.

No login, deposit or purchase is implemented. Tests use fake network senders only.
