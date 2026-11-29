# Career Advisor deployment snapshot

These files document the FastAPI and Docker Compose deployment tested in Ubuntu in November 2026. They are an overlay for the Ubuntu project revision and are not a standalone deployment of the GitHub main branch.

The snapshot includes the chat and health routes, Swagger via FastAPI, the three-replica Compose configuration, the SHA-256 corpus check and indexer, and their test sources. The external corpus and vector volumes and untracked .env belong to the deployment host. The Nginx configuration was managed on that host and is not included in this snapshot.

The deployment test run passed 63 tests at the time. That result does not describe a fresh run against this GitHub snapshot.

[Deployment notes in Russian](UBUNTU-DEPLOYMENT.md)
