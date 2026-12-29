# Security Policy

## Supported version

Security fixes target the latest `1.0.x` workbench package.

## Reporting

Report vulnerabilities privately to the repository owner through GitHub.
Do not open a public issue containing secrets, private datasets, API keys,
or exploit details for a live deployment.

## Deployment rules

- Do not expose the API publicly without TLS.
- Set explicit `SHADOVANE_CORS_ORIGINS`; wildcard CORS is rejected in production.
- Set `SHADOVANE_API_KEY` or enforce authentication at the reverse proxy.
- Keep the real DrivAer CSV outside the image and mount it read-only.
- Keep saved runs on a backed-up volume with the retention cap enabled.
- Treat uploaded or mounted CSV/STL/OpenFOAM files as untrusted input.
- `ACCEPT` is surrogate trust-region routing only, never safety certification.
