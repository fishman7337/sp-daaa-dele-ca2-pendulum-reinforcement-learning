# Security Policy

## Supported Versions

This coursework project is maintained on the default branch. Security fixes
should target the latest `main` branch unless a release branch is created later.

## Reporting a Vulnerability

Do not open public issues for secrets, credential leaks, or exploitable security
problems. Contact the repository owner privately and include:

- affected file or workflow
- clear reproduction steps
- impact and suggested fix, if known

## Security Controls

- `.env` is ignored and `.env.example` documents expected variables.
- GitHub Actions runs Bandit, pip-audit, and CodeQL.
- Dependabot checks GitHub Actions and Python dependency updates.
- Generated model artifacts, logs, tuner state, videos, and local data are not
  committed by default.

## Responsible ML Considerations

This project controls a simulated pendulum only. It should not be used as-is for
physical control systems, safety-critical robotics, or financial decision
systems.
