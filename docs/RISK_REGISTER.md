# Risk Register

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Original notebook is accidentally modified | Loss of provenance | Keep original under `notebooks/original/` and regenerate splits separately |
| Training is not reproducible | Hard to compare variants | Use config files, seeds, and documented metrics |
| Heavy dependencies slow CI | Expensive or flaky checks | Keep fast unit tests independent of TensorFlow and Gymnasium |
| Secrets committed in environment files | Credential leak | Ignore `.env` and provide `.env.example` |
| Generated model artifacts committed | Repository bloat | Ignore checkpoints, videos, tuner outputs, and logs |
| Older Gym API breaks modern runs | Runtime failure | Use environment adapters for reset and step compatibility |
| DQN discretisation loses continuous-control fidelity | Weaker policy | Document action bins and compare against baselines |
