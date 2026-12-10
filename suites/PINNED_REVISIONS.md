# Pinned Conformance Suites (`suites/`)

Both conformance repositories are shallow `--depth 1` clones and are gitignored in `.gitignore` (`suites/wpt/`, `suites/test262/`). This file remains tracked so any worker or Gate Judge can verify exact upstream SHAs.

| Directory | Upstream Repository | Pinned Commit SHA |
| :--- | :--- | :--- |
| `suites/wpt` | `https://github.com/web-platform-tests/wpt.git` | `6cdf1d7cb61753cd877deaad867cbf6cbbbbee34` |
| `suites/test262` | `https://github.com/tc39/test262.git` | `763644a2d0053a9f36708fb20e14f0868d4dc50d` |
