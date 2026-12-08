# AGENTS.md — experimental research branch

Basalt is a local inference engine for NVIDIA Blackwell. Engine code is in `src/` and `include/`; model-specific code is in `src/models/<model>`; API serving is in `serve/`.

## Research mission

Find substantial improvements in local inference on our RTX 5060 Ti 16 GB, Xeon E-2378 and 96 GB RAM. Improve useful task completion, speed, latency, quality, resource use and capabilities. The [research lab](https://github.com/andulv/rtx5060-qwen) holds the current system, knowledge and optional research ideas.

## Experimental work

- Question existing assumptions and architecture. Study other engines, papers, kernels, model architectures and pack formats. Suggest promising ideas before testing them; label hypotheses as such.
- Prefer substantial opportunities over repeated small tuning sweeps. Prototype cheaply. Hardware-specific code, temporary paths and runtime switches are acceptable here.
- Combine compatible hypotheses if a shared build or test saves time. Split changes or add switches when this helps diagnosis, not to satisfy a process. Do not require a build or benchmark per commit.
- Use the smallest informative test. Check relevant output correctness, and compare with a useful control if available. A failed experiment is useful evidence. Do not claim unmeasured gains or treat a noisy difference as proven.
- Do not require comprehensive regression suites, parity/KLD matrices, production architecture or PR-quality documentation for exploratory changes. Do not use old benchmark plans as an assignment list.
- Keep the stable production installation and upstream main intact. Do not disrupt active inference. Use experimental branches and separate test configurations.
- Record concise findings in the research lab. Keep large raw logs local. [Current experimental switches](docs/experiments/rtx5060-20261208.md) are available for optional use, not a test queue.

## Adoption and upstream contributions

[CONTRIBUTING.md](CONTRIBUTING.md) describes the upstream production and PR standard. Its architecture, portability, test and documentation requirements apply when preparing a change for adoption or upstream submission, not to exploratory prototypes on this branch. Select validation proportional to the risk for local adoption; satisfy upstream requirements for upstream PRs. Never present experimental code as validated without evidence.

Preserve licenses and attribution. Do not amend or force-push shared history. Check for duplicate issues/PRs before submitting upstream work. Do not push or publish without user approval; do not publish private prompts, credentials or logs.

The objective is discovery, not completion of a predefined test plan.
