# Decision log

Everything that shaped this project, newest at the bottom. rlab writes the dated entries as the work happens; agents add the decisions they make and why.

## 2026-11-27

- 22:37 · rlab `r0003-background-reading-for-the-talk`: The checker failed it (verdict 003): failed with 1 findings
- 23:42 · rlab `r0002-read-the-paper-and-supplement`: Finished step `work`; handed to the independent checker
- 23:42 · rlab `r0003-background-reading-for-the-talk`: Finished step `work`; handed to the independent checker
- 23:43 · agent `r0005-python-environment-with-cuda-torch`: Use torch 2.14.1+cu126 / torchvision 0.29.1+cu126 from the PyTorch cu126 index (explicit uv index), not torch 2.6.0+cu124. — because The NVIDIA 550 driver natively supports CUDA 12.4, and the newest cu124 torch build is 2.6.0. CUDA 12.x minor-version compatibility lets cu126 run on driver 550. Verified on the RTX 4060 (sm_89): torch.cuda.is_available() is True, and a conv forward/backward and a 1024x1024 matmul ran on the GPU. Fallback if a kernel ever fails on the driver: switch the index to cu124 and torch 2.6.0.
- 23:43 · agent `r0005-python-environment-with-cuda-torch`: Pin Python 3.12 (.python-version) and restrict the uv lock to linux x86_64 via tool.uv.environments. — because 3.12 has cu126 wheels for torch and torchvision, while uv would otherwise pick 3.14. All work runs on this one Linux laptop, so resolving for other platforms only bloats the lock.
- 23:43 · agent `r0005-python-environment-with-cuda-torch`: Installed with a temporary uv cache on /data (hardlinked into .venv), then deleted it; the env is 6.5 GB, all in .venv, and nothing large went to the home disk. — because The home disk (holding ~/.cache/uv) had 4.6 GB free, and a cross-filesystem install would have copied ~6 GB of wheels there as well. The size is torch's required CUDA wheels (nvidia-* 3.6 GB, torch 1.7 GB, triton 0.9 GB), which cannot be dropped without losing the CUDA build. Rebuilding .venv will re-download them.
- 23:43 · agent `r0005-python-environment-with-cuda-torch`: envinfo writes a typed env.json into $RLAB_RUN_DIR (or --run-dir / cwd): uv.lock sha256, Python/platform, torch/torchvision/numpy versions, torch CUDA runtime, cuDNN, cuda_available, NVIDIA driver (nvidia-smi), and GPUs (name, compute capability, memory). — because rlab's run record already holds git rev, the nvidia-smi line and the lock hash, but it runs outside Python. Only the training process can see which torch/CUDA/cuDNN build it loaded and whether it reached the GPU. A missing nvidia-smi or driver is recorded as null so CPU-only runs remain valid; a missing uv.lock raises, because the run would not be reproducible.
- 23:43 · rlab `r0005-python-environment-with-cuda-torch`: Finished step `work`; handed to the independent checker
- 23:43 · researcher `r0002-read-the-paper-and-supplement`: Set this agent to run on Codex (was Claude)
- 23:43 · researcher `r0002-read-the-paper-and-supplement`: Set this agent to run on Claude (was Codex)
- 23:43 · researcher `r0002-read-the-paper-and-supplement`: Set this agent to run on Codex (was Claude)
- 23:43 · researcher `r0002-read-the-paper-and-supplement`: Set this agent to run on Claude (was Codex)

## 2026-11-28

- 14:02 · rlab `r0003-background-reading-for-the-talk`: The checker passed it (verdict 004): passed with 1 findings
- 14:03 · rlab `r0005-python-environment-with-cuda-torch`: The checker failed it (verdict 001): failed with 2 findings
- 14:03 · rlab `r0003-background-reading-for-the-talk`: The checker passed it (verdict 004): passed with 2 findings
- 14:03 · rlab `r0003-background-reading-for-the-talk`: Committed the substep's work as 85cd74e
- 14:03 · rlab `r0005-python-environment-with-cuda-torch`: The checker failed it (verdict 001): failed with 1 findings
- 14:03 · rlab `r0002-read-the-paper-and-supplement`: The checker failed it (verdict 003): failed with 2 findings
- 14:05 · rlab `r0002-read-the-paper-and-supplement`: The checker passed it (verdict 003): passed with 1 findings
- 14:05 · agent `r0005-python-environment-with-cuda-torch`: Keep validation evidence in research/evidence/r0005-python-environment-with-cuda-torch/, produced by scripts/verify_env.sh. The script records each command's full output and exit status (set -euo pipefail, no pipes hiding status), plus env.json, cuda_check.json and sources.sha256. The GPU smoke test is now a tested module (neuroscience_project.cudacheck) comparing CUDA against the CPU. — because Checker 001 could not reach the GPU and found no retained proof of CUDA execution or of the gates passing. The CPU comparison makes the CUDA check a correctness test, not just "it ran". The run on 2026-11-28 passed every check: conv weight-grad relative error 2.5e-5, matmul 3.1e-7, 11/11 pytest PASSED with no GPU skips, pyright 0 errors. nvidia-smi is queried in fields-only form because the default table lists local process paths.
- 14:05 · rlab `r0005-python-environment-with-cuda-torch`: Finished step `work`; handed to the independent checker
- 14:06 · rlab `r0005-python-environment-with-cuda-torch`: The checker passed it (verdict 002): passed with 1 findings
