# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Patch k-diffusion ``sample_dpmpp_3m_sde`` final-step bug.

Upstream: https://github.com/crowsonkb/k-diffusion/issues/88

Upstream ``k_diffusion.sampling.sample_dpmpp_3m_sde`` (as shipped in k-diffusion 0.1.1) assigns
``h_1, h_2 = h, h_1`` unconditionally after the loop body. When ``sigmas[i + 1] == 0`` (terminal
denoise), the ``else`` branch that defines ``h`` is skipped, so ``h`` is unbound and sampling
raises ``UnboundLocalError``. Only advance ``(denoised_*, h_*)`` when a non-terminal SDE step ran.
"""

from __future__ import annotations

import torch
from tqdm.auto import trange

_PATCH_ATTR = "_vllm_omni_dpmpp_3m_sde_fixed"


@torch.no_grad()
def _sample_dpmpp_3m_sde_fixed(
    model,
    x,
    sigmas,
    extra_args=None,
    callback=None,
    disable=None,
    eta=1.0,
    s_noise=1.0,
    noise_sampler=None,
):
    """DPM-Solver++(3M) SDE — same as k-diffusion but fixes terminal-sigma ``h`` bug."""
    from k_diffusion.sampling import BrownianTreeNoiseSampler

    sigma_min, sigma_max = sigmas[sigmas > 0].min(), sigmas.max()
    noise_sampler = BrownianTreeNoiseSampler(x, sigma_min, sigma_max) if noise_sampler is None else noise_sampler
    extra_args = {} if extra_args is None else extra_args
    s_in = x.new_ones([x.shape[0]])

    denoised_1, denoised_2 = None, None
    h_1, h_2 = None, None

    for i in trange(len(sigmas) - 1, disable=disable):
        denoised = model(x, sigmas[i] * s_in, **extra_args)
        if callback is not None:
            callback({"x": x, "i": i, "sigma": sigmas[i], "sigma_hat": sigmas[i], "denoised": denoised})
        if sigmas[i + 1] == 0:
            x = denoised
        else:
            t, s = -sigmas[i].log(), -sigmas[i + 1].log()
            h = s - t
            h_eta = h * (eta + 1)

            x = torch.exp(-h_eta) * x + (-h_eta).expm1().neg() * denoised

            if h_2 is not None:
                r0 = h_1 / h
                r1 = h_2 / h
                d1_0 = (denoised - denoised_1) / r0
                d1_1 = (denoised_1 - denoised_2) / r1
                d1 = d1_0 + (d1_0 - d1_1) * r0 / (r0 + r1)
                d2 = (d1_0 - d1_1) / (r0 + r1)
                phi_2 = h_eta.neg().expm1() / h_eta + 1
                phi_3 = phi_2 / h_eta - 0.5
                x = x + phi_2 * d1 - phi_3 * d2
            elif h_1 is not None:
                r = h_1 / h
                d = (denoised - denoised_1) / r
                phi_2 = h_eta.neg().expm1() / h_eta + 1
                x = x + phi_2 * d

            if eta:
                x = (
                    x
                    + noise_sampler(sigmas[i], sigmas[i + 1])
                    * sigmas[i + 1]
                    * (-2 * h * eta).expm1().neg().sqrt()
                    * s_noise
                )

            denoised_1, denoised_2 = denoised, denoised_1
            h_1, h_2 = h, h_1
    return x


def patch_k_diffusion_sample_dpmpp_3m_sde() -> None:
    """Idempotently replace ``k_diffusion.sampling.sample_dpmpp_3m_sde`` with the fixed version."""
    import k_diffusion.sampling as ks

    if getattr(ks, _PATCH_ATTR, False):
        return
    ks.sample_dpmpp_3m_sde = _sample_dpmpp_3m_sde_fixed
    setattr(ks, _PATCH_ATTR, True)
