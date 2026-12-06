"""Device-independent objectives; CUDA renderer integration is in fs_model."""
import torch


def cyclic_indices(count, budget, step, device):
    if count <= 0:
        return torch.empty(0, device=device, dtype=torch.long)
    return (torch.arange(min(count, budget), device=device)+(step*budget) % count) % count


def masked_mean(value, mask):
    mask = mask.to(value.dtype)
    while mask.ndim < value.ndim:
        mask = mask.unsqueeze(0)
    return (value * mask).sum() / mask.expand_as(value).sum().clamp_min(1)


def objectives(package, target, valid, semantic, instance, depth, scale, ssim):
    rgb = package['render']
    photo = masked_mean(torch.sqrt((rgb-target).square()+1e-6), valid)
    structure = 1-ssim(rgb*valid[None], target*valid[None])
    sky = valid & (semantic == 10) & (instance == 0)
    # The main RGB pass receives a detached environment. Only sky pixels may
    # update the cubemap; foreground errors cannot be hidden in the sky texture.
    sky_photo = masked_mean((package['env_rgb_trainable']-target).abs(), sky)
    sky_opacity = masked_mean(package['alpha'][0], sky)
    measured = valid & (instance == 0) & (semantic <= 9) & (depth > .2) & (depth < 60)
    pred = package['depth'][0] / package['alpha'][0].clamp_min(1e-6) / scale
    depth_loss = masked_mean((pred-depth).abs().clamp_max(5), measured)
    spread = package['depth_variance'][0].clamp_min(1e-10).sqrt()/scale
    variance = masked_mean(spread.clamp_max(5), measured)
    coverage = masked_mean((.95-package['alpha'][0]).clamp_min(0), measured)
    foreground = valid & (instance > 0) & (instance < 255)
    static_leak = masked_mean(package['feature'][4], foreground)
    total = .8*photo+.2*structure+.25*sky_photo+.03*sky_opacity+.1*depth_loss+.025*variance+.05*coverage+.03*static_leak
    return total, dict(photo=photo, structure=structure, sky=sky_photo, sky_alpha=sky_opacity,
                       depth=depth_loss, depth_spread=variance, coverage=coverage, static_leak=static_leak)


def normal_sigma(quaternion_rotation, sigma, normal):
    return ((torch.einsum('ni,nij->nj', normal, quaternion_rotation)*sigma).square().sum(1).clamp_min(1e-12)).sqrt()
