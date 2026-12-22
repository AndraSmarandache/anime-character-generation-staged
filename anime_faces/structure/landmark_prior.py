"""Sample anime landmark shapes from three pose-specific Gaussian models."""
import numpy as np
import torch

from anime_faces.structure.balance import eye_aligned, face_balance


POSE_NAMES = ("Left turn", "Near frontal", "Right turn")


def pose_groups(yaw):
    return np.where(yaw < -.2, 0, np.where(yaw > .2, 2, 1))


def fit_pose_prior(points, variance=.995, *, align_eyes=False, local_jitter=0.):
    """Fit each covariance in crop or eye-aligned coordinates."""
    if not 0 < variance <= 1:
        raise ValueError("the retained variance must be in (0, 1]")
    if not np.isfinite(local_jitter) or local_jitter < 0 or (local_jitter and not align_eyes):
        raise ValueError("local jitter needs an eye-aligned prior and a finite non-negative scale")
    yaw, _, valid = face_balance(points)
    groups = pose_groups(yaw.numpy())
    shapes = eye_aligned(points)[0] if align_eyes else points
    coordinates = shapes.flatten(1).numpy().astype(np.float64)
    means, factors, counts, ranks = [], [], [], []
    for group in range(len(POSE_NAMES)):
        values = coordinates[valid.numpy() & (groups == group)]
        if len(values) < 2:
            raise ValueError("each pose group needs at least two valid training shapes")
        eigenvalues, columns = np.linalg.eigh(np.cov(values, rowvar=False))
        power = eigenvalues[::-1].clip(0)
        rank = min(len(power), int(np.searchsorted(power.cumsum(), variance * power.sum())) + 1)
        directions = columns[:, ::-1].T.copy()
        pivot = np.abs(directions).argmax(1)
        directions *= np.sign(directions[np.arange(len(directions)), pivot])[:, None]
        power[rank:] = 0
        means.append(values.mean(0))
        factors.append(directions * np.sqrt(power[:, None]))
        counts.append(len(values))
        ranks.append(rank)
    return {"means": np.stack(means), "factors": np.stack(factors),
            "counts": np.array(counts), "ranks": np.array(ranks), "variance": np.array(variance),
            "align_eyes": np.array(align_eyes), "local_jitter": np.array(local_jitter)}


def sample_pose_prior(prior, groups, rng, *, anchors=None):
    """Draw new shapes, retaining the requested group after geometry screening."""
    groups = np.asarray(groups)
    if groups.ndim != 1 or not np.issubdtype(groups.dtype, np.integer) or not np.isin(groups, range(3)).all():
        raise ValueError("supply one valid pose group per requested shape")
    means, factors = prior["means"], prior["factors"]
    if means.shape != (3, 56) or factors.shape != (3, 56, 56):
        raise ValueError("invalid pose-prior dimensions")
    transform, aligned_anchors = None, None
    if bool(prior.get("align_eyes", False)):
        if anchors is None or anchors.shape != (len(groups), 28, 2):
            raise ValueError("an eye-aligned prior needs one placement anchor per requested shape")
        aligned_anchors, transform = eye_aligned(anchors)
        aligned_anchors = aligned_anchors.flatten(1).numpy()
    jitter = float(prior.get("local_jitter", 0.))
    if not np.isfinite(jitter) or jitter < 0 or (jitter and aligned_anchors is None):
        raise ValueError("local sampling needs a finite non-negative scale and eye-aligned anchors")
    output = np.empty((len(groups), 28, 2), dtype=np.float32)
    pending = np.arange(len(groups))
    for _ in range(64):
        if not len(pending):
            break
        bins = groups[pending]
        noise = rng.standard_normal((len(pending), means.shape[1]))
        variation = np.einsum("ni,nij->nj", noise, factors[bins])
        proposal = aligned_anchors[pending] + jitter * variation if jitter else means[bins] + variation
        proposal = torch.from_numpy(proposal.reshape(-1, 28, 2).astype(np.float32))
        if transform is not None:
            midpoint, scale, horizontal, vertical = (value[pending] for value in transform)
            oriented = proposal[..., :1] * horizontal[:, None] + proposal[..., 1:] * vertical[:, None]
            proposal = midpoint[:, None] + scale[:, None, None] * oriented
        yaw, _, valid = face_balance(proposal)
        bounded = proposal.abs().le(1.1).all((1, 2))
        accepted = (valid & bounded).numpy() & (pose_groups(yaw.numpy()) == bins)
        output[pending[accepted]] = proposal.numpy()[accepted]
        pending = pending[~accepted]
    if len(pending):
        raise RuntimeError("the fitted prior could not draw enough valid shapes in the requested pose groups")
    return torch.from_numpy(output)
