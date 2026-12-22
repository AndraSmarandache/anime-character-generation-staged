"""Facial landmark indices and eyelid opening measures."""

REGIONS = {
    "left_eye": list(range(11, 17)),
    "right_eye": list(range(17, 23)),
    "both_eyes": list(range(11, 23)),
    "mouth": list(range(24, 28)),
    "nose_mouth": list(range(23, 28)),
    # cheeks, chin, eyes, nose and mouth: most of the face below the brows
    "inner_face": [1, 2, 3] + list(range(11, 28)),
}


def eye_aperture(points, indices):
    """Upper-to-lower lid distance (points 2 and 5 of the six) over corner width."""
    eye = points[..., indices, :]
    width = (eye[..., 2, :] - eye[..., 0, :]).norm(dim=-1).clamp_min(1.e-4)
    return (eye[..., 4, :] - eye[..., 1, :]).norm(dim=-1) / width
