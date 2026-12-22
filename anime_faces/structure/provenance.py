
"""Keep provenance stable for the source-only structural-loss relocation."""

from anime_faces.paths import digest

# Each entry maps one verified relocation to the source fingerprint recorded
# in earlier checkpoints. Editing the relocated bytes yields a new fingerprint.
_RELOCATED = {
    "geometry.py": (
        "91e805b63dc74866585229470e8ebcb9c169f0daea0cfb72c38ff9bc09e223fe",
        "52284f8dd262aa47ff0761b96608378cf7e3052f0643bdcf2042ad164c6e34f7",
    ),
    "projected.py": (
        "c02b87e1590cfba30b407caf1540bda4459ac8cd206d61f998b351e1c5e9e1c0",
        "f4437e28de7fbbb6ebd37be86a93f5c80f6cb590cd9700a418e87acef356a5c7",
    ),
    "contours.py": (
        "738c3d84694e3c71b54970f77593aeab02116688de3a93f61f21b82793439474",
        "5a50b8dff6382df0d5c7cf606b0672524bb1450ba6035ca6f179f0468c6f1562",
    ),
    "aperture.py": (
        "6806b0feced9767f509574c3577c6a431674d881dc3124aed4d8c21e4a1599a2",
        "b7c5bdf8a80e83bba638465186a231412de8538498984fd79a58868a9c8299a5",
    ),
    "dhash_penalty.py": (
        "2edd2875ceab5b53746773456ca3c89f74c90d5d3689c32cb09936043e60764f",
        "808b782b103f2812deb68a761d4523318be672e2921a0d6ba677119c161e837f",
    ),
    "eye_loss.py": (
        "53e53048eb464289e5d95cefde80f961f33fb0a4f8a29a939aa26a2e837ef402",
        "1f0a76f9cef14c232a504379387945adae8c04c6f35d5c5cf448488f797e6925",
    ),
    "face_loss.py": (
        "00d1b2fa40bd69514870d169d12cdc19479c8e4c7ffd2cfd1fa990c3bfc82c05",
        "5e92b0168849063c40cf4330907101935284f0ce68ab2eb3f704021a3207a0f6",
    ),
    "pose_reference.py": (
        "ee6da42753a8de2c9f6fa73d22874cffeec692a5ebcbaf6537d98c4f5d08fb9a",
        "165fc8629a4af6a9a9c0c6b567d84f1ce6af044fac6c6e2bd089cd9a050bfd76",
    ),
}


def source_digest(path):
    current = digest(path)
    relocated, original = _RELOCATED.get(path.name, (None, None))
    return original if current == relocated else current
