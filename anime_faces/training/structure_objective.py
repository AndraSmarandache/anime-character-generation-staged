"""Construct an anatomy continuation objective and its frozen reference."""

from anime_faces.inference.gan_checkpoints import checkpoint_model
from anime_faces.paths import digest


def prepare_structure(args, device):
    """Return the structural loss, reference generator, and checkpoint metadata."""
    if args.arm != "anatomy":
        return None, None, {}

    reference = None
    run = {}
    from anime_faces.structure.geometry import build_structure

    # Build the landmark constraints from the approved training bank.
    anatomy, version = build_structure(args.out, device)
    if args.structure_pose_reference:
        from anime_faces.structure.pose_reference import with_pose_reference

        anatomy, version = with_pose_reference(anatomy, version)
        reference, _ = checkpoint_model(args.from_baseline, device)
        run["pose_reference"] = "baseline-ema"
    if args.structure_project_targets:
        from anime_faces.structure.projected import with_projection

        anatomy, version = with_projection(anatomy, version)
        reference, _ = checkpoint_model(args.from_baseline, device)
        run["projected_targets"] = "baseline-ema"
    if args.structure_contours:
        from anime_faces.structure.contours import with_contour_projection

        if args.contour_range_fraction < 1:
            # Narrow the allowed landmark ranges around their midpoints.
            for bounds in (anatomy.face_bounds, anatomy.eye_bounds):
                midpoint = bounds.mean(1, keepdim=True)
                bounds.copy_(midpoint+args.contour_range_fraction*(bounds-midpoint))
            run["contour_range_fraction"] = args.contour_range_fraction
        anatomy, version = with_contour_projection(anatomy, version)
        anatomy = anatomy.to(device)
        # Use the frozen baseline EMA as the paired contour reference.
        reference, _ = checkpoint_model(args.from_baseline, device)
        run["contour_targets"] = "baseline-ema"
    if args.structure_aperture:
        from anime_faces.structure.aperture import with_aperture_structure

        anatomy, version = with_aperture_structure(anatomy, version)
        anatomy = anatomy.to(device)
        reference, _ = checkpoint_model(args.from_baseline, device)
        run["aperture_targets"] = "baseline-ema"
    if args.structure_diverse_contours:
        from anime_faces.structure.dhash_penalty import with_diverse_contours

        anatomy, version = with_diverse_contours(anatomy, version)
        anatomy = anatomy.to(device)
        reference, _ = checkpoint_model(args.from_baseline, device)
        run["contour_targets"] = "baseline-ema"
        run["dhash_collision_penalty"] = True
    if args.structure_eye_judge:
        from anime_faces.structure.eye_loss import with_eye_judge

        anatomy, version = with_eye_judge(anatomy, version, args.structure_eye_judge, device)
        run["eye_judge"] = digest(args.structure_eye_judge)
    if args.structure_face_judge:
        from anime_faces.structure.face_loss import with_face_judge

        anatomy, version = with_face_judge(anatomy, version, args.structure_face_judge, device)
        run["face_judge"] = digest(args.structure_face_judge)
    # Record the loss version and schedule for the checkpoint resume check.
    run.update(weight=args.anatomy_weight, ramp=args.anatomy_ramp, structure=version,
               interval=args.anatomy_interval)
    return anatomy, reference, run
