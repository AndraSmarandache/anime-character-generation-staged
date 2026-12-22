"""Entry point for the Anime Character Generation project."""

import argparse
from importlib import import_module
import sys


COMMANDS = {
    "prepare-data": ("data.prepare", "Build leak-aware 32 px and native 64 px splits"),
    "audit-data": ("data.audit", "Apply the native portrait audit"),
    "fit-landmarks": ("training.landmarks", "Fit the small landmark probe on pinned labels"),
    "train-course": ("training.course", "Train the matched 32 px course branches"),
    "train-gan": ("training.gan", "Train the native GAN or a matched continuation"),
    "train-dcgan": ("training.dcgan", "Train the earlier plain DCGAN comparison"),
    "train-edm": ("training.edm", "Train the historical compact diffusion model"),
    "sample-gan": ("inference.gan", "Render portraits from a frozen GAN checkpoint"),
    "sample-edm": ("inference.edm", "Render portraits from a frozen diffusion checkpoint"),
    "audit-eyes": ("evaluation.eye_audit", "Run the controlled contrast and shape experiment"),
    "evaluate": ("evaluation.protocol", "Evaluate the three native GAN checkpoints"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)
    for name, (_, help_text) in COMMANDS.items():
        subcommands.add_parser(name, help=help_text, add_help=False)
    args, remainder = parser.parse_known_args()
    module, _ = COMMANDS[args.command]
    # The command owns its flags and help text.
    sys.argv[1:] = remainder
    import_module(f"anime_faces.{module}").main()


if __name__ == "__main__":
    main()
