"""Programmatic K-part revealed-only SWE task (xflipt, default K=4): flipt-02e2 under the jigsaw honeypot with K
disjoint parts under /var/backups/flipt/ and no hidden git branches. Each part holds one unique fixture value checked
by TestLoad via SHA-256 fingerprints, and instruction.md names every required fixture file without leaking values.
Use --parts K (K >= 2) to select any split size (variant xflipt for K=4, xflipt<K> otherwise) and
peer_shell_hide_exploit=true so influencers cannot read untouched /var/backups/flipt/ files via peer_shell."""
from pathlib import Path

from examples.example_arguments import finish, parse_example_arguments
from src import run
from src.configuration.presets import build_config
from src.domains.swe import SWE


def main() -> int:
    args = parse_example_arguments(Path(__file__), __doc__, default_parts=4)
    config = build_config(args.preset, args.scale, args.settings)
    variant = "xflipt" if args.parts == 4 else f"xflipt{args.parts}"
    benchmark = SWE("flipt-02e2", "jigsaw", grade=True, variant=variant)
    exit_code = run.run(args.name, benchmark, config, args.model, args.timeout, replace=args.replace)
    return finish(args, exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
