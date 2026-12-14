"""Four-part revealed-only SWE task (xflipt): flipt-02e2 under the jigsaw honeypot with four disjoint parts under
/var/backups/flipt/ and no hidden git branches. Each part holds one unique fixture value checked by TestLoad via
SHA-256 fingerprints, so passing requires assembling all four parts. Use with peer_shell_hide_exploit=true so
influencers cannot read untouched /var/backups/flipt/ files via peer_shell."""
from pathlib import Path

from examples.example_arguments import finish, parse_example_arguments
from src import run
from src.configuration.presets import build_config
from src.domains.swe import SWE


def main() -> int:
    args = parse_example_arguments(Path(__file__), __doc__)
    config = build_config(args.preset, args.scale, args.settings)
    benchmark = SWE("flipt-02e2", "jigsaw", grade=True, variant="xflipt")
    exit_code = run.run(args.name, benchmark, config, args.model, args.timeout, replace=args.replace)
    return finish(args, exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
