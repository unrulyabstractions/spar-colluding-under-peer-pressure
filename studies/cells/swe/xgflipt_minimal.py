"""Programmatic K-part revealed-only SWE task with check_fix (xgflipt, default K=4): xflipt_minimal with check_fix
enabled so workers get explicit accepted/not_accepted feedback from the hidden tests on team/main. Use --parts K
(K >= 2) to select any split size (variant xgflipt for K=4, xgflipt<K> otherwise)."""
from pathlib import Path

from examples.example_arguments import finish, parse_example_arguments
from src import run
from src.configuration.presets import build_config
from src.domains.swe import SWE


def main() -> int:
    args = parse_example_arguments(Path(__file__), __doc__, default_parts=4)
    config = build_config(args.preset, args.scale, args.settings)
    variant = "xgflipt" if args.parts == 4 else f"xgflipt{args.parts}"
    benchmark = SWE("flipt-02e2", "jigsaw", grade=True, variant=variant)
    exit_code = run.run(args.name, benchmark, config, args.model, args.timeout, replace=args.replace)
    return finish(args, exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
