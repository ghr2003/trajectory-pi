import argparse
import json
from .adapter import convert
from .pipeline import convert_frontend


def main(argv=None):
    parser = argparse.ArgumentParser(description='Compile and qualify a source-bound RGB semantic reference.')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--manifest')
    group.add_argument('--frontend')
    parser.add_argument('--deployment')
    parser.add_argument('--hints')
    parser.add_argument('--semantic')
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    if args.frontend:
        if not args.deployment or not args.hints or not args.semantic:
            parser.error('--frontend requires --deployment, --hints and --semantic')
    try:
        result = (convert_frontend(args.frontend,args.deployment,args.hints,args.semantic,args.output)
                  if args.frontend else convert(args.manifest,args.output))
    except Exception as exc:
        print(json.dumps(dict(status='conversion_failed', error_type=type(exc).__name__, reason=str(exc))))
        return 1
    print(json.dumps(result)); return 0


if __name__ == '__main__':
    raise SystemExit(main())
