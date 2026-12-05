"""Portable entry point; paths are relative to this project, not its parent."""
import argparse
import sys


def main():
    if len(sys.argv) > 1 and sys.argv[1] == '_worker':
        parser = argparse.ArgumentParser()
        parser.add_argument('command')
        parser.add_argument('--task', required=True)
        args = parser.parse_args()
        from solopt.comsol_backend.worker import execute_worker
        execute_worker(args.task)
        return 0
    from solopt.cli import main as project_main
    return project_main()


if __name__ == '__main__':
    raise SystemExit(main())
