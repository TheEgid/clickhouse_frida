"""Main CLI entry point."""

import argparse
import sys
from pathlib import Path

from src.cli.logging_config import setup_logging, get_logger
from src.cli.commands import Commands

logger = get_logger(__name__)


def create_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="clickhouse-vector-store",
        description="ClickHouse Vector Store - Document indexing and search",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Index documents from folder
  python -m src.main index --source ./documents

  # Index Wikipedia HTML exports
  python -m src.main index --source ./wiki --source-type wiki

  # Interactive search
  python -m src.main search

  # Single query search
  python -m src.main search --query "What is Python?"

  # Show statistics
  python -m src.main stats

  # Run benchmarks
  python -m src.main benchmark --num-queries 50

  # Export to JSON
  python -m src.main export --output data.json

  # Clear table
  python -m src.main clear --confirm
        """
    )

    subparsers = parser.add_subparsers(dest='command', help='Command to execute')

    # Common arguments for all commands
    parent_parser = argparse.ArgumentParser(add_help=False)
    parent_parser.add_argument('--host', default='192.168.1.77', help='ClickHouse host')
    parent_parser.add_argument('--port', type=int, default=9000, help='ClickHouse port')
    parent_parser.add_argument('--user', default='default', help='ClickHouse username')
    parent_parser.add_argument('--password', default='', help='ClickHouse password')
    parent_parser.add_argument('--database', default='default', help='ClickHouse database')
    parent_parser.add_argument('--table', default='novaya', help='Table name')
    parent_parser.add_argument(
        '--log-level',
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
        default='INFO',
        help='Logging level'
    )
    parent_parser.add_argument('--log-file', help='Log file path')

    # Init command
    init_parser = subparsers.add_parser(
        'init',
        parents=[parent_parser],
        help='Initialize empty table'
    )

    # Index command
    index_parser = subparsers.add_parser(
        'index',
        parents=[parent_parser],
        help='Index documents from folder'
    )
    index_parser.add_argument('--source', required=True, help='Source folder')
    index_parser.add_argument(
        '--source-type',
        choices=['folder', 'wiki'],
        default='folder',
        help='Source type'
    )
    index_parser.add_argument('--batch-size', type=int, default=64, help='Batch size')
    index_parser.add_argument('--force-recreate', action='store_true', help='Recreate table')
    index_parser.add_argument('--lemmatize', action='store_true', help='Apply lemmatization')
    index_parser.add_argument('--no-parallel', action='store_true', help='Disable parallel processing')

    # Search command
    search_parser = subparsers.add_parser(
        'search',
        parents=[parent_parser],
        help='Search documents'
    )
    search_parser.add_argument('--query', help='Search query (non-interactive)')
    search_parser.add_argument('--limit', type=int, default=5, help='Number of results')

    # Stats command
    stats_parser = subparsers.add_parser(
        'stats',
        parents=[parent_parser],
        help='Show database statistics'
    )

    # Export command
    export_parser = subparsers.add_parser(
        'export',
        parents=[parent_parser],
        help='Export to JSON'
    )
    export_parser.add_argument('--output', default='export.json', help='Output file')

    # Clear command
    clear_parser = subparsers.add_parser(
        'clear',
        parents=[parent_parser],
        help='Clear table'
    )
    clear_parser.add_argument('--confirm', action='store_true', help='Skip confirmation')

    # Benchmark command
    benchmark_parser = subparsers.add_parser(
        'benchmark',
        parents=[parent_parser],
        help='Run benchmarks'
    )
    benchmark_parser.add_argument('--num-queries', type=int, default=10, help='Number of queries')

    return parser


def main():
    """Main entry point."""
    parser = create_parser()

    # Show help if no arguments
    if len(sys.argv) == 1:
        parser.print_help()
        sys.exit(0)

    args = parser.parse_args()

    # Setup logging
    setup_logging(args.log_level, args.log_file)

    # Create config
    config = {
        'host': args.host,
        'port': args.port,
        'username': args.user,
        'password': args.password,
        'database': args.database,
    }

    # Create commands handler
    commands = Commands(config)

    # Execute command
    try:
        if args.command == 'init':
            success = commands.init_table(args.table)

        elif args.command == 'index':
            success = commands.index_documents(
                source=args.source,
                table_name=args.table,
                source_type=args.source_type,
                batch_size=args.batch_size,
                force_recreate=args.force_recreate,
                lemmatize=args.lemmatize,
                parallel=not args.no_parallel,
            )

        elif args.command == 'search':
            if args.query:
                success = commands.search_once(args.table, args.query, args.limit)
            else:
                success = commands.search_interactive(args.table, args.limit)

        elif args.command == 'stats':
            success = commands.show_stats(args.table)

        elif args.command == 'export':
            success = commands.export(args.table, args.output)

        elif args.command == 'clear':
            success = commands.clear_table(args.table, args.confirm)

        elif args.command == 'benchmark':
            success = commands.benchmark(args.table, args.num_queries)

        else:
            parser.print_help()
            success = False

        sys.exit(0 if success else 1)

    except KeyboardInterrupt:
        logger.info("\n👋 Interrupted by user")
        sys.exit(0)
    except Exception as e:
        logger.exception("Fatal error: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
