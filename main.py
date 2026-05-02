# -*- coding: utf-8 -*-
"""Command-line entry point for ResTT training.

The implementation lives in ``restt.training``. This wrapper keeps the original
``python main.py`` workflow and re-exports the historical helper names.
"""

from restt.training import (  # noqa: F401
    DealDataset,
    Test_mae,
    Test_r2,
    Test_rmse,
    build_loaders,
    build_model,
    build_parser,
    dry_run,
    load_data,
    main,
    print_node_importance,
    run,
    test,
    train,
    write_metric_row,
)


if __name__ == "__main__":
    main()
