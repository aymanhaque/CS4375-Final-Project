"""Run user-configured XGBoost experiments."""

from src.classifier_experiments import analysis_parser, run_analysis


def main():
    parser = analysis_parser("xgb")
    args = parser.parse_args()
    if args.category is None:
        parser.error("--category is required.")
    run_analysis("xgb", args)


if __name__ == "__main__":
    main()
