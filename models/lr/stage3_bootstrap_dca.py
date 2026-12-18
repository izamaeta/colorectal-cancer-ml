"""Logistic regression, stage 3: bootstrap CIs, Wilson CIs and decision curve."""
from crc import config, data, evaluate
from crc.estimators import calibrated, lr_pipeline
from crc.io import load_json

NAME = "Logistic Regression"


def main():
    args = config.build_parser(__doc__).parse_args()
    out = config.stage_dir(args.out, "lr", "stage3")
    params = load_json(args.out / "lr" / "stage2" / "best_params.json")
    X, y = data.load_dataset(args.data, drop_treatment=args.drop_treatment)
    X_tr, X_te, y_tr, y_te = data.split(X, y)
    data.print_split(NAME, "Stage 3 statistics", X_tr, X_te, y_tr, y_te)

    model = calibrated(lr_pipeline(C=params["best_C"]), params["calibration_method_selected"])
    model.fit(X_tr, y_tr)
    proba = model.predict_proba(X_te)[:, 1]
    evaluate.final_evaluation(y_te, proba, NAME, out, scheme="generator",
                              extra_meta={"best_C": params["best_C"],
                                          "calibration": params["calibration_method_selected"]})


if __name__ == "__main__":
    main()
