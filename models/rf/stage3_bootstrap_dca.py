"""Random forest, stage 3: stratified bootstrap CIs, Wilson CIs and decision curve."""
from crc import config, data, evaluate
from crc.estimators import calibrated, rf_classifier
from crc.io import load_json

NAME = "Random Forest"


def main():
    args = config.build_parser(__doc__).parse_args()
    out = config.stage_dir(args.out, "rf", "stage3")
    params = load_json(args.out / "rf" / "stage2" / "best_params.json")
    X, y = data.load_dataset(args.data, drop_treatment=args.drop_treatment)
    X_tr, X_te, y_tr, y_te = data.split(X, y)
    data.print_split(NAME, "Stage 3 statistics", X_tr, X_te, y_tr, y_te)

    model = calibrated(rf_classifier(**params["rf_params"]),
                       params["calibration_method_selected"], cv=evaluate.skf())
    model.fit(X_tr.values, y_tr)
    proba = model.predict_proba(X_te.values)[:, 1]
    evaluate.final_evaluation(y_te, proba, NAME, out, scheme="stratified",
                              extra_meta={"rf_params": params["rf_params"],
                                          "calibration": params["calibration_method_selected"]})


if __name__ == "__main__":
    main()
