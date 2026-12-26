"""Train, compare, tune and evaluate all LectureLab AI models.

Run from the project root:  python -m ai_models.train_all

Writes metrics.json + ML_EXPERIMENTS.md (project root), plots to
assets/plots/ (plus legacy assets/*.png), and trained artifacts to
ai_models/saved/. Protocol: comparison/tuning by 5-fold CV on the
training set only; held-out test set evaluated once. These datasets are
cross-sectional, not time series, so shuffled stratified/K-fold CV is
used rather than a chronological split (see ai_models/experiments.py).
"""

from ai_models import experiments


def main() -> None:
    data = experiments.run_all()
    cls = data["classification"]
    print("\n" + "=" * 70)
    print("CLASSIFICATION - UCI 697 (enrolment-time features only)")
    print("=" * 70)
    for name, model in cls["models"].items():
        print(f"{name}: CV macroF1 {model['cv']['f1_macro']['mean']:.4f} | "
              f"test acc {model['test']['accuracy']:.4f} "
              f"macroF1 {model['test']['f1_macro']:.4f}")
    for name, model in cls["tuned_top3"].items():
        print(f"tuned {name}: CV macroF1 {model['cv_f1_macro']:.4f} "
              f"{model['params']} | test macroF1 "
              f"{model['test']['f1_macro']:.4f}")
    print(f"DEPLOYED: {cls['deployed']['name']} "
          f"(test macroF1 {cls['deployed']['test']['f1_macro']:.4f})")
    for label, demo in cls["new_input_demos"].items():
        print(f"  demo {label}: {demo['predicted_class']} "
              f"{demo['probabilities']}")

    for key, title in [("regression_a", "REGRESSION A - UCI 320 Portuguese G3"),
                       ("regression_b", "REGRESSION B - Zenodo Exam_Score")]:
        reg = data[key]
        print("\n" + "=" * 70)
        print(title)
        print("=" * 70)
        for name, model in reg["models"].items():
            print(f"{name}: CV MAE {model['cv']['mae']['mean']:.4f} | "
                  f"test MAE {model['test']['mae']:.4f} "
                  f"R2 {model['test']['r2']:.4f}")
        for name, model in reg["tuned"].items():
            print(f"tuned {name}: CV MAE {model['cv_mae']:.4f} "
                  f"{model['params']} | test MAE {model['test']['mae']:.4f}")
        print(f"DEPLOYED: Linear Regression (explicit) - test MAE "
              f"{reg['deployed']['test']['mae']:.4f} {reg['unit']}, "
              f"R2 {reg['deployed']['test']['r2']:.4f}")
        for label, demo in reg["new_input_demos"].items():
            print(f"  demo {label}: {demo}")

    print("\nNote: regression MAE units differ (grade points vs exam marks) "
          "because target scales differ - compare R2 across regressions, "
          "MAE within one regression.")
    print(f"Plots: {data['plots']}")


if __name__ == "__main__":
    main()
