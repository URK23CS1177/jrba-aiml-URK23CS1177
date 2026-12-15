# Bugs fixed in ml_utils.py

| # | Function | What goes wrong | Cause in the code | Fix | How I found it |
|---|---|---|---|---|---|
| 1 | encode_labels | Case and spaces cause KeyError | Raw values used as dictionary keys | Strip and lowercase before lookup | Tested Yes, ` no ` and YES |
| 2 | split_and_scale | Test data influences scaler statistics | Scaler fitted before train/test split | Split first, fit scaler on X_train only | Checked training mean on known data |
| 3 | apply_threshold | Probability exactly equal to threshold is rejected | Used `>` instead of `>=` | Changed comparison to `>=` | Boundary test at 0.5 |
| 4 | confusion_counts | False positives and false negatives are swapped | Branch labels were reversed | Corrected actual=0,predicted=1 to FP and actual=1,predicted=0 to FN | Compared with hand-counted confusion matrix |
| 5 | precision_recall | Zero denominator raises ZeroDivisionError | No zero-denominator handling | Return 0.0 when denominator is zero | Tested no predicted positives |
| 6 | f1 | Returns arithmetic mean instead of harmonic mean | Formula used `(P+R)/2` | Use `2*P*R/(P+R)` | Tested P=1.0, R=0.5 |
