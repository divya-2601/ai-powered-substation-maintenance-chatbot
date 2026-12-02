import os
import re
import threading
import joblib
from typing import Optional, List
from ..config import PROJECT_ROOT, FAULT_DETECT_MODEL, FAULT_CLASS_MODEL, FAULT_CLASS_LE


FAULT_CODE_MAPPING = {
    "0000": "No Fault",
    "1001": "Line A to Ground Fault",
    "1010": "Line B to Ground Fault",
    "1100": "Line C to Ground Fault",
    "0011": "Line A to Line B Fault",
    "0110": "Line B to Line C Fault",
    "0101": "Line C to Line A Fault",
    "1011": "Line A to Line B to Ground Fault",
    "1110": "Line B to Line C to Ground Fault",
    "1101": "Line C to Line A to Ground Fault",
    "0111": "Three Phase Fault",
    "1111": "Three Phase to Ground Fault",
}


class FaultDiagnoser:
    def __init__(self):
        self.detect_model = None
        self.class_model = None
        self.label_encoder = None
        self._lock = threading.Lock()
        self._loaded = False

    def _load_existing_models(self) -> bool:
        if os.path.exists(FAULT_DETECT_MODEL):
            self.detect_model = joblib.load(FAULT_DETECT_MODEL)
        if os.path.exists(FAULT_CLASS_MODEL):
            self.class_model = joblib.load(FAULT_CLASS_MODEL)
        if os.path.exists(FAULT_CLASS_LE):
            self.label_encoder = joblib.load(FAULT_CLASS_LE)
        return self.detect_model is not None and self.class_model is not None

    def _train_from_datasets_if_available(self) -> bool:
        detect_csv = PROJECT_ROOT / "data" / "tabular" / "detect_dataset.csv"
        class_csv = PROJECT_ROOT / "data" / "tabular" / "classData.csv"
        if not detect_csv.exists() or not class_csv.exists():
            return False

        try:
            import pandas as pd
            from sklearn.ensemble import RandomForestClassifier
            from sklearn.preprocessing import LabelEncoder
            from xgboost import XGBClassifier

            models_dir = os.path.dirname(FAULT_DETECT_MODEL)
            if models_dir:
                os.makedirs(models_dir, exist_ok=True)

            df_detect = pd.read_csv(detect_csv)
            target_cols = [c for c in df_detect.columns if "output" in c.lower() or "target" in c.lower()]
            if target_cols:
                y_det = df_detect[target_cols[0]]
                X_det = df_detect.drop(
                    columns=[target_cols[0]] + [c for c in df_detect.columns if "unnamed" in c.lower()]
                )
            else:
                y_det = df_detect.iloc[:, 0]
                X_det = df_detect.iloc[:, 1:]

            detect_clf = RandomForestClassifier(n_estimators=100, random_state=42)
            detect_clf.fit(X_det.values, y_det.values)
            joblib.dump(detect_clf, FAULT_DETECT_MODEL)

            df_class = pd.read_csv(class_csv)
            targets = ["G", "C", "B", "A"]
            if all(t in df_class.columns for t in targets):
                y_cls = df_class[targets].astype(str).agg("".join, axis=1)
                X_cls = df_class.drop(
                    columns=targets + [c for c in df_class.columns if "unnamed" in c.lower()]
                )
            else:
                y_cls = df_class.iloc[:, 0].astype(str)
                X_cls = df_class.iloc[:, 1:]

            le = LabelEncoder()
            y_cls_enc = le.fit_transform(y_cls.values)
            class_clf = XGBClassifier(eval_metric="mlogloss", random_state=42)
            class_clf.fit(X_cls.values, y_cls_enc)

            joblib.dump(class_clf, FAULT_CLASS_MODEL)
            joblib.dump(le, FAULT_CLASS_LE)

            self.detect_model = detect_clf
            self.class_model = class_clf
            self.label_encoder = le
            return True
        except Exception as e:
            print(f"Auto-training fault diagnosis models failed: {e}")
            return False

    def ensure_models_loaded(self) -> bool:
        if self._loaded and self.detect_model is not None and self.class_model is not None:
            return True
        with self._lock:
            if not self._load_existing_models():
                self._train_from_datasets_if_available()
            self._loaded = self.detect_model is not None and self.class_model is not None
        return self._loaded

    def extract_features(self, text: str) -> Optional[List[float]]:
        """Extract Ia, Ib, Ic, Va, Vb, Vc values (including negative and scientific notation)."""
        features = {"Ia": None, "Ib": None, "Ic": None, "Va": None, "Vb": None, "Vc": None}
        for key in features:
            match = re.search(
                rf"\b{key}\s*[:=]\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)",
                text,
                re.IGNORECASE,
            )
            if match:
                features[key] = float(match.group(1))

        if all(v is not None for v in features.values()):
            return [features["Ia"], features["Ib"], features["Ic"], features["Va"], features["Vb"], features["Vc"]]
        return None

    def diagnose(self, text: str) -> Optional[str]:
        features = self.extract_features(text)
        if not features:
            return None

        if not self.ensure_models_loaded():
            return "Fault diagnosis models are not available."

        is_fault = self.detect_model.predict([features])[0]
        if int(is_fault) == 0:
            return "No fault detected based on the provided readings."

        raw_pred = self.class_model.predict([features])[0]
        if self.label_encoder is not None:
            try:
                fault_code = str(self.label_encoder.inverse_transform([int(raw_pred)])[0])
            except Exception:
                fault_code = str(raw_pred)
        else:
            fault_code = str(raw_pred)

        fault_name = FAULT_CODE_MAPPING.get(fault_code, f"Unknown Fault Code ({fault_code})")
        return f"A fault has been detected! The classification model indicates a **{fault_name}** (code `{fault_code}`)."


diagnoser = FaultDiagnoser()
