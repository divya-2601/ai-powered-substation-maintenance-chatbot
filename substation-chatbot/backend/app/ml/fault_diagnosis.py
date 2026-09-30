import os
import re
import joblib
from ..config import FAULT_DETECT_MODEL, FAULT_CLASS_MODEL

class FaultDiagnoser:
    def __init__(self):
        self.detect_model = None
        self.class_model = None
        
        if os.path.exists(FAULT_DETECT_MODEL):
            self.detect_model = joblib.load(FAULT_DETECT_MODEL)
        
        if os.path.exists(FAULT_CLASS_MODEL):
            self.class_model = joblib.load(FAULT_CLASS_MODEL)

    def extract_features(self, text: str):
        # Look for Ia, Ib, Ic, Va, Vb, Vc in the text using regex
        # Format expected: Ia=10, Ib=11 ... or just numbers in order if strict.
        # We will use a simple regex to find assignments.
        features = {'Ia': None, 'Ib': None, 'Ic': None, 'Va': None, 'Vb': None, 'Vc': None}
        
        for key in features.keys():
            match = re.search(rf"{key}\s*=\s*([0-9\.]+)", text, re.IGNORECASE)
            if match:
                features[key] = float(match.group(1))
        
        # If all are found, return them in order
        if all(v is not None for v in features.values()):
            return [features['Ia'], features['Ib'], features['Ic'], features['Va'], features['Vb'], features['Vc']]
        return None

    def diagnose(self, text: str):
        features = self.extract_features(text)
        if not features:
            return None
            
        if not self.detect_model or not self.class_model:
            return "Fault diagnosis models are not available."
            
        # 1. Detect
        is_fault = self.detect_model.predict([features])[0]
        if is_fault == 0:
            return "No fault detected based on the provided readings."
            
        # 2. Classify
        fault_type = self.class_model.predict([features])[0]
        
        # Map string label back to meaning (G, C, B, A)
        # e.g., '1001' -> Line A to Ground fault
        mapping = {
            '0000': 'No Fault',
            '1001': 'Line A to Ground Fault',
            '1010': 'Line B to Ground Fault',
            '1100': 'Line C to Ground Fault',
            '0011': 'Line A to Line B Fault',
            '0110': 'Line B to Line C Fault',
            '0101': 'Line C to Line A Fault',
            '1011': 'Line A to Line B to Ground Fault',
            '1110': 'Line B to Line C to Ground Fault',
            '1101': 'Line C to Line A to Ground Fault',
            '0111': 'Three Phase Fault',
            '1111': 'Three Phase to Ground Fault'
        }
        
        fault_name = mapping.get(str(fault_type), f"Unknown Fault Code ({fault_type})")
        return f"A fault has been detected! The classification model indicates a **{fault_name}**."

diagnoser = FaultDiagnoser()
