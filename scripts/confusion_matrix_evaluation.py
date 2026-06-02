import os
import joblib
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, f1_score

def setup_paths():
    script_dir = Path(__file__).resolve().parent
    base_dir = script_dir.parent
    return {
        'data_path': base_dir / 'preprocessed_dataset' / 'unified_corpus.csv',
        'model_dir': base_dir / 'models',
        'report_dir': base_dir / 'reports',
    }

def main():
    paths = setup_paths()
    paths['report_dir'].mkdir(exist_ok=True)
    
    print("Loading unified corpus...")
    df = pd.read_csv(paths['data_path'])
    X = df['text'].astype(str)
    y = df['iso_code']
    
    print(f"Total samples: {len(df):,}")
    print(f"Languages: {y.nunique()}")
    
    # Split data
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )
    
    print(f"Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}")
    
    # Evaluate models
    model_files = {
        'advanced_lr': paths['model_dir'] / 'advanced_lr.joblib',
        'advanced_mnb': paths['model_dir'] / 'advanced_mnb.joblib',
    }
    
    for model_name, model_path in model_files.items():
        if not model_path.exists():
            print(f"[WARN] Model not found: {model_path}")
            continue
        
        print(f"\n{'='*70}")
        print(f"Evaluating {model_name}")
        print(f"{'='*70}")
        
        model = joblib.load(model_path)
        y_pred = model.predict(X_test)
        classes = model.classes_
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred, labels=classes)
        cm_df = pd.DataFrame(cm, index=classes, columns=classes)
        
        # Save
        output_path = paths['report_dir'] / f'confusion_matrix_{model_name}.csv'
        cm_df.to_csv(output_path)
        print(f"Saved: {output_path}")
        
        # Metrics
        accuracy = (y_pred == y_test).mean()
        macro_f1 = f1_score(y_test, y_pred, average='macro')
        
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Macro F1: {macro_f1:.4f}")
        
        # MS/ID analysis
        try:
            ms_idx = list(classes).index('ms')
            id_idx = list(classes).index('id')
            
            ms_correct = cm[ms_idx, ms_idx]
            ms_as_id = cm[ms_idx, id_idx]
            id_correct = cm[id_idx, id_idx]
            id_as_ms = cm[id_idx, ms_idx]
            
            ms_total = cm[ms_idx].sum()
            id_total = cm[id_idx].sum()
            
            print(f"\nMS/ID Discrimination:")
            print(f"  MS: {ms_correct}/{ms_total} correct ({ms_correct/ms_total*100:.1f}%)")
            print(f"  ID: {id_correct}/{id_total} correct ({id_correct/id_total*100:.1f}%)")
            print(f"  Cross-confusion: {ms_as_id + id_as_ms}/{ms_total + id_total} ({(ms_as_id + id_as_ms)/(ms_total + id_total)*100:.2f}%)")
        except ValueError:
            pass
    
    print(f"\n{'='*70}")
    print("[OK] Confusion matrices generated!")
    print(f"{'='*70}")

if __name__ == "__main__":
    main()
