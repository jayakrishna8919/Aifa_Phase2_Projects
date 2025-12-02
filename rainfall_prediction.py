import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder,OrdinalEncoder
import warnings
import numpy as np
warnings.filterwarnings('ignore')
from google.colab import files
from sklearn.impute import SimpleImputer

#getting the file from user.
def get_data():
  file_name = input("Enter the filename")
  if not file_name.endswith(".csv"):
      file_name+=".csv"
      uploaded = files.upload()
      rain_data=pd.read_csv(file_name)
      return rain_data



# rain_data = get_data()
# rain_data = pd.read_csv("usa_rain_prediction_dataset_2024_2025.csv")
# X = rain_data[['Location','Temperature','Humidity','Wind Speed','Cloud Cover','Pressure']]
# y=rain_data['Raining']    #[-1]
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42,shuffle=True)




def preprocess_and_split(
    df,
    target_col=None,
    date_col_guess=['Date', 'date'],
    drop_duplicates_subset=None,
    test_size=0.2,
    random_state=42,
    stratify=True,
    onehot_threshold=10):

    df = df.copy()

    # --- detect and parse date column if present ---
    date_col = None
    for cand in date_col_guess:
        if cand in df.columns:
            date_col = cand
            break

    # --- drop duplicates if asked or if Location+Date present ---
    if drop_duplicates_subset is None:
        if 'Location' in df.columns and date_col is not None:
            drop_duplicates_subset = ['Location', date_col]
    if drop_duplicates_subset is not None:
        df = df.drop_duplicates(subset=drop_duplicates_subset)

    if 'Raining' not in df.columns.tolist():
        df["Raining"] = (df["Weather"] == "Rain").astype(int)

    if target_col is None:

        exclude_cols = [c for c in df.columns if c.startswith("__")]

        possible_targets = []

        for col in df.columns:
            if col in exclude_cols:
              continue

        # must have exactly 2 unique values
            if df[col].nunique(dropna=True) == 2:
            # avoid numeric columns that look like years or months (e.g., values > 1 but represent a range)
                if df[col].dtype == 'int64' or df[col].dtype == 'float64':
                # ignore columns with large integer range like year or month
                    unique_vals = sorted(df[col].unique())
                # IF values are exactly [0,1] or ['Yes','No'] etc → treat as target
                    if set(unique_vals) == {0,1}:
                        possible_targets.append(col)
                    else:
                        continue
                else:
                    possible_targets.append(col)

        if len(possible_targets) == 1:
            target_col = possible_targets[0]
            print(f"[INFO] Auto-detected target column: {target_col}")

        elif len(possible_targets) > 1:
            raise ValueError(f"Multiple possible target columns detected: {possible_targets}. Please specify target_col manually.")

        else:
            raise ValueError("No valid binary target column found. Please specify target_col manually.")



    # drop rows where target missing
    df = df.dropna(subset=[target_col])

    # --- features / target ---
    X = df.drop(columns=[target_col])
    date_cols = ["Date", "date"]
    X = X.drop(columns=[c for c in date_cols if c in X.columns], errors="ignore")
    y = df[target_col].copy()


    label_encoder = None
    if y.dtype == 'object' or y.dtype.name == 'category' or y.dtype == bool:
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y.astype(str))
    elif pd.api.types.is_bool_dtype(y):
        y = y.astype(int)


    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()

    categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()


    for col in numeric_cols[:]:  # iterate over a copy
        if X[col].nunique(dropna=True) <= 10:
            # treat as categorical (example: Location codes)
            categorical_cols.append(col)
            numeric_cols.remove(col)

    # if our earlier date extra cols exist, ensure they remain numeric
    date_generated_cols = [c for c in X.columns if c.startswith('__')]
    for c in date_generated_cols:
        if c not in numeric_cols:
            numeric_cols.append(c)
        if c in categorical_cols:
            categorical_cols.remove(c)

    # --- split categorical cols by cardinality for encoding strategy ---
    low_card_cats = [c for c in categorical_cols if X[c].nunique(dropna=True) <= onehot_threshold]
    high_card_cats = [c for c in categorical_cols if c not in low_card_cats]

    # --- build pipelines ---
    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # categorical pipeline for low-cardinality using one-hot
    cat_low_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    # categorical pipeline for high-cardinality using ordinal encoding (keeps dimensionality manageable)
    cat_high_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('ord', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
    ])

    # ColumnTransformer assembling
    transformers = []
    if len(numeric_cols) > 0:
        transformers.append(('num', num_pipeline, numeric_cols))
    if len(low_card_cats) > 0:
        transformers.append(('cat_low', cat_low_pipeline, low_card_cats))
    if len(high_card_cats) > 0:
        transformers.append(('cat_high', cat_high_pipeline, high_card_cats))

    from sklearn.compose import ColumnTransformer
    preprocessor = ColumnTransformer(transformers=transformers, remainder='drop')

    # --- prepare stratify argument safely ---
    stratify_arg = None
    if stratify:
        # only stratify if target has at least 2 classes and not too small
        try:
            if len(np.unique(y)) > 1 and min(np.bincount(y)) >= 2:
                stratify_arg = y
        except Exception:
            stratify_arg = None

    # --- split data ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, shuffle=True, stratify=stratify_arg
    )

    # --- fit preprocessor on training data only ---
    preprocessor.fit(X_train)
    # transform sets
    X_train_trans = preprocessor.transform(X_train)
    X_test_trans = preprocessor.transform(X_test)


    return {
        'X_train': X_train_trans,
        'X_test': X_test_trans,
        'y_train': y_train,
        'y_test': y_test,
        'preprocessor': preprocessor,
        'label_encoder': label_encoder,
        'numeric_cols': numeric_cols,
        'low_card_cats': low_card_cats,
        'high_card_cats': high_card_cats,
        'original_feature_frame': X
    }





def data_preprocessing(rain_data):

    rain_data['Date']= pd.to_datetime(rain_data['Date'],dayfirst=True)
    rain_data = rain_data.drop_duplicates(subset=['Location','Date'])

    num_of_locations=len(rain_data['Location'].unique())

    d = {loc: idx+1 for idx, loc in enumerate(rain_data['Location'].unique())}

    rain_data['Location'] = rain_data['Location'].map(d)

    rain_data = rain_data.dropna(subset=['Raining'])

    X = rain_data[['Location','Temperature','Humidity','Wind Speed','Cloud Cover','Pressure']]
    y=rain_data['Raining']


    num_cols = X.select_dtypes(include='number').columns
    X[num_cols] = X[num_cols].round(2)
    return (rain_data,X,y)

# rain_data,X,y=data_preprocessing(rain_data)



#Random Forest algorithm
def rf(res):
    X_train = res['X_train']
    X_test  = res['X_test']
    y_train = np.array(res['y_train'])
    y_test  = np.array(res['y_test'])
    # print(rain_data)
    # X = rain_data[['Location','Temperature','Humidity','Wind Speed','Cloud Cover','Pressure']]
    # y=rain_data['Raining']
    # print(y)
    # X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42,shuffle=True)

    rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_classifier.fit(X_train, y_train)
    y_pred = rf_classifier.predict(X_test)
    # print(y_pred,y_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Random forest model ACcuracy:{accuracy:.2f}")
    return accuracy

#Logistic regression
def lr(res):
    # X = rain_data[['Location','Temperature','Humidity','Wind Speed','Cloud Cover','Pressure']]
    # y=rain_data['Raining']
    X_train = res['X_train']
    X_test  = res['X_test']
    y_train = np.array(res['y_train'])
    y_test  = np.array(res['y_test'])

    lr = LogisticRegression(max_iter=10000, random_state=42)
    lr.fit(X_train, y_train)
    y_pred = lr.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print("Logistic Regression accuracy:", f"{acc:.4f}")

    return acc



# Hybrid model (Random Forest + XGBoost)
def hybrid(res):
    # X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=True)
    # label_encoder = None
    X_train = res['X_train']
    print(X_train)
    X_test  = res['X_test']
    y_train = np.array(res['y_train'])
    y_test  = np.array(res['y_test'])
    #train random forest
    rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_classifier.fit(X_train, y_train)

    #train XGBoost
    xgb_classifier = XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss', random_state=42)
    xgb_classifier.fit(X_train, y_train)
    rf_predict = rf_classifier.predict(X_test)

    rf_proba = rf_classifier.predict_proba(X_test)[:, 1]
    xgb_proba = xgb_classifier.predict_proba(X_test)[:, 1]
    avg_proba = (rf_proba + xgb_proba) / 2.0                   #avg probabilty

    y_pred_hybrid = (avg_proba >= 0.5).astype(int)

    accuracy = accuracy_score(y_test, y_pred_hybrid)

    print(f"Hybrid model accuracy: {accuracy:.2f}")
    return accuracy
rain_data=get_data()
res=preprocess_and_split(rain_data)
# print("====",res.keys())
X_train = res['X_train']     # numpy array, numeric
X_test  = res['X_test']
y_train = res['y_train']
y_test  = res['y_test']
accuracy={}
accuracy["Random Forest"]=rf(res)
accuracy["Logistic Regression"]=lr(res)
accuracy["Hybrid Model"]=hybrid(res)

print(accuracy)

max_acc_model =max(accuracy)
max_accuracy = accuracy[max_acc_model]
print(f"The model {max_acc_model} given high accuracy {max_accuracy:.2f}")





